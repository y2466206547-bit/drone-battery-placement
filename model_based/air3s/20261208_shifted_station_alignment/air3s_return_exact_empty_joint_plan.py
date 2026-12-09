import json
from pathlib import Path

import cv2
import flexivrdk as rdk
import numpy as np
from scipy.linalg import null_space
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from air3s_opposite_latch_clearance import forward, load_geometry, point_distance
from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion, camera_model


ROOT = Path('../real_robot_data/commissioning')
CAPTURE = Path('/tmp/air3s-live-scene-20261204/20261204T071149.876293Z')
TOOL_LOWER = np.array([-.066, -.060, -.170])
TOOL_UPPER = np.array([.066, .120, .065])


def read(path):
    return json.loads(Path(path).read_bytes())


def observed_scene(he):
    metadata = read(CAPTURE / 'manifest.json')['devices']['camera']
    region = NativeDepthRegion(metadata, camera_model(metadata['rgb']), (0, 0, 640, 480))
    clouds = []
    for row in map(json.loads, (CAPTURE / 'camera.jsonl').read_text().splitlines()):
        tool = from_wxyz(row['tcp_pose_m_wxyz'])
        camera = tool @ he
        depth = cv2.imread(str(CAPTURE / row['depth_file']), cv2.IMREAD_UNCHANGED) * row['depth_mm_per_unit']
        points, _ = region.points(depth)
        xyz = points[::7] * .001 @ camera[:3,:3].T + camera[:3,3]
        local = (xyz - tool[:3,3]) @ tool[:3,:3]
        self_mask = np.all((local >= TOOL_LOWER - .013) & (local <= TOOL_UPPER + .013), axis=1)
        clouds.append(xyz[~self_mask])
    return cKDTree(np.vstack(clouds))


def reserve(q, limits):
    lo, hi = limits
    return float(np.rad2deg(np.min(np.minimum(q - lo, hi - q))))


def improve_fixed_pose(model, goal, joints, limits):
    best = joints.copy()
    for _ in range(22):
        if reserve(best, limits) > 10.:
            break
        model.Update(best.tolist(), [0.]*7)
        direction = null_space(model.J('tool'))[:,0]
        if direction[1] > 0.:
            direction = -direction
        ok, q = model.reachable(goal.tolist(), (best + np.deg2rad(.75)*direction).tolist(), False)
        if not ok or reserve(np.asarray(q), limits) <= reserve(best, limits) + .1:
            break
        best = np.asarray(q)
    return best


def check(route, q0, limits, tree, geom, links, tool_offset, correction):
    prev = q0
    tool_min, link_min, margin = .100, .100, 180.
    waypoints = []
    for target in route:
        n = max(1, int(np.ceil(np.rad2deg(np.max(abs(target - prev)))/4.0)))
        for index, fraction in enumerate(np.linspace(0., 1., 2*n+1)):
            q = prev + fraction * (target - prev)
            frames = forward(q, geom)
            flange = frames[-1]
            tool = flange @ tool_offset
            tool[:3,3] += correction
            tool_gap = point_distance(tree, tool, TOOL_LOWER, TOOL_UPPER)
            tool_min = min(tool_min, tool_gap)
            link_min = min(link_min, *(point_distance(tree, tf, *bounds) for tf,bounds in zip(frames,links)))
            margin = min(margin, reserve(q, limits))
            if tool_min < .015 or link_min < .025 or margin < 4.7:
                return None, (tool_min, link_min, margin, tool[:3,3].tolist())
            if index and index % 2 == 0:
                waypoints.append(q.tolist())
        prev = target
    return {'joint_waypoints_rad': waypoints, 'tool_clearance_m': tool_min,
            'arm_clearance_m': link_min, 'minimum_joint_margin_deg': margin}, None


def main():
    arm = rdk.Robot('Rizon4-REPLACE-ME', network_interface_whitelist=['192.0.2.10'], verbose=False)
    if not (arm.stopped() and arm.operational() and arm.mode().name == 'IDLE') or arm.busy() or arm.fault():
        raise RuntimeError('Stationary automatic IDLE required')
    q0 = np.asarray(arm.states().q)
    start = np.asarray(arm.states().tcp_pose)
    limits = np.asarray(arm.info().q_min), np.asarray(arm.info().q_max)
    manifest = read(CAPTURE / 'manifest.json')
    state = read(CAPTURE / 'device_readback.json')['robot_after']
    if np.max(abs(q0 - np.asarray(state['q_rad']))) > np.deg2rad(.20):
        raise RuntimeError('The arm moved after the workspace was photographed')
    ready = np.asarray(read(ROOT/'20261204T050055.210471Z/summary.json')['settled_tcp_m_wxyz'])
    historical = np.asarray(read(ROOT/'20261204T061034.601068Z/device_readback.json')['robot_after']['q_rad'])
    resources = Path('../drone-battery-placement/git_flexiv_control/third_party/flexiv_rdk/resources')
    geometry, meshes = load_geometry(resources)
    tool_offset = from_wxyz(manifest['devices']['robot']['tool_readback']['tcp_in_flange_m_wxyz'])
    measured = from_wxyz(start)
    modeled = forward(q0, geometry)[-1] @ tool_offset
    correction = measured[:3,3] - modeled[:3,3]
    if np.linalg.norm(correction) > .007:
        raise RuntimeError('Physical TCP does not match the link model at start')
    he = np.asarray(read(Path('../drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json'))['T_camera_to_gripper'])
    tree = observed_scene(he)
    model = rdk.Model(arm)
    ok, guessed = model.reachable(ready.tolist(), historical.tolist(), False)
    if not ok:
        raise RuntimeError('No IK from the historical setup')
    guessed = np.array(guessed)
    better = improve_fixed_pose(model, ready, guessed, limits)
    print('endpoint reserve', round(reserve(guessed,limits),2), round(reserve(better,limits),2),flush=True)
    accepted = []
    alternatives = []
    for endpoint in (better, guessed):
        routes = [[endpoint]]
        for z in (.19,.24,.285):
            raised = ready.copy()
            raised[2] = z
            ok, high = model.reachable(raised.tolist(), endpoint.tolist(), False)
            if ok:
                routes.append([np.asarray(high), endpoint])
        for route in routes:
            walked, failure = check(route,q0,limits,tree,geometry,meshes,tool_offset,correction)
            if walked is not None:
                walked['endpoint_q_rad'] = endpoint.tolist()
                walked['major_joints_q_rad'] = [target.tolist() for target in route]
                accepted.append(walked)
            else:
                alternatives.append(failure)
    print('valid',len(accepted),'rejected',len(alternatives),flush=True)
    if not accepted:
        print('diagnostics',alternatives,flush=True)
    selected = max(accepted, key=lambda plan: (plan['tool_clearance_m']>.020, -len(plan['joint_waypoints_rad']))) if accepted else None
    output = Path('/tmp/air3s_return_exact_empty_joint_verified.json')
    output.write_text(json.dumps({
        'capture': str(CAPTURE), 'start_q_rad': q0.tolist(), 'start_tcp': start.tolist(),
        'ready_tcp': ready.tolist(), 'selected': selected, 'rejected': alternatives,
        'tool_bounds_m': [TOOL_LOWER.tolist(),TOOL_UPPER.tolist()],
        'scope': 'Tool and robot link bounds sampled with verified URDF against fresh empty-station RGB-D.',
    },indent=2)+'\n')
    print(output,flush=True)
    return 0 if selected else 1


if __name__=='__main__':
    raise SystemExit(main())
