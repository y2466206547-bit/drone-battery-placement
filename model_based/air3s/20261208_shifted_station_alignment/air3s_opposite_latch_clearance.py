import argparse
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import flexivrdk as rdk
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion, camera_model


def read(path):
    return json.loads(Path(path).read_bytes())


def load_geometry(resources):
    root = ET.parse(resources / 'flexiv_rizon4_kinematics.urdf').getroot()
    definitions = []
    for joint in root.findall('joint'):
        origin = joint.find('origin')
        axes = Rotation.from_euler('xyz', np.fromstring(origin.attrib['rpy'], sep=' ')).as_matrix()
        offset = np.fromstring(origin.attrib['xyz'], sep=' ')
        axis = joint.find('axis')
        definitions.append((axes, offset, None if axis is None else np.fromstring(axis.attrib['xyz'], sep=' ')))
    dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    bounds = []
    for link in range(1, 8):
        data = (resources / f'meshes/rizon4/collision/link{link}.stl').read_bytes()
        vertices = np.frombuffer(data, offset=84, dtype=dtype)['vertices'].reshape(-1, 3)
        bounds.append((vertices.min(axis=0), vertices.max(axis=0)))
    return definitions, bounds


def forward(q, model):
    result = []
    transform = np.eye(4)
    for i, (axes, offset, axis) in enumerate(model):
        local = np.eye(4)
        local[:3, 3] = offset
        local[:3, :3] = axes if axis is None else axes @ Rotation.from_rotvec(q[i] * axis).as_matrix()
        transform = transform @ local
        result.append(transform)
    return result


def point_distance(tree, transform, lower, upper, ceiling=.1):
    center = (lower + upper) * .5
    world = transform[:3, :3] @ center + transform[:3, 3]
    indices = tree.query_ball_point(world, float(np.linalg.norm(upper - center) + ceiling))
    if not indices:
        return ceiling
    local = (tree.data[indices] - transform[:3, 3]) @ transform[:3, :3]
    gaps = np.maximum(np.maximum(lower - local, local - upper), 0.)
    return min(ceiling, float(np.min(np.linalg.norm(gaps, axis=1))))


def sample_box(lower, upper, step=.016):
    return list(itertools.product(*(np.linspace(a, b, int(np.ceil((b - a) / step)) + 1)
                                   for a, b in zip(lower, upper))))


def sample_poses(first, last):
    rot = Rotation.from_quat(np.stack((first,last))[:,[4,5,6,3]])
    change = (rot[0].inv() * rot[1]).magnitude()
    count = max(2, int(np.ceil(max(np.linalg.norm(first[:3]-last[:3])/.008, change/.04)))+1)
    t = np.linspace(0.,1.,count)[1:]
    return np.c_[first[:3]+t[:,None]*(last[:3]-first[:3]), Slerp([0.,1.],rot)(t).as_quat()[:,[3,0,1,2]]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('candidates', type=Path)
    parser.add_argument('--output', type=Path, default=Path('/tmp/air3s_opposite_latch_path_verified.json'))
    args = parser.parse_args()
    report = read(args.candidates)
    ref = Path(report['capture'])
    metadata = read(ref / 'manifest.json')
    snap = json.loads((ref / 'camera.jsonl').read_text().splitlines()[1])
    calibration = Path('../drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json')
    reference_tcp = from_wxyz(snap['tcp_pose_m_wxyz'])
    world_from_camera = reference_tcp @ np.array(read(calibration)['T_camera_to_gripper'])
    camera = metadata['devices']['camera']
    height = camera['rgb']['profile']['height']
    width = camera['rgb']['profile']['width']
    region = NativeDepthRegion(camera, camera_model(camera['rgb']), (0, 0, width, height))
    all_obs = []
    for row in map(json.loads, (ref / 'camera.jsonl').read_text().splitlines()):
        depth = cv2.imread(str(ref / row['depth_file']), cv2.IMREAD_UNCHANGED)
        points, _ = region.points(depth * row['depth_mm_per_unit'])
        points = points[::7] * .001 @ world_from_camera[:3,:3].T + world_from_camera[:3,3]
        all_obs.append(points)
    points = np.concatenate(all_obs)
    tool_bounds = np.array([[-.066, -.060, -.170], [.066, .120, .065]])
    local = (points - reference_tcp[:3,3]) @ reference_tcp[:3,:3]
    self_tool = np.all((local >= tool_bounds[0] - .013) & (local <= tool_bounds[1] + .013), axis=1)
    observed = points[~self_tool]
    # Extra occupied volumes for silhouettes partly hidden by printed fingertips in the preview.
    objects = (
        ('aircraft_rear_shell', [.21, -.692, -.032], [.327, -.608, .109]),
        ('spare_battery', [.239, -.815, -.046], [.310, -.744, .108]),
    )
    physical = [point for _, lower, upper in objects for point in sample_box(lower, upper)]
    arm_endpoints = [np.array(p) for p in ([.249, -.676, .054], [.181, -.766, .046])]
    tiny_box = sample_box([-.023, -.023, -.035], [.023, .023, .024], step=.018)
    physical.extend(a + f*(b-a) + d for a,b in [arm_endpoints] for f in np.linspace(0.,1.,12) for d in tiny_box)
    tree = cKDTree(np.vstack([observed, physical]))

    arm = rdk.Robot('Rizon4-REPLACE-ME', network_interface_whitelist=['192.0.2.10'], verbose=False)
    if not arm.stopped() or arm.fault() or arm.busy() or not arm.operational():
        raise RuntimeError('Robot must be stationary and ready for the final trajectory check')
    start = np.asarray(arm.states().tcp_pose)
    q0 = np.asarray(arm.states().q)
    if np.max(abs(q0-np.asarray(report['start_q']))) > np.deg2rad(.24):
        raise RuntimeError('Start configuration changed after the image and planning')
    robot_model = rdk.Model(arm)
    lower, upper = np.asarray(arm.info().q_min), np.asarray(arm.info().q_max)
    resources = Path('../drone-battery-placement/git_flexiv_control/third_party/flexiv_rdk/resources')
    geometry, bounds = load_geometry(resources)
    flange_from_tcp = from_wxyz(metadata['devices']['robot']['tool_readback']['tcp_in_flange_m_wxyz'])
    mesh_tcp = forward(q0, geometry)[-1] @ flange_from_tcp
    if np.linalg.norm(mesh_tcp[:3,3] - start[:3]) >= .008:
        raise RuntimeError('URDF position disagrees with controller TCP')

    checked = []
    accepted = []
    for option in report['best']:
        if option['min_distance_to_observed_nonself_depth_m'] < .023:
            continue
        seed = np.deg2rad(option['seed_deg'])
        if np.max(abs(seed-q0)) >= np.deg2rad(5.) or option['approximate_posture_link_sweep_m'] >= .025:
            continue
        waypoints = [np.asarray(p) for p in option['cartesian_waypoints']]
        path = np.concatenate([sample_poses(a,b) for a,b in zip([start,*waypoints],waypoints)])
        tool = min(point_distance(tree,from_wxyz(pose),*tool_bounds) for pose in [start,*path])
        if tool < .030:
            print('tool blocked', option['camera_world_m'], option['roll_deg'],round(tool*1000.,1),flush=True)
            continue
        checked.append(option)
        clearance = .1
        min_margin = 180.
        q_path = [(1.-t)*q0+t*seed for t in np.linspace(0.,1.,9)]
        for pose in path:
            reachable,q=robot_model.reachable(pose.tolist(), seed.tolist(),False)
            if not reachable:
                break
            q=np.asarray(q)
            margin=float(np.rad2deg(np.min(np.minimum(q-lower,upper-q))))
            if margin < 4.6 or np.max(abs(q-seed)) > np.deg2rad(8.):
                break
            min_margin=min(min_margin,margin)
            seed=q
            q_path.append(q)
        else:
            for q in q_path[::2]+q_path[-1:]:
                links=forward(q,geometry)
                clearance=min(clearance,*(point_distance(tree,t,*box) for t,box in zip(links,bounds)))
                if clearance < .030:
                    break
            if clearance >= .030:
                option.update(full_tool_obstacle_clearance_m=tool, arm_mesh_observed_clearance_m=clearance,
                              fine_path_minimum_joint_margin_deg=min_margin)
                accepted.append(option)
                print('checked',option['camera_world_m'],option['roll_deg'],round(tool*1e3,1),round(clearance*1e3,1),flush=True)

    accepted.sort(key=lambda entry: (entry['camera_world_m'][2], -entry['full_tool_obstacle_clearance_m']))
    report.update(
        selected=accepted[0] if accepted else None,
        safe_route_candidates=len(accepted),
        modeled_occlusions=objects,
        fine_path_screened=len(checked),
        urdf_tcp_translation_difference_m=float(np.linalg.norm(mesh_tcp[:3,3]-start[:3])),
        clearance_scope='Swept tool and arm mesh bounds checked against three observed depth frames plus estimated occluded rear shell, rear arm, and spare battery volumes.',
    )
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print('accepted',len(accepted),args.output,flush=True)
    return 0 if accepted else 1


if __name__=='__main__':
    raise SystemExit(main())
