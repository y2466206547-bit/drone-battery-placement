import json
from pathlib import Path

import cv2
import flexivrdk as rdk
import numpy as np
from scipy.spatial import cKDTree

from air3s_opposite_latch_clearance import forward, load_geometry, point_distance, sample_poses
from air3s_return_exact_empty_joint_plan import improve_fixed_pose, read, reserve
from policy.deployment.hand_eye import from_wxyz, inverse
from policy.deployment.pick_place import differences
from teaching.check_table_depth import NativeDepthRegion, camera_model

root = Path('..')
data = root/'real_robot_data/commissioning'
capture = data/'20261207T115931.660466Z'
previous_side = data/'20261207T114632.160249Z'
front = data/'20261207T114303.804261Z'
high_rear = data/'20261207T115246.791326Z'
output = Path('/tmp/air3s_prepare_for_guided_insertion_plan.json')
tool_parts = (
    (np.array([-.066,-.055,-.169]),np.array([.066,.110,.007])),
    (np.array([.026,-.016,-.018]),np.array([.060,.039,.034])),
    (np.array([-.060,-.016,-.018]),np.array([-.026,.039,.034])),
)

def observe(folder, hand):
    meta = read(folder/'manifest.json')['devices']['camera']
    model = camera_model(meta['rgb'])
    profile = meta['rgb']['profile']
    region = NativeDepthRegion(meta, model, (0,int(profile['height']*.35),profile['width'],profile['height']-int(profile['height']*.35)))
    observed = []
    for row in map(json.loads,(folder/'camera.jsonl').read_text().splitlines()):
        depth = cv2.imread(str(folder/row['depth_file']),cv2.IMREAD_UNCHANGED)*row['depth_mm_per_unit']
        tcp = from_wxyz(row['tcp_pose_m_wxyz'])
        points = region.points(depth)[0]
        points = points[(points[:,2]>.085*1000)&(points[:,2]<1000.)][::9]*.001
        local = points@hand[:3,:3].T+hand[:3,3]
        mask = np.zeros(len(local),bool)
        for low,high in tool_parts:
            mask |= np.all((local>=low-.009)&(local<=high+.009),axis=1)
        observed.append(local[~mask]@tcp[:3,:3].T+tcp[:3,3])
    return np.vstack(observed)

def main():
    robot = rdk.Robot('Rizon4-REPLACE-ME', network_interface_whitelist=['192.0.2.10'], verbose=False)
    state = robot.states()
    q0, start = np.asarray(state.q), np.asarray(state.tcp_pose)
    qrange = (np.asarray(robot.info().q_min), np.asarray(robot.info().q_max))
    print('STATE', robot.mode().name, robot.operational(), robot.stopped(), 'q_deg', np.rad2deg(q0).round(2).tolist(),
          'wrench', np.asarray(state.ext_wrench_in_world).round(2).tolist(), flush=True)
    if not (robot.operational() and robot.stopped() and robot.mode().name=='IDLE') or robot.fault() or robot.busy() or robot.recovery():
        raise RuntimeError('Controller is not in stationary remote IDLE')
    frame = json.loads((capture/'camera.jsonl').read_text().splitlines()[1])
    if differences(start, frame['tcp_pose_m_wxyz'])[0] > .001 or differences(start, frame['tcp_pose_m_wxyz'])[1] > .012:
        raise RuntimeError('The observed starting pose changed')
    ready = np.asarray(read(data/'20261204T050055.210471Z/summary.json')['settled_tcp_m_wxyz'])
    previous = read(Path('/tmp/air3s_return_exact_empty_joint_resume_verified.json'))
    historical_q = np.asarray(previous['selected']['joint_waypoints_rad'][-1])
    physical = read(capture/'manifest.json')['devices']['robot']['tool_readback']
    offset = from_wxyz(physical['tcp_in_flange_m_wxyz'])
    hand = np.asarray(read(root/'drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json')['T_camera_to_gripper'])
    scene = cKDTree(np.vstack([observe(folder,hand) for folder in (capture, previous_side, front, high_rear)]))
    resources = root/'drone-battery-placement/git_flexiv_control/third_party/flexiv_rdk/resources'
    geometry, link_bounds = load_geometry(resources)
    model = rdk.Model(robot)
    matched = from_wxyz(start) @ inverse(forward(q0, geometry)[-1] @ offset)
    if np.linalg.norm(matched[:3,3]) > .008:
        raise RuntimeError('Robot geometric model disagrees with the measured starting TCP')

    def gap(q):
        links = forward(q, geometry)
        tf = [matched @ link for link in links]
        tool = tf[-1] @ offset
        return (min(point_distance(scene, tool, *part) for part in tool_parts),
                min(point_distance(scene, frame, *part) for frame,part in zip(tf,link_bounds)))

    def cart_check(targets):
        q, prev = q0, start
        gaps = np.array(gap(q))
        last_tool_gap = gaps[0]
        first_segment_gaps = []
        margin = reserve(q,qrange)
        for segment, target in enumerate(targets):
            for p in sample_poses(prev,target):
                ok, result = model.reachable(p.tolist(),q.tolist(),False)
                if not ok:
                    return None, 'ik_missing'
                q_next = np.asarray(result)
                margin = min(margin,reserve(q_next,qrange))
                if margin < 4.7 or np.max(abs(q_next-q)) > np.deg2rad(7.):
                    return None, 'joint_limit_or_jump'
                sample_gap = np.array(gap(q_next))
                gaps = np.minimum(gaps,sample_gap)
                if segment == 0:
                    first_segment_gaps.append(float(sample_gap[0]*1000.))
                departing = segment == 0 and last_tool_gap < .015 and sample_gap[0] > last_tool_gap + .0002
                if (sample_gap[0] < .015 and not departing) or sample_gap[1] < .025:
                    return None, ['scene_clearance', segment, *(sample_gap*1000).round(1).tolist()]
                last_tool_gap = sample_gap[0]
                q = q_next
            if last_tool_gap < .015:
                return None, ['clearance_at_waypoint', segment, round(last_tool_gap*1000,1)]
            prev = target
        return dict(first_segment_tool_gaps_mm=first_segment_gaps,route=[p.tolist() for p in targets],minimum_margin_deg=margin,
                    tool_clearance_mm=float(gaps[0]*1000),arm_clearance_mm=float(gaps[1]*1000)),None

    candidates = []
    for side,back in ((.025,0.),(.045,0.),(.025,.012),(.045,.012),(.035,.025)):
        retreat = start.copy()
        retreat[:3] += [-back, side, .0]
        for z in (.135,.162,.185):
            higher = retreat.copy()
            higher[2] = z
            staging = ready.copy()
            staging[2] = z
            candidates.append([retreat, higher, staging, ready])
        aligned = retreat.copy()
        aligned[3:] = ready[3:]
        candidates.append([retreat, aligned, ready])
    accepts = []
    for route in candidates:
        selection, failure = cart_check(route)
        print('ROUTE',len(route), selection or failure,flush=True)
        if selection:
            accepts.append(selection)
            if len(route) <= 4:
                break
    result = dict(capture=str(capture),start_tcp=start.tolist(),start_q=q0.tolist(),ready_tcp=ready.tolist(),
                  current_mode=robot.mode().name,current_wrench=list(state.ext_wrench_in_world),
                  initial_gaps_mm=[float(x)*1000. for x in gap(q0)],selected=accepts[0] if accepts else None)
    output.write_text(json.dumps(result,indent=2)+'\n')
    return 0 if accepts else 1

if __name__=='__main__':
    raise SystemExit(main())
