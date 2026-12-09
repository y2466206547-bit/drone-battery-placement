import json
from pathlib import Path

import flexivrdk as rdk
import numpy as np
from scipy.spatial import cKDTree

from air3s_check_tip_height_20261207 import sample
from air3s_opposite_latch_clearance import forward, load_geometry, point_distance
from air3s_prepare_for_guided_insertion_plan import root, read, reserve, observe, tool_parts
from policy.deployment.hand_eye import from_wxyz, inverse
from policy.deployment.pick_place import differences

data = root/'real_robot_data/commissioning'
capture = data/'20261207T120530.376325Z'
other_views = [data/r for r in ('20261207T115931.660466Z','20261207T114632.160249Z','20261207T114303.804261Z','20261207T115246.791326Z')]
reference = root/'results/air3s_latch_alignment_reference_20261204.json'
output = Path('/tmp/air3s_guided_open_approach_plan.json')
hand_path = root/'drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json'

def main():
    r = rdk.Robot('Rizon4-REPLACE-ME', network_interface_whitelist=['192.0.2.10'], verbose=False)
    state = r.states()
    start, q0 = np.asarray(state.tcp_pose), np.asarray(state.q)
    if not (r.operational() and r.stopped() and r.mode().name=='IDLE') or r.fault() or r.busy() or r.recovery():
        raise RuntimeError('The robot must be stationary in remote IDLE')
    live = read(capture/'device_readback.json')['robot_after']
    delta, angle = differences(start,np.asarray(live['tcp_pose_m_wxyz']))
    if delta > .0007 or angle > .008 or np.max(abs(q0-np.asarray(live['q_rad']))) > np.deg2rad(.2):
        raise RuntimeError('Arm has moved since the last stationary depth capture')
    live_frames = sample(capture,(320,399),(301,389,86,62),((234,392),(450,395)),5)
    key_positions = np.array([f['tail_power_and_tip_tcp_mm'][0] for f in live_frames])
    live_key = np.median(key_positions,axis=0)
    old_key = np.asarray(read(reference)['button_landmark']['confirmed_closed']['median_tcp_mm'])
    residual = float(live_key[2]-old_key[2])
    if not (.018 < residual/1000 < .042):
        raise RuntimeError('The current rear landmark falls outside the reviewed coarse geometry')
    tf = from_wxyz(start)
    axis = tf[:3,2].copy()
    axis[2] = 0.
    axis /= np.linalg.norm(axis)
    hand = np.asarray(read(hand_path)['T_camera_to_gripper'])
    scene = cKDTree(np.vstack([observe(view,hand) for view in [capture,*other_views]]))
    geom, links = load_geometry(root/'drone-battery-placement/git_flexiv_control/third_party/flexiv_rdk/resources')
    tool = read(capture/'manifest.json')['devices']['robot']['tool_readback']
    offset = from_wxyz(tool['tcp_in_flange_m_wxyz'])
    bias = tf @ inverse(forward(q0,geom)[-1] @ offset)
    if np.linalg.norm(bias[:3,3]) > .008:
        raise RuntimeError('Geometry does not agree with measured TCP')
    model = rdk.Model(r)
    limits = np.asarray(r.info().q_min),np.asarray(r.info().q_max)

    def check(distance_mm, up_mm, side_mm):
        lateral = np.cross([0.,0.,1.], axis)
        position_delta = (distance_mm*axis+side_mm*lateral+[0.,0.,up_mm])*.001
        q = q0.copy()
        minima = np.full(3,np.inf)
        q_samples = []
        for portion in np.linspace(0.,1.,max(5,int(np.ceil(distance_mm/2.))+1)):
            pose = start.copy()
            pose[:3] += portion*position_delta
            if portion:
                ok, next_q = model.reachable(pose.tolist(),q.tolist(),False)
                if not ok or np.max(abs(q-np.asarray(next_q))) > np.deg2rad(3.):
                    return None, 'inverse_kinematics'
                q = np.asarray(next_q)
            transforms = [bias@f for f in forward(q,geom)]
            world_tool = transforms[-1]@offset
            tool_gap = min(point_distance(scene,world_tool,*part) for part in tool_parts)
            arm_gap = min(point_distance(scene,link,*box) for link,box in zip(transforms,links))
            margin = reserve(q,limits)
            minima = np.minimum(minima,(tool_gap*1000.,arm_gap*1000.,margin))
            if minima[0] < 14. or minima[1] < 25. or minima[2] < 5.:
                return None, {'portion':float(portion),'minimum_gaps_and_margin':minima.tolist()}
            q_samples.append(q.tolist())
        return {'goal':pose.tolist(),'distance_mm':distance_mm,'up_mm':up_mm,'side_mm':side_mm,
                'observed_tool_gap_mm':float(minima[0]),'observed_arm_gap_mm':float(minima[1]),
                'minimum_joint_margin_deg':float(minima[2]),'joint_samples_rad':q_samples},None

    selected = None
    attempts = []
    nominal = min(19.,residual-8.)
    for distance in (nominal,16.,14.,12.,10.,8.,3.):
        if distance > nominal:
            continue
        for up, side in ((0.,0.),(3.,0.),(5.,0.),(5.,3.),(5.,-3.),(7.,0.),(7.,3.),(7.,-3.)):
            selected, reason = check(distance,up,side)
            attempts.append({'distance_mm':distance,'up_mm':up,'side_mm':side,'rejected':reason})
            if selected:
                break
        if selected:
            break
    result = {'capture':str(capture),'start_tcp':start.tolist(),'start_q':q0.tolist(),
              'tail_key_samples_tcp_mm':key_positions.tolist(),
              'estimated_distance_to_prior_fit_at_current_tail_mm':residual,'selected':selected,
              'attempts':attempts,'closure_authorized':False,
              'scope':'Fresh rear landmark and scene establish open preview only. The direct latch measurement and visible metal do not establish a bilateral grasp pose.'}
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('start_tcp','start_q','tail_key_samples_tcp_mm','attempts')},indent=2),flush=True)
    return 0 if selected else 1

if __name__=='__main__':
    raise SystemExit(main())
