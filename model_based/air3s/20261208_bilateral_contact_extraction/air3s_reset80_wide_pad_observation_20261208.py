"""Position the open pads at a checked standoff along the current battery axis."""
import argparse
import json
from pathlib import Path

from flexivrdk import Model
import numpy as np
from scipy.spatial import cKDTree

from air3s_exposed_battery_side_photo_20261208 import margins_at
from air3s_new_station_align_20261208 import LIMITS, RESOURCE, read
from air3s_opposite_latch_clearance import forward, load_geometry, point_distance
from air3s_regrasp_closed_pad_screen_20261208 import OPEN
from air3s_bilateral_latch_photo_20261208 import pose
from air3s_regrasp_space_20261208 import pose as tool_matrix
from air3s_regrasp_right_oblique_20261208 import sample_path
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from air3s_regrasp_threeview_approach_20261208 import execute, OPEN_MARGIN, PALM_MARGIN
from policy.deployment.hand_eye import from_wxyz, inverse
from policy.deployment.pick_place import within
from teaching.devices import Flexiv
from teaching.record import new_directory

REVIEW = Path('/tmp/air3s-reset80-current-clearance-20261208')
OUT = Path('/tmp/air3s-reset80-wide-pad-observation-20261208')


def make_plan(arm, out, capture):
    robot = arm.robot
    states = robot.states()
    start = np.asarray(states.tcp_pose)
    q0 = np.asarray(states.q)
    reference = read(capture/'result.json')
    pair = read(capture/'mirror_contact_review.json')
    if (not robot.stopped() or robot.busy() or robot.recovery()
            or not within(start,np.asarray(reference['tcp']),.00065,.007)
            or max(abs(q0-reference['q']))>np.deg2rad(.27)):
        raise RuntimeError('Robot no longer matches the last observed centred rear pose')
    measured = read(REVIEW / 'review.json')['geometry']
    points = np.load(REVIEW / 'current_cloud.npy')
    geometry, links = load_geometry(RESOURCE)
    offset = from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    bias = from_wxyz(start) @ inverse(forward(q0, geometry)[-1] @ offset)
    if np.linalg.norm(bias[:3, 3]) > .008:
        raise RuntimeError('Measured TCP and tool model disagree')
    local = (points - bias[:3, 3]) @ bias[:3, :3]
    pedestal = (np.linalg.norm(local[:, :2], axis=1) <= .080) & (local[:, 2] >= -.003) & (local[:, 2] <= .150)
    tree = cKDTree(points[~pedestal])
    model = Model(robot)
    qlim = np.array(robot.info().q_min), np.array(robot.info().q_max)

    def gaps(p):
        trans = from_wxyz(p)
        return np.array([point_distance(tree, trans, *box) * 1000. for box in OPEN])

    def check_path(a, b, q):
        minima = np.full(4, np.inf)
        condition = 0.
        for i, p in enumerate(sample_path(np.asarray(a), np.asarray(b))):
            if i:
                reachable, next_q = model.reachable(p.tolist(), q.tolist(), False)
                next_q = np.asarray(next_q)
                if not reachable or max(abs(next_q - q)) > np.deg2rad(4.):
                    return None, ['ik', i]
                q = next_q
            sigma, cond = jacobian_metrics(q, geometry)
            if sigma < .083 or cond > 13.2:
                return None, ['configuration', i, sigma, cond]
            c = gaps(p)
            _, links_gap, reserve = margins_at(q, geometry, links, offset, bias, OPEN, tree, qlim)
            current = np.array([min(c[:3]), min(c[3:]), links_gap, reserve])
            if np.any(current < [PALM_MARGIN, OPEN_MARGIN, 24., 5.2]):
                return None, ['clearance', i, current.tolist()]
            minima = np.minimum(minima, current)
            condition = max(condition, cond)
        return dict(goal=np.asarray(b).tolist(), q=q.tolist(), minimum_margins_mm=minima[:3].tolist(),
                    joint_reserve_deg=minima[-1], max_jacobian_condition=condition), None

    centre=np.mean([pair['left_measured_world_mm'],pair['right_mirrored_world_mm']],axis=0)*.001
    yaw,pitch=measured['body_yaw_deg'],measured['body_pitch_deg']
    roll=float(np.rad2deg(np.arcsin(pair['symmetry_normal'][2])))
    selected=None
    rejected=[]
    for x in (.142,.137,.132):
        y=centre[1]+(x-centre[0])*np.tan(np.deg2rad(yaw))
        for z in (.082,.087,.092):
            end=pose(tool_matrix(x,y,z,yaw,pitch,roll))
            direct,why=check_path(start,end,q0)
            if direct:
                selected=[direct]
                break
            rejected.append(dict(target=end.tolist(),reject=why))
            mid=start.copy()
            mid[2]=z
            lift,why=check_path(start,mid,q0)
            if lift:
                advance,why=check_path(mid,end,np.asarray(lift['q']))
                if advance:
                    selected=[lift,advance]
                    break
            rejected.append(dict(target=end.tolist(),reject=why))
        if selected:
            break
    plan = dict(start=start.tolist(),q0=q0.tolist(),geometry=measured,settings=read(LIMITS),
                measured_contact_centre_world_mm=(1000.*centre).tolist(),
                reference=str(capture/'rgb/002.png'),
                selected=dict(route=selected,at_grasp_position=False) if selected else None,rejections=rejected)
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    return plan, gaps, check_path, geometry, qlim


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--capture',type=Path,required=True)
    opts=parser.parse_args()
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    plan,gaps,check_path,geometry,qlim=make_plan(arm,out,opts.capture)
    print('OPEN_ROUTE',plan['selected'],'rejections',len(plan['rejections']),flush=True)
    if opts.execute and plan['selected']:
        execute(arm,plan,gaps,check_path,geometry,qlim,out)
