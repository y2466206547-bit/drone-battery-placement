"""Use the current supported shell to plan an open-only rear alignment and near view."""
import argparse
from itertools import product
import json
from pathlib import Path

from flexivrdk import Model
import numpy as np
from scipy.spatial import cKDTree

from air3s_exposed_battery_side_photo_20261208 import margins_at
from air3s_new_station_align_20261208 import LIMITS, RESOURCE, read
from air3s_opposite_latch_clearance import forward, load_geometry, point_distance
from air3s_regrasp_closed_pad_screen_20261208 import OPEN
from air3s_regrasp_right_oblique_20261208 import sample_path
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from air3s_regrasp_space_20261208 import pose as tool_transform
from air3s_bilateral_latch_photo_20261208 import pose
from air3s_regrasp_threeview_approach_20261208 import execute, OPEN_MARGIN, PALM_MARGIN
from policy.deployment.hand_eye import from_wxyz, inverse
from policy.deployment.pick_place import within
from teaching.devices import Flexiv
from teaching.record import new_directory

CHECK = Path('/tmp/air3s-reset80-right-check-20261208/20261208T072805.417877Z')
REAR = Path('/tmp/air3s-reset80-rear-after-right-20261208/20261208T072930.930874Z')
REVIEW = Path('/tmp/air3s-reset80-current-clearance-20261208')
OUT = Path('/tmp/air3s-reset80-open-alignment-20261208')


def make_plan(arm, out, lateral_review=None):
    robot = arm.robot
    states = robot.states()
    start = np.asarray(states.tcp_pose)
    q0 = np.asarray(states.q)
    reference_folder = lateral_review.parent if lateral_review else CHECK
    reference_image = (reference_folder if lateral_review else REAR) / 'rgb/002.png'
    reference = read(reference_folder / 'result.json')
    if (not robot.stopped() or robot.busy() or robot.recovery()
            or not within(start, np.asarray(reference['tcp']), .0006, .007)
            or max(abs(q0 - reference['q'])) > np.deg2rad(.25)):
        raise RuntimeError('Robot does not match the current rear camera snapshot')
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

    selected = None
    rejects = []
    if lateral_review:
        error = read(lateral_review)['after_lateral_tail_to_tcp_mm']
        if not .7 <= abs(error) <= 3.:
            raise RuntimeError('Measured offset is outside the small open-jaw local adjustment range')
        end = start.copy()
        end[:3] += from_wxyz(start)[:3, 0] * error * .001
        segment, why = check_path(start, end, q0)
        plan = dict(start=start.tolist(), q0=q0.tolist(), geometry=measured, settings=read(LIMITS),
                    reference=str(reference_image), lateral_adjustment_tool_x_mm=error,
                    remaining_tail_error_only=True, reject=why,
                    selected=dict(route=[segment], at_grasp_position=False) if segment else None)
        (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
        return plan, gaps, check_path, geometry, qlim

    centre = measured['rear_center_mm'][1] * .001
    yaw, pitch = measured['body_yaw_deg'], measured['body_pitch_deg']
    middle_points = ((.098, start[2]), (.103, .079), (.094, .079))
    for x, z in product((.126, .121, .116), (.072, .076, .079)):
        y = centre + (x - measured['rear_center_mm'][0] * .001) * np.tan(np.deg2rad(yaw))
        end = pose(tool_transform(x, y, z, yaw, pitch))
        c = gaps(end)
        if min(c[:3]) < PALM_MARGIN or min(c[3:]) < OPEN_MARGIN:
            rejects.append([x, z, ['endpoint', c.tolist()]])
            continue
        direct, why = check_path(start, end, q0)
        if direct:
            selected = [direct]
            break
        rejects.append([x, z, why])
        for mx, mz in middle_points:
            mid = start.copy()
            mid[:3] = [mx, start[1], mz]
            first, a = check_path(start, mid, q0)
            if first is None:
                rejects.append([x, z, a])
                continue
            second, b = check_path(mid, end, np.asarray(first['q']))
            if second:
                selected = [first, second]
                break
            rejects.append([x, z, b])
        if selected:
            break
    plan = dict(start=start.tolist(), q0=q0.tolist(), geometry=measured, settings=read(LIMITS),
                reference=str(reference_image), rejects=rejects,
                selected=dict(route=selected, at_grasp_position=False) if selected else None)
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    return plan, gaps, check_path, geometry, qlim


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--lateral-review', type=Path)
    options = parser.parse_args()
    out = new_directory(OUT if not options.lateral_review else OUT.with_name(OUT.name+"-lateral"))
    print('OUTPUT', out.resolve(), flush=True)
    arm = Flexiv('Rizon4-REPLACE-ME', ['192.0.2.10'], capture_tool=True)
    plan, gaps, check_path, geometry, qlim = make_plan(arm, out, options.lateral_review)
    print('ROUTE', plan['selected'], 'rejections', plan.get('rejects', plan.get('reject')), flush=True)
    if options.execute and plan['selected']:
        execute(arm, plan, gaps, check_path, geometry, qlim, out)
