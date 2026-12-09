"""Visually centre a stationary open tool from a rear-view workcell snapshot."""
import argparse
import cv2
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
from air3s_regrasp_threeview_approach_20261208 import execute, OPEN_MARGIN, PALM_MARGIN
from policy.deployment.hand_eye import from_wxyz, inverse
from policy.deployment.pick_place import within
from teaching.devices import Flexiv
from teaching.check_table_depth import NativeDepthRegion, camera_model, rays_for_pixels
from air3s_regrasp_observation_20261208 import HAND
from air3s_reset80_center_review_20261208 import measure
from teaching.record import new_directory

REVIEW = Path('/tmp/air3s-reset80-current-clearance-20261208')
OUT = Path('/tmp/air3s-reset80-return-center-20261208')


def lateral_reference(folder, centered=False):
    metadata = read(folder/'manifest.json')['devices']['camera']
    k = camera_model(metadata['rgb'])
    sensors, roi, edges = (
        ([(596,523),(719,521)], (610,674,114,65), (((589,684),(746,684)),((590,705),(745,705)),((589,670),(746,670))))
        if centered else
        ([(323,316),(397,315)],(341,401,66,43),(((331,417),(422,417)),((332,431),(422,431)),((333,441),(422,441))))
    )
    sensor_rays = rays_for_pixels(sensors,k)
    regions = [NativeDepthRegion(metadata,k,(x-5,y-5,11,11)) for x,y in sensors]
    rows = list(map(json.loads,(folder/'camera.jsonl').read_text().splitlines()))
    sensor_pair = []
    for row in rows:
        raw = cv2.imread(str(folder/row['depth_file']),cv2.IMREAD_UNCHANGED)*row['depth_mm_per_unit']
        samples = [r.points(raw)[0][:,2] for r in regions]
        if min(map(len,samples))<15:
            raise RuntimeError('Airframe marks lack valid depth')
        rgb_points = sensor_rays*np.array([np.median(values) for values in samples])[:,None]
        points = rgb_points@HAND[:3,:3].T+HAND[:3,3]*1000.
        sensor_pair.append(dict(centre_x_mm=float(points.mean(axis=0)[0]), width_mm=float(np.linalg.norm(points[0]-points[1]))))
    tail, image = measure(folder,roi,edges,HAND)
    tail_x = float(np.median([a for row in tail for a in row['tool_lateral_mm']]))
    frame_x = float(np.median([x['centre_x_mm'] for x in sensor_pair]))
    if abs(tail_x-frame_x)>3.5 or not (abs(frame_x)<4. if centered else 16.<abs(frame_x)<28.):
        raise RuntimeError(f'Airframe and exposed battery centres disagree: {frame_x:.2f}, {tail_x:.2f} mm')
    for x,y in sensors:
        cv2.circle(image,(x,y),6,(65,240,255),2)
    return rows,dict(airframe= sensor_pair, airframe_center_x_mm=frame_x, tail_center_x_mm=tail_x),image


def make_plan(arm, out, capture, returning):
    robot = arm.robot
    states = robot.states()
    start = np.asarray(states.tcp_pose)
    q0 = np.asarray(states.q)
    reference = read(returning/'result.json')
    rows, reference_data, figure = lateral_reference(capture)
    if (not robot.stopped() or robot.busy() or robot.recovery()
            or not within(start,np.asarray(reference['tcp']),.00065,.007)
            or not within(start,np.asarray(rows[-1]['tcp_pose_m_wxyz']),.00065,.007)
            or max(abs(q0-reference['q']))>np.deg2rad(.27)):
        raise RuntimeError('Robot no longer matches the newly measured rear view')
    cv2.imwrite(str(out/'before_center_marks.png'),figure)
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

    goal = start.copy()
    lateral = from_wxyz(start)[:3,0].copy()
    lateral[2]=0.
    lateral/=np.linalg.norm(lateral)
    goal[:3] += lateral*reference_data['airframe_center_x_mm']*.001
    selected, why = check_path(start,goal,q0)
    plan = dict(start=start.tolist(),q0=q0.tolist(),geometry=measured,settings=read(LIMITS),
                reference=str(capture/'rgb/002.png'),reference_measurement=reference_data,
                selected=dict(route=[selected],at_grasp_position=False) if selected else None,reject=why)
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    return plan, gaps, check_path, geometry, qlim


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--verify-after', type=Path)
    parser.add_argument('--returned-run', type=Path)
    options = parser.parse_args()
    if options.verify_after:
        _, measured, figure = lateral_reference(options.verify_after, centered=True)
        (options.verify_after/'rear_center_review.json').write_text(json.dumps(measured,indent=2)+'\n')
        cv2.imwrite(str(options.verify_after/'after_center_marks.png'),figure)
        print('CENTER_RESULT', measured, flush=True)
        raise SystemExit(0)
    if not options.capture or not options.returned_run:
        parser.error('--capture and --returned-run are required for planning')
    out = new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    plan,gaps,check_path,geometry,qlim=make_plan(arm,out,options.capture,options.returned_run)
    print('REAR_CENTRE',plan['reference_measurement'],'ROUTE',plan['selected'],'reject',plan['reject'],flush=True)
    if options.execute and plan['selected']:
        execute(arm,plan,gaps,check_path,geometry,qlim,out)
