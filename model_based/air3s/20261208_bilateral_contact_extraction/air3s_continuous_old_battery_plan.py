from pathlib import Path
import json

import cv2
import flexivrdk as rdk
import numpy as np
from scipy.spatial import cKDTree

from air3s_opposite_latch_clearance import forward,load_geometry,point_distance
from air3s_prepare_for_guided_insertion_plan import root,read,reserve,observe,tool_parts
from air3s_guided_open_approach_plan import hand_path
from policy.deployment.hand_eye import from_wxyz,inverse,require_horizontal_guide_alignment
from policy.deployment.pick_place import differences
from teaching.check_table_depth import NativeDepthRegion,camera_model,plane_summary,rays_for_pixels

capture=Path('/tmp/air3s-live-scene-20261204/20261207T141001.854754Z')
prior_start=Path('/tmp/air3s-live-scene-20261204/20261207T140122.678307Z')
successful=Path('/tmp/air3s-live-scene-20261204/20261207T135154.390167Z')
guide_source=Path('/tmp/air3s-right-tip-regrasp-approach-20261207/20261207T134941.727383Z/plan.json')
output=Path('/tmp/air3s_continuous_old_battery_plan.json')

def markers(folder,marks,roi,hand):
    md=read(folder/'manifest.json')['devices']['camera']
    cm=camera_model(md['rgb'])
    surf=NativeDepthRegion(md,cm,roi)
    rays=rays_for_pixels(marks,cm)
    data=[]
    for record in map(json.loads,(folder/'camera.jsonl').read_text().splitlines()):
        depth=cv2.imread(str(folder/record['depth_file']),-1)*record['depth_mm_per_unit']
        plane=plane_summary(surf.points(depth)[0])
        if not plane or plane['fraction_within_3mm']<.68:
            raise RuntimeError(f'Battery tail ROI does not have a reliable depth fit at {folder}')
        n=np.asarray(plane['normal_color'])
        pts=rays*((plane['optical_axis_z_mm']*n[2])/(rays@n))[:,None]*.001
        world=from_wxyz(record['tcp_pose_m_wxyz'])@hand
        data.append(world[:3,:3]@pts.mean(axis=0)+world[:3,3])
    return np.median(data,axis=0)

def live_guide(hand,previous_axis,folder=capture):
    m=read(folder/'manifest.json')['devices']['camera']
    cm=camera_model(m['rgb'])
    if folder==prior_start:
        sensors=((286,333),(382,332))
        motors=(((176,322),(471,324)),((176,327),(471,328)),((177,333),(472,333)))
    else:
        sensors=((285,332),(382,331))
        motors=(((174,321),(471,323)),((175,326),(471,327)),((176,332),(472,332)))
    geometries=[([NativeDepthRegion(m,cm,(x-5,y-5,11,11)) for x,y in pair],rays_for_pixels(pair,cm))
                for pair in (sensors,*motors)]
    data=[]
    sensor_yaws=[]
    motor_yaws=[]
    for row in map(json.loads,(folder/'camera.jsonl').read_text().splitlines()):
        depth=cv2.imread(str(folder/row['depth_file']),-1)*row['depth_mm_per_unit']
        T=from_wxyz(row['tcp_pose_m_wxyz'])@hand
        for i,(regions,rays) in enumerate(geometries):
            z=[r.points(depth)[0][:,2] for r in regions]
            if i:
                z=[a[(a>=190)&(a<=750)] for a in z]
            if min(map(len,z))<10:
                raise RuntimeError('Rear sensor or motor station geometry lacks raw depth')
            marks=rays*np.array([np.median(a) for a in z])[:,None]*.001
            world=marks@T[:3,:3].T+T[:3,3]
            direction=np.cross(world[0]-world[1],[0.,0.,1.])
            direction/=np.linalg.norm(direction)
            yaw=float(np.rad2deg(np.arctan2(np.cross(previous_axis,direction)[2],previous_axis@direction)))
            if i:
                motor_yaws.append(yaw)
            else:
                data.append(world.mean(axis=0))
                sensor_yaws.append(yaw)
    sensor_yaw=float(np.median(sensor_yaws))
    motor_yaw=float(np.median(motor_yaws))
    if abs(sensor_yaw)>2. or abs(motor_yaw)>1.:
        raise RuntimeError(f'Station heading changed: rear sensors {sensor_yaw:.2f} deg and motors {motor_yaw:.2f} deg')
    return {'guide_datum_world_m':np.median(data,axis=0).tolist(),'guide_forward_world':previous_axis.tolist(),
            'rear_sensors_corroboration_deg':sensor_yaw,'motor_corroboration_deg':motor_yaw}

def main():
    robot=rdk.Robot('Rizon4-REPLACE-ME',network_interface_whitelist=['192.0.2.10'],verbose=False)
    if not (robot.operational() and robot.stopped() and robot.mode().name=='IDLE') or robot.fault() or robot.busy() or robot.recovery():
        raise RuntimeError('Current Rizon must be stationary and in remote IDLE')
    s=robot.states()
    start,q0=np.asarray(s.tcp_pose),np.asarray(s.q)
    current=read(capture/'device_readback.json')
    old=read(successful/'device_readback.json')
    dx,dr=differences(start,np.asarray(current['robot_after']['tcp_pose_m_wxyz']))
    if dx>.0006 or dr>.007 or np.max(abs(q0-np.asarray(current['robot_after']['q_rad'])))>np.deg2rad(.22):
        raise RuntimeError('Robot moved after fresh preparation capture')
    if not all(j['gFLT']=='0x00' and j['position_raw']<=4 for j in current['gripper_samples'][-3:]):
        raise RuntimeError('Opening before approach cannot be verified')
    if old['gripper_samples'][-1]['gOBJ']!=2 or old['gripper_samples'][-1]['requested_position_raw']!=154:
        raise RuntimeError('Previous proven release reference must have a detected held grip')
    hand=np.asarray(read(hand_path)['T_camera_to_gripper'])
    old_axis=np.asarray(read(guide_source)['guide_geometry']['guide_forward_world'])
    guide=live_guide(hand,old_axis)
    limits=read(root/'model_based/air3s/visual_pregrasp_limits.json')
    start_check=require_horizontal_guide_alignment(start,guide,limits)
    current_leds=markers(capture,[(338,384),(345,384),(352,384)],(304,364,67,35),hand)
    old_leds=markers(successful,[(344,429),(352,429),(362,429)],(321,416,48,25),hand)
    prior_fit=np.asarray(old['robot_after']['tcp_pose_m_wxyz'])
    expected=prior_fit[:3]+current_leds-old_leds
    provisional_z=float(expected[2])
    prior_guide=live_guide(hand,old_axis,prior_start)
    station_shift=np.asarray(guide['guide_datum_world_m'])-prior_guide['guide_datum_world_m']
    if abs(station_shift[2])>.0012 or np.linalg.norm(station_shift[:2])>.003:
        raise RuntimeError(f'Fixed station differs after reseating: {(station_shift*1000).round(2)} mm')
    # The tail LED fit sets horizontal alignment. Its height depends on how the battery sits.
    tip_local=np.array([0.,0.,.030])
    pitch_correction=(from_wxyz(prior_fit)[2,:3]-from_wxyz(start)[2,:3])@tip_local
    expected[2]=prior_fit[2]+pitch_correction+.00015
    change=expected-start[:3]
    extent=float(change@old_axis)
    side=np.cross([0.,0.,1.],old_axis)
    if not .035<extent<.065 or abs(change[2])>.003 or abs(change@side)>.003:
        raise RuntimeError(f'Current fit transfer is outside a continuous approach: {(change*1000).round(2).tolist()}')
    close=start.copy()
    close[:3]=expected
    pull=close.copy()
    pull[:3]-=.050*old_axis
    end_check=require_horizontal_guide_alignment(close,guide,limits)
    require_horizontal_guide_alignment(pull,guide,limits)
    scene=cKDTree(observe(capture,hand))
    geom,links=load_geometry(root/'drone-battery-placement/git_flexiv_control/third_party/flexiv_rdk/resources')
    tool=read(capture/'manifest.json')['devices']['robot']['tool_readback']
    offset=from_wxyz(tool['tcp_in_flange_m_wxyz'])
    bias=from_wxyz(start)@inverse(forward(q0,geom)[-1]@offset)
    if np.linalg.norm(bias[:3,3])>.008:
        raise RuntimeError('Physical robot TCP differs from known robot geometry')
    model=rdk.Model(robot)
    joints=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    q=q0.copy()
    prev=start
    route=[]
    for name,goal in [('approach',close),('extract',pull)]:
        min_gap=np.full(3,np.inf)
        for u in np.linspace(0.,1.,27):
            pose=prev+(goal-prev)*u
            if u:
                ok,next_q=model.reachable(pose.tolist(),q.tolist(),False)
                if not ok or np.max(abs(q-np.asarray(next_q)))>np.deg2rad(2.):
                    raise RuntimeError('Joint branch discontinuity on '+name)
                q=np.asarray(next_q)
            frames=[bias@frame for frame in forward(q,geom)]
            gaps=(min(point_distance(scene,frames[-1]@offset,*part) for part in tool_parts)*1000.,
                  min(point_distance(scene,frame,*part) for frame,part in zip(frames,links))*1000.,
                  reserve(q,joints))
            min_gap=np.minimum(min_gap,gaps)
            if min_gap[0]<2.8 or min_gap[1]<23. or min_gap[2]<5.:
                raise RuntimeError(f'{name} blocked at u={u:.2f}: tool/arm/joint {min_gap.round(2).tolist()}')
        route.append({'name':name,'minimum_clearances':min_gap.tolist(),'goal':goal.tolist()})
        prev=goal
    report={'capture':str(capture),'previous_success_capture':str(successful),'start_tcp':start.tolist(),'start_q':q0.tolist(),
            'guide':guide,'start_check':start_check,'close_check':end_check,'route':route,
             'height_reference':{'strategy':'Transfer confirmed bilateral fit height in the same fixture',
                      'prior_tcp_z_mm':float(prior_fit[2]*1000.),
                      'tail_landmark_tcp_z_mm':provisional_z*1000.,
                      'planned_tcp_z_mm':float(expected[2]*1000.),
                      'static_body_datum_shift_mm':(station_shift*1000.).tolist()},
            'approach_axial_mm':1000.*extent,'grasp_target_raw':154,'travel_after_closing_mm':50.,
            'where_tool_ends_in_gallery':'Battery front remains in the guide as in the prior confirmed 50 mm supported release.'}
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('start_tcp','start_q')},indent=2),flush=True)

if __name__=='__main__':
    main()
