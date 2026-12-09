"""Search a lower, more lateral camera path for the right broad-pad contact surface."""
import argparse
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from pathlib import Path
import signal
import time

import cv2
from flexivrdk import Mode, Model
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from air3s_bilateral_latch_photo_20261208 import pose
from air3s_reset80_left_photo_20261208 import HD, scene, margins_at
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import ARCHIVE, LIMITS, read, records
from air3s_prepare_for_guided_insertion_plan import observe, tool_parts
from air3s_regrasp_observation_20261208 import HAND, UP
from air3s_reset80_left_photo_20261208 import SUPPORT
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from policy.deployment.hand_eye import from_wxyz, inverse
from policy.deployment.live_approach import motion_mode, robot_sample
from policy.deployment.pick_place import TaskConfig, differences, within
from teaching.camera_snapshot import PROFILE, check_camera, save_snapshot
from teaching.check_table_depth import NativeDepthRegion, camera_model, rays_for_pixels
from teaching.devices import Flexiv, Orbbec
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

REFERENCE=ARCHIVE/'20261208T073623.525261Z'
REAR=ARCHIVE/'20261208T072805.417877Z'
CURRENT_RIGHT=REAR/'right'
LEFT=ARCHIVE/'20261208T071623.130418Z'
PRIOR_RIGHT=ARCHIVE/'20261208T055929.527213Z/right'
OUT=Path('/tmp/air3s-reset80-staged-camera-path-20261208')
SERIAL='CV28460000FJ'
MIN_SIGMA=.083
MAX_CONDITION=13.5
TOOL_MARGIN_MM=22.
ARM_MARGIN_MM=24.
TARGETS=np.array([[x,-.668,z] for x,z in product((.156,.169,.181,.196),(.046,.055,.065))])
FEATURE_CENTER=np.median(TARGETS,axis=0)


def sample_path(a,b):
    distance,angle=differences(a,b)
    n=max(3,1+int(np.ceil(max(distance/.005,angle/.026))))
    t=np.linspace(0.,1.,n)
    rot=Slerp([0.,1.],Rotation.from_quat(np.array([a,b])[:,[4,5,6,3]]))(t)
    return np.c_[(1.-t[:,None])*a[:3]+t[:,None]*b[:3],rot.as_quat()[:,[3,0,1,2]]]


def camera_view(center,roll,aim):
    direction=aim-center
    direction/=np.linalg.norm(direction)
    vertical=-UP+direction*(direction@UP)
    vertical/=np.linalg.norm(vertical)
    cam=np.eye(4)
    cam[:3,:3]=np.column_stack((np.cross(vertical,direction),vertical,direction))
    cam[:3,:3]=cam[:3,:3]@Rotation.from_euler('z',roll,degrees=True).as_matrix()
    cam[:3,3]=center
    return cam


def wait_id(robot):
    s=robot_sample(robot,Mode.IDLE)
    if not robot.stopped() or robot.busy() or robot.recovery():
        raise RuntimeError('Expected stationary ready IDLE')
    return s


def repeated_photo_cloud(folder):
    # Keep surface returns from the new viewpoint only where another stationary
    # frame measured a nearby point. All other views stay in the collision map.
    meta=read(folder/'manifest.json')['devices']['camera']
    p=meta['rgb']['profile']
    roi=(0,int(p['height']*.35),p['width'],p['height']-int(p['height']*.35))
    projection=NativeDepthRegion(meta,camera_model(meta['rgb']),roi)
    frames=[]
    for row in records(folder):
        d=cv2.imread(str(folder/row['depth_file']),cv2.IMREAD_UNCHANGED)*row['depth_mm_per_unit']
        cloud=projection.points(d)[0]
        cloud=cloud[(cloud[:,2]>85.)&(cloud[:,2]<1000.)][::4]*.001
        local=cloud@HAND[:3,:3].T+HAND[:3,3]
        self_tool=np.zeros(len(local),dtype=bool)
        for low,high in tool_parts:
            self_tool|=np.all((local>=low-.009)&(local<=high+.009),axis=1)
        tcp=from_wxyz(row['tcp_pose_m_wxyz'])
        frames.append(local[~self_tool]@tcp[:3,:3].T+tcp[:3,3])
    trees=[cKDTree(points) for points in frames]
    output=[]
    for i,points in enumerate(frames):
        repeated=np.zeros(len(points),dtype=bool)
        for j,tree in enumerate(trees):
            if j!=i:
                repeated|=tree.query(points,distance_upper_bound=.004)[0]<.004
        output.append(points[repeated])
    verified=np.vstack(output)
    print('NEW_DEPTH_REPEATABILITY',sum(map(len,frames)),len(verified),flush=True)
    return verified


def make_plan(arm,cached=None,return_capture=None):
    robot=arm.robot
    start=wait_id(robot)['tcp_pose_m_wxyz']
    q0=np.array(robot.states().q)
    ref=read(REFERENCE/'result.json')
    ref_tool=read(SUPPORT/'device_readback.json')['robot_after']
    if arm.metadata['tool_readback']!=ref_tool['tool']:
        raise RuntimeError('Active tool differs from the recorded setup')
    if return_capture is not None:
        photo=return_capture/'right'
        captured_pose=np.asarray(records(photo)[-1]['tcp_pose_m_wxyz'])
        if not within(start,captured_pose,.00065,.008):
            raise RuntimeError('Arm moved since the synchronized right-side snapshot')
    elif not within(start,np.array(ref['tcp']),.0007,.008) or np.max(abs(q0-ref['q']))>np.deg2rad(.3):
        raise RuntimeError('Arm differs from the recorded rear observation pose')
    _,_,_,_,rough,geometry,links,offset,bias,boxes=scene(
        arm,np.array(ref_tool['tcp_pose_m_wxyz']),np.array(ref_tool['q_rad']))
    def environment_points(folder,confirm=False):
        points=repeated_photo_cloud(folder) if confirm else observe(folder,HAND)
        local=(points-bias[:3,3])@bias[:3,:3]
        pedestal=(np.linalg.norm(local[:,:2],axis=1)<=.080)&(local[:,2]>=-.003)&(local[:,2]<=.150)
        return points[~pedestal]

    cloud=np.vstack([rough.data,environment_points(REFERENCE),
                     environment_points(LEFT),environment_points(CURRENT_RIGHT,confirm=True)])
    if return_capture is not None:
        cloud=np.vstack([cloud,environment_points(photo,confirm=True)])
    tree=cKDTree(cloud)
    model=Model(robot)
    qlim=np.array(robot.info().q_min),np.array(robot.info().q_max)
    optics=camera_model(read(PRIOR_RIGHT/'manifest.json')['devices']['camera']['rgb'])
    reject={}
    conditioning_failures=[]

    def checked(a,b,q,departing=False):
        previous_gap=-np.inf
        minima=np.full(3,np.inf)
        min_sigma=np.inf
        max_cond=0.
        joint_path=[]
        for i,p in enumerate(sample_path(np.asarray(a),np.asarray(b))):
            q=np.asarray(q)
            if i:
                ok,qn=model.reachable(p.tolist(),q.tolist(),False)
                if not ok or max(abs(np.asarray(qn)-q))>np.deg2rad(3.8):
                    return None,'ik_or_branch'
                q=np.asarray(qn)
            sigma,cond=jacobian_metrics(q,geometry)
            if sigma<MIN_SIGMA or cond>MAX_CONDITION:
                if len(conditioning_failures)<24:
                    conditioning_failures.append(dict(sample=i,tcp=p.tolist(),q_deg=np.rad2deg(q).tolist(),
                                                       sigma=sigma,condition=cond))
                return None,'jacobian'
            margins=margins_at(q,geometry,links,offset,bias,boxes,tree,qlim)
            growing=(departing and margins[0]>=4.0 and margins[0]>=previous_gap-.16)
            if margins[1]<ARM_MARGIN_MM or margins[2]<5.4 or (margins[0]<TOOL_MARGIN_MM and not growing):
                if return_capture is not None:
                    print('RETURN_CLEARANCE',i,p.tolist(),margins.tolist(),flush=True)
                return None,'clearance'
            previous_gap=margins[0]
            minima=np.minimum(minima,margins)
            min_sigma=min(sigma,min_sigma)
            max_cond=max(cond,max_cond)
            joint_path.append(q.tolist())
        return dict(goal=np.asarray(b).tolist(),goal_q=q.tolist(),joint_path=joint_path,
                    minimum_margins=minima.tolist(),minimum_scaled_sigma=min_sigma,maximum_condition=max_cond),None

    if return_capture is not None:
        original=read(return_capture/'plan.json')
        if original['settings']!=read(LIMITS) or original['tool']!=arm.metadata['tool_readback']:
            raise RuntimeError('Setup or protection changed since the captured run')
        selection=original['selected']
        rear_high=np.asarray(selection['back']['goal'])
        rear=np.asarray(ref['tcp'])
        tested=[]
        return_steps=None
        safe_high=None
        for up,backward in ((0.,0.),(.025,0.),(.038,0.),(.055,0.),(.075,0.),(.04,.024),(.06,.035)):
            goals=[]
            if up:
                raised=start.copy()
                raised[2]+=up
                raised[0]-=backward
                goals.append(('clear_right_observation',raised))
            high=rear_high.copy()
            high[2]+=up
            goals.extend((('return_above_rear',high),('return_to_rear_observation',rear)))
            q=q0
            a=start
            route=[]
            for label,target in goals:
                leg,reason=checked(a,target,q)
                if not leg:
                    tested.append(dict(lift_m=up,backoff_m=backward,stage=label,failure=reason))
                    if label=='return_to_rear_observation' and route and safe_high is None:
                        safe_high=route.copy()
                    break
                leg['label']=label
                route.append(leg)
                a,q=leg['goal'],leg['goal_q']
            else:
                return_steps=route
                break
        exact=return_steps is not None
        if return_steps is None:
            return_steps=safe_high
        if return_steps is None:
            raise RuntimeError(f'Could not verify a departure or raised return route: {tested}')
        original.update(start=start.tolist(),start_q=q0.tolist(),return_only=True,return_steps=return_steps,
                        exact_rear_pose=exact,
                        rejected_returns=tested,previous_rgb=str(photo/'rgb/002.png'),right_capture=str(photo))
        return original,checked,geometry

    if cached is not None:
        if (not cached['selected'] or not within(start,np.array(cached['start']),.0007,.008)
                or max(abs(q0-cached['start_q']))>np.deg2rad(.3)
                or cached['tool']!=arm.metadata['tool_readback'] or cached['settings']!=read(LIMITS)):
            raise RuntimeError('Cached route no longer matches the current configuration')
        route=cached['selected']
        actual=start
        q=q0
        keys=('retreat','shift','lift','entry','move','reverse','back','lower')
        for key in keys:
            updated,reason=checked(actual,route[key]['goal'],q,departing=(key in ('retreat','shift')))
            if not updated:
                raise RuntimeError(f'Cached route failed {key}: {reason}')
            route[key]=updated
            actual=np.array(updated['goal'])
            q=np.array(updated['goal_q'])
        cached.update(start=start.tolist(),start_q=q0.tolist(),revalidated_cached_route=True)
        return cached,checked,geometry

    base=np.asarray(read(REAR/'result.json')['view']['goal'])
    camera=from_wxyz(base)@HAND
    renders=[]
    for dx,dy,dz in product((.016,.029,.042,.055,.071),(-.004,-.011,-.019,-.028,-.038),
                            (-.013,-.023,-.038,-.052)):
        target=base.copy()
        target[:3]+=[dx,dy,dz]
        cam=from_wxyz(target)@HAND
        center=cam[:3,3]
        corners=(TARGETS-center)@cam[:3,:3]
        uv=cv2.projectPoints(corners,np.zeros(3),np.zeros(3),*optics)[0].reshape(-1,2)
        bearing=float(np.rad2deg(np.arctan2(-.668-center[1],FEATURE_CENTER[0]-center[0])))
        elevation=float(np.rad2deg(np.arctan2(center[2]-FEATURE_CENTER[2],np.linalg.norm(center[:2]-FEATURE_CENTER[:2]))))
        if (bearing<15.5 or elevation>29. or target[2]<.054 or corners[:,2].min()<.155
                or np.any(uv[:,0]<200) or np.any(uv[:,0]>1080) or np.any(uv[:,1]<155) or np.any(uv[:,1]>585)):
            continue
        score=min(bearing,23.)-.55*elevation-18*np.linalg.norm(np.array([dx,dy,dz]))
        renders.append(dict(goal=target.tolist(),camera_center=center.tolist(),bearing_deg=bearing,
                            elevation_deg=elevation,projected_right_patch_pixels=np.round(uv,1).tolist(),score=score))
    candidates=[]
    lifts={}
    clear=start.copy()
    clear[0]=.086
    retreat,reason=checked(start,clear,q0,departing=True)
    if retreat is None:
        return dict(selected=None, projected_pose_candidates=len(renders), start=start.tolist(),
                    rejected={'open_retreat':reason}),checked,geometry
    lateral_base=np.asarray(read(REAR/'result.json')['tcp'])
    shift,reason=checked(clear,lateral_base,retreat['goal_q'],departing=True)
    if not shift:
        return dict(start=start.tolist(),start_q=q0.tolist(),tool=arm.metadata['tool_readback'],
                    selected=None,projected_pose_candidates=len(renders),rejected={'rear_departure':reason},
                    settings=read(LIMITS),previous_rgb=str(REFERENCE/'rgb/002.png')),checked,geometry
    for dz in (.065,.085):
        lifted=lateral_base.copy()
        lifted[2]+=dz
        lift,reason=checked(lateral_base,lifted,np.array(shift['goal_q']))
        if not lift:
            reject['lift_'+reason]=reject.get('lift_'+reason,0)+1
            continue
        entry,reason=checked(lift['goal'],base,lift['goal_q'])
        if not entry:
            reject['known_view_'+reason]=reject.get('known_view_'+reason,0)+1
            continue
        for view in sorted(renders,key=lambda candidate:-candidate['score'])[:22]:
            end=np.asarray(view['goal'])
            excursion,reason=checked(entry['goal'],end,entry['goal_q'])
            if not excursion:
                reject['view_'+reason]=reject.get('view_'+reason,0)+1
                continue
            reverse,reason=checked(end,entry['goal'],excursion['goal_q'])
            if not reverse:
                reject['reverse_'+reason]=reject.get('reverse_'+reason,0)+1
                continue
            back,reason=checked(reverse['goal'],lift['goal'],reverse['goal_q'])
            if not back:
                reject['return_'+reason]=reject.get('return_'+reason,0)+1
                continue
            lower,reason=checked(lift['goal'],lateral_base,back['goal_q'])
            if not lower:
                reject['lower_'+reason]=reject.get('lower_'+reason,0)+1
                continue
            candidates.append(dict(view=view,retreat=retreat,shift=shift,lift=lift,entry=entry,
                                   move=excursion,reverse=reverse,back=back,lower=lower))
            break
        if candidates:
            break
    report=dict(start=start.tolist(),start_q=q0.tolist(),tool=arm.metadata['tool_readback'],
                projected_pose_candidates=len(renders),rejected=reject,conditioning_failures=conditioning_failures,
                selected=candidates[0] if candidates else None,settings=read(LIMITS),
                previous_rgb=str(REFERENCE/'rgb/002.png'))
    return report,checked,geometry


def estimate_patch(folder):
    meta=read(folder/'manifest.json')['devices']['camera']
    intr=camera_model(meta['rgb'])
    counts=[]
    midpoints=[]
    sampled=[]
    for row in records(folder):
        tcp=from_wxyz(row['tcp_pose_m_wxyz'])
        cam=tcp@HAND
        cp=(TARGETS-cam[:3,3])@cam[:3,:3]
        uv=cv2.projectPoints(cp,np.zeros(3),np.zeros(3),*intr)[0].reshape(-1,2)
        bounds=np.r_[np.floor(uv.min(axis=0)-23),np.ceil(uv.max(axis=0)-uv.min(axis=0)+46)]
        depth=cv2.imread(str(folder/row['depth_file']),cv2.IMREAD_UNCHANGED)*row['depth_mm_per_unit']
        cloud=NativeDepthRegion(meta,intr,tuple(bounds.astype(int))).points(depth)[0]
        pts=cloud@cam[:3,:3].T+1000.*cam[:3,3]
        kept=pts[np.all((pts>=[155.,-680.,46.])&(pts<=[197.,-658.,74.]),axis=1)]
        counts.append(len(kept))
        if len(kept)>25:
            midpoints.append(np.median(kept,axis=0).tolist())
            detail=[]
            for lo,hi in ((155.,169.),(169.,183.),(183.,197.)):
                data=kept[(kept[:,0]>=lo)&(kept[:,0]<hi)]
                detail.append(int(len(data)))
            sampled.append(detail)
    return dict(estimated_surface_window_points=counts,estimated_surface_centers_world_mm=midpoints,
                axial_bin_point_counts=sampled,
                scope='Depth support inside the predicted exterior side region. Visual review is needed to confirm the photographed face and fixture.')


def verify_camera(reference,live,out):
    gray=cv2.imread(str(reference),cv2.IMREAD_GRAYSCALE)
    hd_reference=gray.shape[1]==1280
    top,bottom,left,right=(327,569,534,755) if hd_reference else (279,453,282,406)
    crop=np.s_[top:bottom,left:right]
    template=gray[crop]
    maps=None
    if live.metadata['rgb']['profile']['width']!=gray.shape[1]:
        before=read(reference.parent.parent/'manifest.json')['devices']['camera']
        y,x=np.mgrid[top:bottom,left:right]
        rays=rays_for_pixels(np.c_[x.ravel(),y.ravel()],camera_model(before['rgb']))
        image_points=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),*camera_model(live.metadata['rgb']))[0]
        maps=tuple(image_points[:,:,i].reshape(x.shape).astype(np.float32) for i in (0,1))
    scores=[]
    deadline=time.monotonic()+8.
    warm=time.monotonic()+1.3
    try:
        while time.monotonic()<deadline:
            frame=live.read()
            if frame is None or time.monotonic()<warm:
                continue
            live_gray=cv2.cvtColor(frame['rgb_image'],cv2.COLOR_BGR2GRAY)
            scene=live_gray[crop] if maps is None else cv2.remap(live_gray,*maps,cv2.INTER_LINEAR)
            scores.append(float(cv2.matchTemplate(scene,template,cv2.TM_CCOEFF_NORMED)[0,0]))
            threshold=.92 if maps is None else .88
            if len(scores)>=3 and min(scores[-3:])>=threshold:
                return scores[-3:]
        if scores:
            cv2.imwrite(str(out/'preflight_mismatch.png'),frame['rgb_image'])
            raise RuntimeError(f'Airframe or battery no longer matches the rear RGB-D: {scores[-3:]}')
        return []
    finally:
        print('CAMERA_PREFLIGHT',live.metadata['rgb']['profile'],len(scores),scores[-3:],flush=True)


def execute(arm,plan,checked,geometry,out):
    robot=arm.robot
    limits=plan['settings']
    qmin,qmax=np.array(robot.info().q_min),np.array(robot.info().q_max)
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.guard_jaws=lambda port,reconnect_idle=False:open_status(port,startup=reconnect_idle)
    runner.GATE_POSITION=.00105
    runner.GATE_ANGLE=.012
    controls=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.072,
                     max_force_change_n=limits['force_change_stop_n'],
                     contact_wrench_limit_n_nm=[limits['absolute_axis_force_stop_n']]*3+
                                                  [limits['absolute_axis_torque_stop_nm']]*3)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)
    check_camera()
    measured=[]

    with (out/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**fields):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**fields),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,fields,flush=True)
        try:
            with serial_port('/dev/ttyUSB0') as port:
                match=[]
                profiles=(HD,PROFILE) if plan.get('return_only') else (PROFILE,HD)
                for profile in profiles:
                    with closing(Orbbec(profile[2],exact_rgb=profile,exact_depth=profile)) as camera:
                        if camera.metadata['serial']!=SERIAL:
                            raise RuntimeError('Unexpected wrist camera')
                        match=verify_camera(Path(plan['previous_rgb']),camera,out)
                    if match:
                        break
                if not match:
                    raise RuntimeError('The wrist camera delivered no usable synchronized frames on either profile')
                base=runner.baseline(robot,Mode.IDLE,np.array(plan['start']),port)
                log('preflight',wrench_world=base.tolist(),scene_agreement=match,jaw=open_status(port))
                def guard(device,mode):
                    s=robot_sample(device,mode)
                    q=np.array(device.states().q)
                    w=s['wrench']
                    d=w-base
                    values=[np.max(abs(w[:3])),np.linalg.norm(d[:3]),np.max(abs(w[3:])),np.linalg.norm(d[3:])]
                    caps=[limits[key] for key in ('absolute_axis_force_stop_n','force_change_stop_n',
                                                'absolute_axis_torque_stop_nm','torque_change_stop_nm')]
                    sigma,cond=jacobian_metrics(q,geometry)
                    measured.append((sigma,cond,*map(float,values)))
                    if any(a>=b for a,b in zip(values,caps)):
                        log('wrench_stop',wrench_world=w.tolist(),magnitudes=list(map(float,values)))
                        raise RuntimeError('Configured external force or torque protection reached')
                    if min(np.minimum(q-qmin,qmax-q))<np.deg2rad(4.8) or sigma<MIN_SIGMA or cond>MAX_CONDITION:
                        log('joint_stop',sigma=sigma,condition=cond,q_rad=q.tolist())
                        raise RuntimeError('Measured joint configuration left checked conditioning')
                    return s
                runner.robot_sample=guard

                def move(item,name,speed):
                    actual=guard(robot,Mode.IDLE)['tcp_pose_m_wxyz']
                    q=np.array(robot.states().q)
                    end=np.array(item['goal'])
                    review,reason=checked(actual,end,q,departing=(name in ('shift_from_narrow_rear','retreat_open_from_pregrasp')))
                    if not review:
                        raise RuntimeError(f'Actual route for {name} failed: {reason}')
                    log('rechecked_leg',segment=name,minimum_margins=review['minimum_margins'],
                        minimum_sigma=review['minimum_scaled_sigma'],maximum_condition=review['maximum_condition'])
                    open_status(port,startup=True)
                    with motion_mode(robot,Mode,True,controls,log) as mode:
                        guard(robot,mode)
                        robot.SetNullSpacePosture(q.tolist())
                        robot.SetNullSpaceObjectives(0.,0.,1.)
                        runner.LINEAR_SPEED=speed
                        runner.execute(robot,actual,end,name,base,controls,port,log)

                selection=plan['selected']
                if plan.get('return_only'):
                    folder=Path(plan['right_capture'])
                else:
                    if selection.get('retreat'):
                        move(selection['retreat'],'retreat_open_from_pregrasp',.004)
                    if selection.get('shift'):
                        move(selection['shift'],'shift_from_narrow_rear',.004)
                    move(selection['lift'],'raise_behind_battery',.013)
                    move(selection['entry'],'turn_at_known_right_view',.012)
                    move(selection['move'],'translate_with_wrist_fixed',.007)
                    wait_id(robot)
                    with closing(Orbbec(HD[2],exact_rgb=HD,exact_depth=HD)) as camera:
                        if camera.metadata['serial']!=SERIAL:
                            raise RuntimeError('Unexpected wrist camera')
                        folder=out/'right'
                        folder.mkdir()
                        save_snapshot(camera,folder,robot=arm,timeout_s=12)
                if plan.get('return_only'):
                    for leg in plan['return_steps']:
                        move(leg,leg['label'],.012)
                    with closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                        if camera.metadata['serial']!=SERIAL:
                            raise RuntimeError('Unexpected wrist camera')
                        rear_after=out/'rear_return'
                        rear_after.mkdir()
                        save_snapshot(camera,rear_after,robot=arm,timeout_s=12)
                else:
                    move(selection['reverse'],'return_to_known_right_view',.007)
                    move(selection['back'],'return_above_rear',.012)
                    move(selection['lower'],'return_to_rear_observation',.013)
                wait_id(robot)
                stats=np.asarray(measured)
                result=dict(tcp=list(robot.states().tcp_pose),q=list(robot.states().q),stopped=robot.stopped(),
                            mode=robot.mode().name,wrench=list(robot.states().ext_wrench_in_world),
                            exact_rear_pose=plan.get('exact_rear_pose',True),
                            jaw=open_status(port,startup=True),view=selection['view'],right_capture=str(folder),
                            live_minimum_scaled_sigma=float(stats[:,0].min()),
                            live_maximum_condition=float(stats[:,1].max()),
                            live_peak_wrench_magnitudes=stats[:,2:].max(axis=0).tolist(),
                            right_depth_review=estimate_patch(folder))
                (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                log('finished',**result)
        except BaseException as e:
            log('aborted',detail=str(e))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--reuse-plan',type=Path)
    mode.add_argument('--resume-return',type=Path)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    report,verify,geometry=make_plan(arm,read(args.reuse_plan) if args.reuse_plan else None,args.resume_return)
    work=new_directory(OUT)
    print('OUTPUT',work.resolve(),flush=True)
    (work/'plan.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['selected']:
        raise RuntimeError(f'No right-view route passed: {report["projected_pose_candidates"]} candidates, {report["rejected"]}')
    print('RIGHT_OBLIQUE',json.dumps(report['selected']['view']),flush=True)
    if report.get('return_only'):
        print('RECHECKED_RETURN',report['exact_rear_pose'],[leg['label'] for leg in report['return_steps']],flush=True)
    if args.execute:
        execute(arm,report,verify,geometry,work)
