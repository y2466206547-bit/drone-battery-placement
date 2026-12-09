"""Make one measured, low-force broad-pad contact while the Air 3S stays supported."""
import argparse
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec,spec_from_file_location
from itertools import product
import json
from pathlib import Path
import signal
import time
from types import SimpleNamespace

import cv2
from flexivrdk import Mode,Model
import numpy as np
from scipy.spatial import cKDTree

from air3s_bilateral_latch_photo_20261208 import pose
from air3s_exposed_battery_side_photo_20261208 import margins_at,scene
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import ARCHIVE,LIMITS,read,records
from air3s_opposite_latch_clearance import point_distance
from air3s_regrasp_closed_pad_screen_20261208 import OPEN,CLOSED
from air3s_regrasp_observation_20261208 import GUIDE,HAND,SUPPORT
from air3s_regrasp_right_oblique_20261208 import HD,SERIAL,sample_path
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from air3s_regrasp_space_20261208 import pose as tool_transform
from air3s_regrasp_threeview_geometry_20261208 import OUT as GEOMETRY,report_targets
from policy.deployment.hand_eye import from_wxyz
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import check_camera,save_snapshot
from teaching.check_table_depth import NativeDepthRegion,camera_model
from teaching.devices import Flexiv,Orbbec,Robotiq,ready_gripper
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

LAST=Path('/tmp/air3s-regrasp-threeview-approach-20261208/20261208T062042.632011Z')
OUT=Path('/tmp/air3s-regrasp-threeview-hold-20261208')
TARGET_RAW=124
CLOSE_FORCE_RAW=0


def screen(arm,lower_from=None,forward_from=None):
    robot=arm.robot
    previous=lower_from or forward_from
    ref=read((LAST if previous is None else previous)/'result.json')
    setup=read(SUPPORT/'device_readback.json')['robot_after']
    start=robot_sample(robot,Mode.IDLE)['tcp_pose_m_wxyz']
    q0=np.asarray(robot.states().q)
    if (not robot.stopped() or robot.busy() or robot.recovery()
            or arm.metadata['tool_readback']!=setup['tool']
            or not within(start,np.array(ref['tcp']),.00065,.007)
            or max(abs(q0-ref['q']))>np.deg2rad(.24)):
        raise RuntimeError('Current arm or tool differs from the open observation run')
    R=read(GEOMETRY/'geometry.json')
    C=np.load(GEOMETRY/'scene.npy')
    _,_,_,_,_,g,bounds,offset,bias,old_boxes=scene(
        arm,np.array(setup['tcp_pose_m_wxyz']),np.array(setup['q_rad']))
    local=(C-bias[:3,3])@bias[:3,:3]
    pedestal=(np.linalg.norm(local[:,:2],axis=1)<=.080)&(local[:,2]>=-.003)&(local[:,2]<=.150)
    C=C[~pedestal]
    tree=cKDTree(C)
    # The exposed shell ends at the groove into the aircraft. Use all three
    # original views to separate the shell from underlying rails and fasteners.
    shell=np.all((C>=[.140,-.674,.034])&(C<=[.225,-.611,.092]),axis=1)
    fixed=cKDTree(C[~shell])
    qlim=np.array(robot.info().q_min),np.array(robot.info().q_max)
    model=Model(robot)

    def open_margins(tcp):
        T=from_wxyz(tcp)
        c=np.array([point_distance(tree,T,*pair,ceiling=.032)*1000. for pair in OPEN])
        return float(min(c[:3])),float(min(c[3:]))

    def closed_margin(tcp):
        T=from_wxyz(tcp)
        smallest=np.inf
        for u in np.linspace(0.,1.,7):
            bounds=(1-u)*OPEN[3:]+u*CLOSED
            smallest=min(smallest,*(point_distance(fixed,T,*box,ceiling=.032)*1000. for box in bounds))
        return float(smallest)

    def check(a,b,q):
        mins=np.full(3,np.inf)
        max_cond=0.
        for i,p in enumerate(sample_path(a,b)):
            if i:
                ok,qn=model.reachable(p.tolist(),q.tolist(),False)
                if not ok or max(abs(np.asarray(qn)-q))>np.deg2rad(4.):
                    return None,('ik',i)
                q=np.asarray(qn)
            sigma,cond=jacobian_metrics(q,g)
            e=margins_at(q,g,bounds,offset,bias,old_boxes,tree,qlim)
            gap=np.array([*open_margins(p),e[1]])
            if min(gap-[5.5,3.2,24.])<0. or e[2]<5.2 or sigma<.079 or cond>14.:
                return None,('margin',i,gap.tolist(),float(e[2]),cond)
            mins=np.minimum(mins,gap)
            max_cond=max(max_cond,cond)
        return dict(goal=b.tolist(),q_rad=q.tolist(),min_clearance_mm=mins.tolist(),max_condition=max_cond),None

    options=[
        [(.123,-.64390,.071,1.4),(.140,-.64390,.079,1.6),(.149,-.64305,.080,2.1),
         (.161,-.64225,.080,1.8),(.171,-.64220,.061,1.6)],
        [(.123,-.64365,.090,1.0),(.140,-.64365,.090,2.),(.148,-.64315,.085,2.),
         (.158,-.64245,.079,1.9),(.172,-.64215,.077,1.6),(.172,-.64215,.061,1.6)],
        [(.123,-.64390,.089,-.3),(.133,-.64280,.089,-1.),(.142,-.64390,.086,1.0),
         (.148,-.64320,.083,2.1),(.160,-.64225,.081,1.8),(.172,-.64215,.080,1.6),
         (.172,-.64215,.061,1.6)],
    ]
    if previous is None:
        checked_options=[[pose(tool_transform(x,y,z,yaw,3.5)) for x,y,z,yaw in points] for points in options]
    elif lower_from is not None:
        checked_options=[]
        for dz in (.0045,.0038,.0032):
            target=start.copy()
            target[2]-=dz
            checked_options.append([target])
    else:
        target=start.copy()
        target[:3]+=.001*GUIDE
        checked_options=[[target]]
    rejected=[]
    picked=None
    for waypoints in checked_options:
        target=waypoints[-1]
        clear=closed_margin(target)
        if clear<6.:
            rejected.append(('closure_fixture',clear))
            continue
        seq=[]
        a=start
        q=q0
        for end in waypoints:
            ok,error=check(a,end,q)
            if not ok:
                rejected.append(error)
                break
            seq.append(ok)
            a,q=end,np.asarray(ok['q_rad'])
        else:
            picked=dict(goal=target.tolist(),sequence=seq,closure_fixture_mm=clear)
            break
    report=dict(start=start.tolist(),start_q=q0.tolist(),selected=picked,candidates=len(checked_options),rejected=rejected,
                lower_from=str(lower_from) if lower_from is not None else None,
                forward_from=str(forward_from) if forward_from is not None else None,
                previous_contact=str(previous) if previous is not None else None,
                reference_rgb=str(LAST/'rgb/002.png' if previous is None else previous/'after_close/rgb/002.png'),
                geometry=R,settings=read(LIMITS),requested_close_raw=TARGET_RAW,requested_force_raw=CLOSE_FORCE_RAW)
    return report,check,open_margins,closed_margin,g,qlim


def preflight_image(reference,camera):
    im=cv2.imread(str(reference),0)
    roi=np.s_[552:784,543:803]
    expected=im[roi]
    until=time.monotonic()+8.
    warm=time.monotonic()+1.15
    matches=[]
    while time.monotonic()<until:
        r=camera.read()
        if r is None or time.monotonic()<warm:
            continue
        current=cv2.cvtColor(r['rgb_image'],cv2.COLOR_BGR2GRAY)
        value=float(cv2.matchTemplate(current[roi],expected,cv2.TM_CCOEFF_NORMED)[0,0])
        matches.append(value)
        if len(matches)>=3 and min(matches[-3:])>.925:
            return matches[-3:]
    raise RuntimeError(f'The current battery and airframe image were not confirmed: {matches[-3:]}')


def verify_shell(folder,report):
    data=read(folder/'manifest.json')['devices']['camera']
    k=camera_model(data['rgb'])
    res=[]
    tail=np.asarray(report['geometry']['tail'])
    check_area=np.array([tail+v for v in ([.00,-.026,.009],[.047,.026,.025],[.0,.026,.022],[.047,-.026,.018])])
    for row in records(folder):
        W=from_wxyz(row['tcp_pose_m_wxyz'])@HAND
        cp=(check_area-W[:3,3])@W[:3,:3]
        uv=cv2.projectPoints(cp,np.zeros(3),np.zeros(3),*k)[0].reshape(-1,2)
        bb=np.r_[np.floor(uv.min(axis=0)-18),np.ceil(uv.max(axis=0)+18)].astype(int)
        x0,y0,x1,y1=bb.tolist()
        x0,y0=max(0,x0),max(0,y0)
        x1,y1=min(HD[0],x1),min(HD[1],y1)
        if x1<=x0 or y1<=y0:
            res.append(0)
            continue
        reg=NativeDepthRegion(data,k,(x0,y0,x1-x0,y1-y0))
        img=cv2.imread(str(folder/row['depth_file']),-1)*row['depth_mm_per_unit']
        xyz=reg.points(img)[0]*.001@W[:3,:3].T+W[:3,3]
        verified=np.all((xyz>=[tail[0]-.004,tail[1]-.022,.068])&
                        (xyz<=[tail[0]+.055,tail[1]+.022,.093]),axis=1)
        res.append(int(verified.sum()))
    return res


def execute(arm,plan,check,open_margins,closed_margin,geometry,qlim,out):
    robot=arm.robot
    selected=plan['selected']
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.guard_jaws=lambda port,reconnect_idle=False:open_status(port,startup=reconnect_idle)
    forward_only=plan['forward_from'] is not None
    runner.GATE_POSITION=.00018 if forward_only else .00055
    runner.GATE_ANGLE=.007 if forward_only else .009
    runner.LINEAR_SPEED=.0014 if forward_only else .0035
    h=plan['settings']
    controls=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.048,max_linear_m_s2=.020,
                     max_force_change_n=h['force_change_stop_n'],
                     contact_wrench_limit_n_nm=[h['absolute_axis_force_stop_n']]*3+[h['absolute_axis_torque_stop_nm']]*3)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)
    check_camera()
    with (out/'motion_events.jsonl').open('x',buffering=1) as f:
        def log(event,**fields):
            f.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**fields),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,fields,flush=True)
        try:
            with serial_port('/dev/ttyUSB0') as port,closing(Orbbec(HD[2],exact_rgb=HD,exact_depth=HD)) as camera:
                if camera.metadata['serial']!=SERIAL:
                    raise RuntimeError('Wrong wrist camera')
                match=preflight_image(Path(plan['reference_rgb']),camera)
                if plan['previous_contact'] is not None:
                    before=robot_sample(robot,Mode.IDLE)['tcp_pose_m_wxyz']
                    if not robot.stopped() or not within(before,np.array(plan['start']),.00055,.007):
                        raise RuntimeError('Arm moved before releasing the early contact')
                    jaw=Robotiq(port,SimpleNamespace(gripper_slave=9,gripper_port='/dev/ttyUSB0',gripper_speed=0,
                                gripper_force=CLOSE_FORCE_RAW,open_position=0,close_position=TARGET_RAW))
                    previous=read(Path(plan['previous_contact'])/'result.json')['gripper']
                    deadline=time.monotonic()+1.5
                    while time.monotonic()<deadline:
                        curr=jaw.read()
                        if ready_gripper(curr):
                            break
                        if curr['gFLT']!='0x09':
                            raise RuntimeError(f'Unexpected jaw fault before release: {curr}')
                        time.sleep(.04)
                    else:
                        raise RuntimeError('Could not confirm a healthy jaw before release')
                    if curr['gOBJ']!=2 or abs(curr['position_raw']-previous['position_raw'])>3:
                        raise RuntimeError('Early-contact jaw condition changed before release')
                    jaw.command('open',0,deadline_ns=time.monotonic_ns()+500_000_000)
                    log('support_release_sent',previous_opening=curr['position_raw'])
                    end=time.monotonic()+4.
                    while time.monotonic()<end:
                        ss=robot_sample(robot,Mode.IDLE)
                        if not within(ss['tcp_pose_m_wxyz'],before,.00045,.007):
                            raise RuntimeError('Arm moved during the supported release')
                        curr=jaw.read()
                        if not ready_gripper(curr):
                            raise RuntimeError(f'Jaw reported a fault during release: {curr}')
                        if curr['gOBJ']==3 and curr['requested_position_raw']==0 and curr['position_raw']<=4:
                            break
                        time.sleep(.027)
                    else:
                        raise TimeoutError('The jaws did not return to the open limit')
                    log('support_release_confirmed',gripper=curr)
                baseline=runner.baseline(robot,Mode.IDLE,np.array(plan['start']),port)
                log('preflight',scene_match=match,wrench_world=baseline.tolist(),open_jaw=open_status(port))
                peak=np.zeros(4)
                def read_robot(device,mode):
                    s=robot_sample(device,mode)
                    w=s['wrench']
                    d=w-baseline
                    n=[np.max(abs(w[:3])),np.linalg.norm(d[:3]),np.max(abs(w[3:])),np.linalg.norm(d[3:])]
                    np.maximum(peak,n,out=peak)
                    thresholds=[h[k] for k in ('absolute_axis_force_stop_n','force_change_stop_n',
                                                'absolute_axis_torque_stop_nm','torque_change_stop_nm')]
                    q=np.array(device.states().q)
                    sigma,cond=jacobian_metrics(q,geometry)
                    if any(a>=b for a,b in zip(n,thresholds)):
                        raise RuntimeError('Configured force or torque guard reached')
                    if sigma<.079 or cond>14. or min(np.minimum(q-qlim[0],qlim[1]-q))<np.deg2rad(4.8):
                        raise RuntimeError('Joint configuration left the checked range')
                    return s
                def open_guard(device,mode):
                    s=read_robot(device,mode)
                    if forward_only:
                        move=s['tcp_pose_m_wxyz'][:3]-np.array(plan['start'][:3])
                        axial=float(move@GUIDE)
                        transverse=np.linalg.norm(move-axial*GUIDE)
                        if not -.0003<=axial<=.00125 or transverse>.00038:
                            raise RuntimeError(f'Precise advance left its verified corridor: {axial}, {transverse}')
                    p,gap=open_margins(s['tcp_pose_m_wxyz'])
                    if p<5.2 or gap<2.8:
                        raise RuntimeError(f'Open-jaw minimum clearance reduced to {p:.2f}, {gap:.2f} mm')
                    return s
                runner.robot_sample=open_guard
                for i,item in enumerate(selected['sequence'],1):
                    curr=open_guard(robot,Mode.IDLE)['tcp_pose_m_wxyz']
                    q=np.asarray(robot.states().q)
                    target=np.asarray(item['goal'])
                    ok,error=check(curr,target,q)
                    if not ok:
                        raise RuntimeError(f'Live route differs from the fitted contact approach: {error}')
                    open_status(port,startup=True)
                    with motion_mode(robot,Mode,True,controls,log) as mode:
                        open_guard(robot,mode)
                        robot.SetNullSpacePosture(q.tolist())
                        robot.SetNullSpaceObjectives(0.,0.,1.)
                        runner.execute(robot,curr,target,f'open_pad_alignment_{i}',baseline,controls,port,log)
                end=open_guard(robot,Mode.IDLE)['tcp_pose_m_wxyz']
                assert robot.stopped()
                before=out/'before_close'
                before.mkdir()
                save_snapshot(camera,before,robot=arm,timeout_s=12)
                visible=verify_shell(before,plan)
                fixture_gap=closed_margin(end)
                (out/'open_alignment.json').write_text(json.dumps(dict(tcp=end.tolist(),visible_shell_depth_samples=visible,
                    close_fixture_gap_mm=fixture_gap,jaw=open_status(port,startup=True)),indent=2)+'\n')
                log('open_alignment',tcp=end.tolist(),visible_shell_depth_samples=visible,
                    close_fixture_gap_mm=fixture_gap)
                if sum(n>=25 for n in visible)<2 or fixture_gap<6.:
                    raise RuntimeError('Current close-up could not independently confirm shell depth or closure fixture clearance')
                actual=read_robot(robot,Mode.IDLE)['tcp_pose_m_wxyz']
                if not within(actual,end,.00045,.0065) or not robot.stopped():
                    raise RuntimeError('Arm moved before jaw closure')
                open_status(port,startup=True)
                jaw=Robotiq(port,SimpleNamespace(gripper_slave=9,gripper_port='/dev/ttyUSB0',gripper_speed=0,
                            gripper_force=CLOSE_FORCE_RAW,open_position=0,close_position=TARGET_RAW))
                jaw.command('close',TARGET_RAW,deadline_ns=time.monotonic_ns()+500_000_000)
                log('close_sent',target_raw=TARGET_RAW,force_raw=CLOSE_FORCE_RAW)
                deadline=time.monotonic()+5.
                try:
                    while time.monotonic()<deadline:
                        s=read_robot(robot,Mode.IDLE)
                        if not robot.stopped() or not within(s['tcp_pose_m_wxyz'],end,.00045,.0065):
                            raise RuntimeError('Stationary grasp pose changed while closing')
                        status=jaw.read()
                        if not ready_gripper(status):
                            raise RuntimeError(f'Jaw reported fault during closure: {status}')
                        if status['requested_position_raw']==TARGET_RAW and status['gOBJ'] in (2,3):
                            break
                        time.sleep(.027)
                    else:
                        raise TimeoutError('The closure did not settle')
                except BaseException:
                    state=jaw.read()
                    if ready_gripper(state) and state['gOBJ']==0:
                        jaw.command('close',state['position_raw'],deadline_ns=time.monotonic_ns()+500_000_000)
                    raise
                state=dict(tcp=end.tolist(),q=list(robot.states().q),mode=robot.mode().name,stopped=robot.stopped(),
                           gripper=status,close_fixture_gap_mm=fixture_gap,open_min_clearance_mm=open_margins(end),
                           contact_in_reference_position_range=status['gOBJ']==2 and 79<=status['position_raw']<=115,
                           peak_guard_values=peak.tolist(),robot_pull_commands=0,
                           actual_advance_mm=float((end[:3]-np.array(plan['start'][:3]))@GUIDE*1000.) if forward_only else None)
                (out/'result.json').write_text(json.dumps(state,indent=2)+'\n')
                log('jaw_settled',**state)
                after=out/'after_close'
                after.mkdir()
                save_snapshot(camera,after,robot=arm,timeout_s=12)
                log('finished',**state)
        except BaseException as exc:
            log('aborted',detail=str(exc))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    start_group=parser.add_mutually_exclusive_group()
    start_group.add_argument('--lower-from',type=Path)
    start_group.add_argument('--forward-from',type=Path)
    args=parser.parse_args()
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    plan,check,om,cm,g,qlim=screen(arm,args.lower_from,args.forward_from)
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    if plan['selected']:
        plan['pad_projection']=report_targets(out,plan['geometry'],plan['selected']['goal'])
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    if not plan['selected']:
        raise RuntimeError(f'No complete open-jaw path and closed fixture clearance passed: {plan["rejected"]}')
    print('REGRASP_PLAN',json.dumps(plan['selected']),flush=True)
    execute(arm,plan,check,om,cm,g,qlim,out)
