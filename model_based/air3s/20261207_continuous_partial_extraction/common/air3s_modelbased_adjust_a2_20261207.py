import argparse
from contextlib import closing
import json
from pathlib import Path
import signal
import time

import cv2
from flexivrdk import Mode
import numpy as np
from scipy.spatial.transform import Rotation

from air3s_opposite_latch_clearance import forward, load_geometry
from policy.deployment.hand_eye import from_wxyz
from policy.deployment.live_approach import robot_sample
from policy.deployment.pick_place import differences, within
from teaching.camera_snapshot import PROFILE, check_camera, save_snapshot
from teaching.devices import Flexiv
from teaching.devices import Orbbec
from teaching.probe_robotiq_2f_status import read_status_registers, serial_port
from teaching.record import new_directory


def read(path):
    return json.loads(path.read_bytes())


def open_status(port, *, startup=False):
    count = 0
    until = time.monotonic() + 1.2
    while time.monotonic() < until:
        jaw = read_status_registers(port,9)
        if not (jaw['activation_bit'] and jaw['gSTA']==3 and jaw['gOBJ']==3
                and jaw['requested_position_raw']==0 and jaw['position_raw']<=4):
            raise RuntimeError('Gripper did not remain open')
        if jaw['gFLT']=='0x00':
            count += 1
            if count >= (3 if startup else 1):
                return jaw
        elif not startup or jaw['gFLT']!='0x09':
            raise RuntimeError(f'Gripper fault {jaw["gFLT"]}')
        else:
            count = 0
        time.sleep(.035)
    raise RuntimeError('Unable to confirm healthy open gripper')


def same_scene(camera, reference):
    window = np.s_[312:435,245:354]
    expected = cv2.imread(str(reference), cv2.IMREAD_GRAYSCALE)[window]
    start = time.monotonic()
    scores = []
    while time.monotonic()-start < 7.:
        frame = camera.read()
        if frame is None or time.monotonic()-start < 1.4:
            continue
        actual = cv2.cvtColor(frame['rgb_image'],cv2.COLOR_BGR2GRAY)[window]
        score = float(cv2.matchTemplate(actual,expected,cv2.TM_CCOEFF_NORMED)[0,0])
        scores = [*scores,score] if score >= .94 else []
        if len(scores)>=3:
            return scores
    raise RuntimeError('Drone fixture or camera view changed')


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('preflight',type=Path)
    cli.add_argument('limits',type=Path)
    cli.add_argument('--move',action='store_true')
    args=cli.parse_args()
    plan = read(args.preflight)
    limits = read(args.limits)
    capture = args.preflight.parent
    manifest = read(capture/'manifest.json')
    candidate = plan['chosen_candidate']
    goal = np.deg2rad(candidate['target_joints_deg'])
    q_ref = np.deg2rad(plan['snapshot_q_deg'])
    ref_tcp = np.asarray(plan['snapshot_tcp_m_wxyz'])
    arm = Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    r = arm.robot
    if not (r.stopped() and not r.busy() and not r.recovery() and r.operational()):
        raise RuntimeError('Robot is not ready and stopped')
    anchor = robot_sample(r,Mode.IDLE)['tcp_pose_m_wxyz']
    q0 = np.asarray(r.states().q)
    lo, hi = np.asarray(r.info().q_min), np.asarray(r.info().q_max)
    start_margin = float(np.rad2deg(hi[1]-q0[1]))
    if (not within(anchor,ref_tcp,.0006,.007) or np.max(abs(q0-q_ref))>np.deg2rad(.15)
            or manifest['devices']['robot']['tool_readback']!=arm.metadata['tool_readback']):
        raise RuntimeError('Actual hardware or posture differs from the checked start')
    delta = goal-q0
    if (not 0 < np.rad2deg(-delta[1]) < 3. or np.max(abs(delta))>=np.deg2rad(3.5)
            or np.min(np.minimum(goal-lo,hi-goal)) < np.deg2rad(5.)):
        raise RuntimeError('Posture target is outside the bounded adjustment')
    resources = Path('../drone-battery-placement/git_flexiv_control/third_party/flexiv_rdk/resources')
    geometry,_ = load_geometry(resources)
    offset = from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    reference = forward(q0,geometry)[-1] @ offset
    xyz_error, angle_error = [], []
    for fraction in np.linspace(0.,1.,31):
        actual = forward(q0+fraction*delta,geometry)[-1] @ offset
        xyz_error.append(float(np.linalg.norm(actual[:3,3]-reference[:3,3])))
        angle_error.append(float(Rotation.from_matrix(reference[:3,:3].T@actual[:3,:3]).magnitude()))
    if max(xyz_error)>.0006 or max(angle_error)>np.deg2rad(.20):
        raise RuntimeError('Model TCP path is outside the small-motion envelope')

    check_camera()
    output = new_directory(Path('/tmp/air3s-modelbased-a2-adjust-20261207'))
    print('OUTPUT',output,flush=True)
    (output/'limits.json').write_bytes(args.limits.read_bytes())
    with (output/'motion.jsonl').open('x',buffering=1) as stream:
        def log(event, **fields):
            stream.write(json.dumps({'event':event,'t_ns':time.monotonic_ns(),**fields},allow_nan=False)+'\n')
            if event not in ('feedback','baseline_sample'):
                print(event,fields.get('detail',''),flush=True)

        def interrupt(signum, _):
            raise InterruptedError(f'Stop signal {signum}')
        signal.signal(signal.SIGTERM,interrupt)
        signal.signal(signal.SIGHUP,interrupt)
        try:
            with closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                if camera.metadata['serial'] != manifest['devices']['camera']['serial']:
                    raise RuntimeError('Unexpected camera')
                scores = same_scene(camera,capture/'rgb/002.png')
                with serial_port('/dev/ttyUSB0') as port:
                    jaw = open_status(port,startup=True)
                    samples = []
                    for i in range(28):
                        sample=robot_sample(r,Mode.IDLE)
                        if not within(sample['tcp_pose_m_wxyz'],anchor,.0006,.007):
                            raise RuntimeError('TCP changed while measuring the wrench baseline')
                        if i%3==0:
                            open_status(port)
                        samples.append(sample['wrench'])
                        log('baseline_sample',wrench=sample['wrench'].tolist())
                        time.sleep(.033)
                    base = np.median(samples,axis=0)
                    current_peak = np.max(np.abs(samples),axis=0)
                    if (np.max(current_peak[:3]) >= limits['absolute_axis_force_stop_n']
                            or np.max(current_peak[3:]) >= limits['absolute_axis_torque_stop_nm']):
                        raise RuntimeError('Static absolute force or torque reached its corresponding limit')
                    log('preflight',jaw=jaw['position_raw'],a2_margin_deg=start_margin,base=base.tolist(),
                        forecasts_tcp_mm=max(xyz_error)*1000.,scene_match=scores,operator_confirmed_clear=True)
                    if not args.move:
                        return
                    try:
                        r.SwitchMode(Mode.NRT_JOINT_POSITION)
                        sample = robot_sample(r,Mode.NRT_JOINT_POSITION)
                        if (not within(sample['tcp_pose_m_wxyz'],anchor,.00065,.007)
                                or np.max(abs(sample['wrench'][:3]))>=limits['absolute_axis_force_stop_n']
                                or np.max(abs(sample['wrench'][3:]))>=limits['absolute_axis_torque_stop_nm']):
                            raise RuntimeError('Motion-mode preflight is outside approved conditions')
                        speed=np.maximum(abs(delta)/6.,.0014)
                        r.SendJointPosition(goal.tolist(),[0.]*7,[0.]*7,speed.tolist(),[.019]*7)
                        log('joint_target',q_deg=np.rad2deg(goal).tolist())
                        deadline=time.monotonic()+13.
                        jaw_next=0.
                        settled=0
                        while time.monotonic()<deadline:
                            entry=robot_sample(r,Mode.NRT_JOINT_POSITION)
                            state=r.states()
                            q=np.asarray(state.q)
                            fraction=np.clip(float((q-q0)@delta/(delta@delta)),0.,1.)
                            path_dev=float(np.rad2deg(np.max(abs(q-q0-fraction*delta))))
                            w=entry['wrench']
                            max_force=float(np.max(abs(w[:3])))
                            max_torque=float(np.max(abs(w[3:])))
                            fchange=float(np.linalg.norm(w[:3]-base[:3]))
                            tchange=float(np.linalg.norm(w[3:]-base[3:]))
                            a2=float(np.rad2deg(q[1]))
                            a2_margin=float(np.rad2deg(hi[1]-q[1]))
                            log('feedback',a2_deg=a2,a2_margin_deg=a2_margin,max_axis_force_n=max_force,
                                force_change_n=fchange,max_axis_torque_nm=max_torque,torque_change_nm=tchange,
                                q_line_error_deg=path_dev,tcp=entry['tcp_pose_m_wxyz'].tolist())
                            if (max_force>=limits['absolute_axis_force_stop_n'] or fchange>=limits['force_change_stop_n']
                                    or max_torque>=limits['absolute_axis_torque_stop_nm'] or tchange>=limits['torque_change_stop_nm']
                                    or path_dev>.30 or a2_margin<start_margin-.08
                                    or not within(entry['tcp_pose_m_wxyz'],anchor,.00125,.010)):
                                raise RuntimeError(f'Guard stop: axis force {max_force:.2f} N, force change {fchange:.2f} N, '
                                                   f'axis torque {max_torque:.2f} N·m, torque change {tchange:.2f} N·m, '
                                                   f'A2 margin {a2_margin:.2f}°, joint line deviation {path_dev:.2f}°')
                            now=time.monotonic()
                            if now>=jaw_next:
                                open_status(port)
                                jaw_next=now+.14
                            close=np.max(abs(goal-q))<np.deg2rad(.19)
                            calm=np.max(abs(np.asarray(state.dq)))<np.deg2rad(.30)
                            settled=settled+1 if close and calm else 0
                            if settled>=5:
                                break
                            time.sleep(.025)
                        else:
                            raise TimeoutError('The posture adjustment did not settle')
                    finally:
                        r.Stop()
                        until=time.monotonic()+2.
                        while r.connected() and (not r.stopped() or r.mode()!=Mode.IDLE) and time.monotonic()<until:
                            time.sleep(.025)
                        if not (r.connected() and r.stopped() and r.mode()==Mode.IDLE):
                            raise RuntimeError('Robot did not confirm stationary IDLE')
                        st=r.states()
                        log('stop_confirmed',a2_deg=float(np.rad2deg(st.q[1])),
                            a2_margin_deg=float(np.rad2deg(hi[1]-st.q[1])),tcp=list(st.tcp_pose))
                    final=robot_sample(r,Mode.IDLE)
                    distance, angle=differences(anchor,final['tcp_pose_m_wxyz'])
                    jaw=open_status(port,startup=True)
                    log('completed',a2_deg=float(np.rad2deg(r.states().q[1])),
                        a2_margin_deg=float(np.rad2deg(hi[1]-r.states().q[1])),
                        tcp_translation_mm=1000.*distance,tcp_rotation_deg=float(np.rad2deg(angle)),
                        jaw=jaw['position_raw'])
                save_snapshot(camera,output,robot=arm)
        except BaseException as error:
            log('aborted',detail=str(error))
            raise


if __name__=='__main__':
    main()
