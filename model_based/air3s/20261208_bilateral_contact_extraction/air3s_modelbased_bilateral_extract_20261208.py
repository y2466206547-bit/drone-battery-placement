"""One surveyed Air 3S old-battery partial extraction and supported release."""
from collections import deque
from contextlib import closing
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import signal
from threading import Event, Thread
import time
from types import SimpleNamespace

import cv2
from flexivrdk import Mode
import numpy as np

from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_modelbased_bilateral_extract_plan_20261208 import capture, output, read, reserve, successful
from air3s_new_station_align_20261208 import ROOT as root
from policy.deployment.live_approach import motion_mode, robot_sample
from policy.deployment.pick_place import TaskConfig, within
from teaching.camera_snapshot import PROFILE, check_camera
from teaching.check_table_depth import camera_model, rays_for_pixels
from teaching.devices import Flexiv, Orbbec, Robotiq, ready_gripper
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

PREVIOUS_RELEASE = root/'real_robot_data/commissioning/20261207T141125.405810Z'
OUT = Path('/tmp/air3s-modelbased-bilateral-extract-20261208')
CLOSE = 154


def grayscale(frame):
    return cv2.cvtColor(frame['rgb_image'], cv2.COLOR_BGR2GRAY)


def track_points(before, after, tracked):
    options = dict(winSize=(25,25), maxLevel=2)
    points, mask, _ = cv2.calcOpticalFlowPyrLK(before, after, tracked, None, **options)
    back, back_mask, _ = cv2.calcOpticalFlowPyrLK(after, before, points, None, **options)
    if not (np.all(mask) and np.all(back_mask)) or np.max(np.linalg.norm(back[:,0]-tracked[:,0],axis=1))>1.6:
        return None
    if np.max(np.linalg.norm(points[:,0]-tracked[:,0],axis=1))>19.:
        return None
    return points


def image_agreement(image, reference, patch, border=0):
    x1,y1,x2,y2 = patch
    return float(cv2.matchTemplate(image[y1-border:y2+border,x1-border:x2+border],
                                  reference[y1:y2,x1:x2],cv2.TM_CCOEFF_NORMED).max())


class ExtractionVision:
    """Track distance changes to the held battery and two independent airframe features."""

    def __init__(self, metadata):
        self.color_model = camera_model(metadata['rgb'])
        y,x = np.mgrid[237:479:2,173:492:2]
        self.index = y.ravel(),x.ravel()
        extrinsics = metadata['depth_to_color']
        self.rays = rays_for_pixels(np.column_stack((x.ravel(),y.ravel())),
                                   camera_model(metadata['depth']))@np.asarray(extrinsics['rotation']).T
        self.translation = np.asarray(extrinsics['translation_mm'])
        self.gray = cv2.imread(str(successful/'rgb/002.png'),cv2.IMREAD_GRAYSCALE)
        self.targets = np.array([(277.,356.),(398.,358.),(347.,430.)],np.float32).reshape(-1,1,2)
        self.history = deque(maxlen=3)

    def depth(self, frame):
        gray = grayscale(frame)
        targets = track_points(self.gray,gray,self.targets)
        if targets is None:
            return None
        raw = frame['depth_image'][self.index].astype(float)*frame['depth_mm_per_unit']
        valid = (raw>100.) & (raw<380.)
        cloud = self.rays[valid]*raw[valid,None]+self.translation
        if not len(cloud):
            return None
        uv = cv2.projectPoints(cloud,np.zeros(3),np.zeros(3),*self.color_model)[0].reshape(-1,2)
        values = []
        for (x,y),radius in zip(targets[:,0],(9.,9.,11.)):
            pick = (abs(uv[:,0]-x)<=radius) & (abs(uv[:,1]-y)<=radius)
            if pick.sum()<10:
                return None
            values.append(float(np.median(cloud[pick,2])))
        self.gray, self.targets = gray, targets
        self.history.append(values)
        return np.median(np.asarray(self.history),axis=0)


class CameraStream:
    def __init__(self, camera, vision):
        self.camera, self.vision = camera, vision
        self.quit = Event()
        self.frame = None
        self.measure = None
        self.track = False
        self.failure = None
        self.thread = Thread(target=self.run,daemon=True)

    def run(self):
        try:
            while not self.quit.is_set():
                frame = self.camera.read()
                if frame is not None:
                    self.frame = frame
                    if self.track:
                        ml = self.vision.depth(frame)
                        if ml is not None:
                            self.measure = frame['received_ns'], ml, frame
        except Exception as error:
            self.failure = error

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.quit.set()
        self.thread.join(timeout=2.)

    def healthy(self):
        if self.failure:
            raise RuntimeError(f'Wrist camera stopped: {self.failure}')
        if self.frame is None or time.monotonic_ns()-self.frame['received_ns']>800_000_000:
            raise RuntimeError('Wrist camera feedback is stale')


def main():
    cv2.setNumThreads(1)
    plan = read(output)
    reference = read(capture/'device_readback.json')
    settings = read(root/'model_based/air3s/visual_pregrasp_limits.json')
    arm = Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    robot = arm.robot
    start = np.asarray(plan['start_tcp'])
    fit, end = (np.asarray(phase['goal']) for phase in plan['route'])
    front = np.asarray(plan['guide']['guide_forward_world'])
    joints = np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)

    def ready():
        actual = robot_sample(robot,Mode.IDLE)['tcp_pose_m_wxyz']
        if (not robot.stopped() or robot.busy() or robot.recovery()
                or arm.metadata['tool_readback'] != reference['robot_after']['tool']
                or not within(actual,start,.0006,.007)
                or np.max(abs(np.asarray(robot.states().q)-plan['start_q']))>np.deg2rad(.22)):
            raise RuntimeError('Current pose or tool differs from checked start')

    ready()
    source = root/'real_robot_data/commissioning/20261203T105700.291854Z/take_side_photo.py'
    spec = importlib.util.spec_from_file_location('motion_runner',source)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.GATE_POSITION = .00075
    runner.GATE_ANGLE = .008
    config = replace(TaskConfig(**read(runner.CONFIG)).motion,
                     max_force_change_n=settings['force_change_stop_n'],max_angular_rad_s=.08,
                     contact_wrench_limit_n_nm=[settings['absolute_axis_force_stop_n']]*3+[settings['absolute_axis_torque_stop_nm']]*3)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)

    check_camera()
    folder = new_directory(OUT)
    print('OUTPUT',folder,flush=True)
    (folder/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    start_picture = cv2.imread(str(capture/'rgb/002.png'),cv2.IMREAD_GRAYSCALE)
    prior_release = cv2.imread(str(PREVIOUS_RELEASE/'before_release.png'),cv2.IMREAD_GRAYSCALE)
    with (folder/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**fields):
            stream.write(json.dumps({'event':event,'t_ns':time.monotonic_ns(),**fields},allow_nan=False)+'\n')
            if event not in ('feedback','vision_tracking'):
                print(event, fields.get('detail',fields.get('segment','')),flush=True)

        try:
            with serial_port('/dev/ttyUSB0') as port, closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                if camera.metadata['serial']!=reference['camera_serial']:
                    raise RuntimeError('Unexpected wrist camera')
                jaw = Robotiq(port,SimpleNamespace(gripper_slave=9,gripper_port='/dev/ttyUSB0',
                            gripper_speed=0,gripper_force=0,open_position=0,close_position=CLOSE))
                vision = ExtractionVision(camera.metadata)
                with CameraStream(camera,vision) as images:
                    time.sleep(1.4)
                    images.healthy()
                    first = images.frame
                    scores = [image_agreement(grayscale(first),start_picture,r) for r in
                              ((250,307,411,391),(292,367,373,410),(442,303,496,344))]
                    if min(scores)<.91:
                        raise RuntimeError(f'Drone, battery or fixture moved since the checked scene: {scores}')
                    ready()
                    open_status(port,startup=True)
                    baseline = runner.baseline(robot,Mode.IDLE,start,port)
                    cv2.imwrite(str(folder/'before_approach.png'),first['rgb_image'])
                    log('preflight',scene_scores=scores,wrench_world=baseline.tolist(),limits=settings,
                        route=plan['route'],jaw=jaw.read())
                    stage = 'approach'
                    initial_depth = None
                    grip_pose = None
                    last_measure = None
                    end_pose = None
                    displacement = None
                    peak = np.zeros(4)
                    closing_started = False

                    def check_robot(device,mode):
                        sample = robot_sample(device,mode)
                        force,torque = sample['wrench'][:3],sample['wrench'][3:]
                        samples = (np.max(abs(force)),np.linalg.norm(force-baseline[:3]),
                                   np.max(abs(torque)),np.linalg.norm(torque-baseline[3:]))
                        np.maximum(peak,samples,out=peak)
                        if any(a>=b for a,b in zip(samples,
                               (settings['absolute_axis_force_stop_n'],settings['force_change_stop_n'],
                                settings['absolute_axis_torque_stop_nm'],settings['torque_change_stop_nm']))):
                            raise RuntimeError(f'Configured contact wrench limit reached: {np.round(samples,2)}')
                        if reserve(np.asarray(device.states().q),joints)<4.5:
                            raise RuntimeError('Joint margin fell below the planned guard')
                        images.healthy()
                        return sample

                    def held():
                        state = jaw.read()
                        if not (ready_gripper(state) and state['gOBJ']==2 and
                                state['requested_position_raw']==CLOSE and 149<=state['position_raw']<=153):
                            raise RuntimeError(f'Battery grip feedback changed: {state}')
                        return state

                    open_guard = runner.guard_jaws
                    def guard_jaws(fd,*,reconnect_idle=False):
                        if stage=='extract':
                            return held()
                        return open_guard(fd,reconnect_idle=reconnect_idle)

                    def guard(device,mode):
                        nonlocal last_measure,displacement
                        sample = check_robot(device,mode)
                        if stage!='extract':
                            return sample
                        moved = float((grip_pose[:3]-sample['tcp_pose_m_wxyz'][:3])@front)*1000.
                        measurement = images.measure
                        if measurement is None or time.monotonic_ns()-measurement[0]>800_000_000:
                            raise RuntimeError('Airframe and battery cannot be tracked during extraction')
                        stamp,depth,_ = measurement
                        if stamp!=last_measure:
                            change = depth-initial_depth
                            battery = float(change[2])
                            airframe = float(np.mean(change[:2]))
                            displacement = float(airframe-battery)
                            log('vision_tracking',travel_mm=moved,battery_camera_mm=battery,
                                airframe_camera_mm=airframe,battery_relative_mm=displacement,depth_mm=depth.tolist())
                            if moved>=12. and (abs(battery)>6. or displacement<moved-9.):
                                raise RuntimeError(f'Battery is not withdrawing independently: wrist {moved:.1f} mm, battery {displacement:.1f} mm')
                            last_measure=stamp
                        return sample

                    runner.robot_sample=guard
                    runner.guard_jaws=guard_jaws
                    try:
                        with motion_mode(robot,Mode,True,config,log) as mode:
                            robot.SetNullSpacePosture(np.asarray(robot.states().q).tolist())
                            robot.SetNullSpaceObjectives(0.,0.,1.)
                            check_robot(robot,mode)
                            runner.LINEAR_SPEED=.005
                            runner.execute(robot,start,fit,'approach',baseline,config,port,log)
                            check_robot(robot,mode)
                            jaw.command('close',CLOSE,deadline_ns=time.monotonic_ns()+500_000_000)
                            closing_started=True
                            log('close_sent',target_raw=CLOSE)
                            images.track=True
                            deadline = time.monotonic()+4.0
                            while time.monotonic()<deadline:
                                check_robot(robot,mode)
                                state=jaw.read()
                                if not ready_gripper(state):
                                    raise RuntimeError(f'Gripper fault during closure: {state}')
                                if state['gOBJ'] in (2,3) and state['requested_position_raw']==CLOSE:
                                    state=held()
                                    break
                                time.sleep(.025)
                            else:
                                raise RuntimeError('Closing did not confirm the recorded grasp')
                            grip_pose=check_robot(robot,mode)['tcp_pose_m_wxyz']
                            measurement=images.measure
                            if measurement is None:
                                raise RuntimeError('No visual pair for distinguishing battery and aircraft at the grasp')
                            initial_depth=measurement[1].copy()
                            stage='extract'
                            log('grip_confirmed',jaw=state,tcp=grip_pose.tolist(),initial_depth_mm=initial_depth.tolist())
                            cv2.imwrite(str(folder/'at_grip.png'),measurement[2]['rgb_image'])
                            runner.LINEAR_SPEED=.0025
                            runner.execute(robot,grip_pose,end,'extract',baseline,config,port,log)
                            end_pose=guard(robot,mode)['tcp_pose_m_wxyz']
                        measured_travel=float((grip_pose[:3]-end_pose[:3])@front)*1000.
                        state=held()
                        check_robot(robot,Mode.IDLE)
                        if not robot.stopped() or not 48.5<=measured_travel<=51.5 or displacement is None or not 40.<=displacement<=61.:
                            raise RuntimeError('Reached end but the guided, supported extraction cannot be confirmed')
                        before_release=images.frame
                        similarity=image_agreement(grayscale(before_release),prior_release,(295,354,389,447),7)
                        if similarity<.78:
                            raise RuntimeError(f'Battery support does not match the previously verified release geometry ({similarity:.3f})')
                        cv2.imwrite(str(folder/'before_release.png'),before_release['rgb_image'])
                        jaw.command('open',0,deadline_ns=time.monotonic_ns()+500_000_000)
                        log('open_sent',measured_travel_mm=measured_travel,battery_relative_mm=displacement,
                            previous_supported_release_match=similarity)
                        deadline = time.monotonic()+5.
                        while time.monotonic()<deadline:
                            check_robot(robot,Mode.IDLE)
                            opened=jaw.read()
                            if ready_gripper(opened) and opened['requested_position_raw']==0 and opened['position_raw']<=4 and opened['gOBJ']==3:
                                break
                            time.sleep(.025)
                        else:
                            raise RuntimeError('Opening did not finish with healthy feedback')
                        time.sleep(.12)
                        after=images.frame
                        cv2.imwrite(str(folder/'after_release.png'),after['rgb_image'])
                        release_similarity=image_agreement(grayscale(after),grayscale(before_release),(300,350,384,448),3)
                        report=dict(status='released',approach_mm=float((grip_pose[:3]-start[:3])@front)*1000.,
                                    travel_mm=measured_travel,estimated_battery_relative_mm=displacement,
                                    measured_grip_tcp_z_mm=float(grip_pose[2]*1000.),
                                    peak_axis_force_n=float(peak[0]),peak_force_change_n=float(peak[1]),
                                    peak_axis_torque_nm=float(peak[2]),peak_torque_change_nm=float(peak[3]),
                                    grip=state,open=opened,release_similarity=release_similarity,trajectory_commands=2)
                        (folder/'result.json').write_text(json.dumps(report,indent=2)+'\n')
                        log('finished',**report)
                    except BaseException:
                        if closing_started:
                            state=jaw.read()
                            if ready_gripper(state) and state['gOBJ']==0 and state['requested_position_raw']==CLOSE:
                                jaw.command('close',state['position_raw'],deadline_ns=time.monotonic_ns()+500_000_000)
                            log('gripper_at_stop',jaw=state)
                        if images.frame is not None:
                            cv2.imwrite(str(folder/'at_stop.png'),images.frame['rgb_image'])
                        raise
        except BaseException as error:
            log('aborted',detail=str(error))
            raise


if __name__=='__main__':
    main()
