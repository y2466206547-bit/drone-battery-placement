import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import signal
import time

import cv2
import flexivrdk as rdk
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from teaching.devices import Flexiv, Orbbec
from teaching.probe_robotiq_2f_status import serial_port, read_status_registers
from teaching.return_to_start import check_health

import control_robotiq_2f as fingers


def unit(vector):
    return vector / np.linalg.norm(vector)


def state_rotation(tcp):
    return Rotation.from_quat(np.asarray(tcp)[[4, 5, 6, 3]])


def packed(position, orientation):
    return np.r_[position, orientation.as_quat()[[3, 0, 1, 2]]].tolist()


def waypoints(scene, start):
    table_z = unit(np.array(scene["table_normal_world"]))
    old_x = state_rotation(start).as_matrix()[:,0]
    grasp_z = -table_z
    grasp_x = unit(old_x - old_x.dot(table_z)*table_z)
    grasp_y = np.cross(grasp_z,grasp_x)
    orientation = Rotation.from_matrix(np.column_stack((grasp_x,grasp_y,grasp_z)))
    top = np.asarray(scene["top_center_world_m"])
    support = np.asarray(scene["table_point_world_m"])
    floor = top - table_z * ((top-support)@table_z)
    axis = floor - .003*grasp_y
    high = axis + table_z * ((np.asarray(start[:3])-axis)@table_z)
    return {
        "orient": packed(np.asarray(start[:3]), orientation),
        "translate": packed(high, orientation),
        "hover": packed(axis+.105*table_z, orientation),
        "grasp": packed(axis+.046*table_z, orientation),
        "lift": packed(axis+.081*table_z, orientation),
    }


def ready_robot():
    robot = Flexiv("Rizon4-REPLACE-ME", ["192.0.2.10"]).robot
    check_health(robot, rdk.Mode.IDLE)
    if robot.busy() or not robot.stopped():
        raise RuntimeError("The robot must start stationary.")
    tool=rdk.Tool(robot)
    if tool.name() != "Robotiq-2F-85" or not np.allclose(tool.params().tcp_location,
            [0.,0.,.15,1.,0.,0.,0.],atol=1e-4):
        raise RuntimeError("Active tool or TCP differs from the checkerboard session.")
    return robot


def ik_path(robot, waypoints, start):
    model=rdk.Model(robot)
    jlimits=robot.info()
    seed=np.asarray(robot.states().q[:7])
    first=seed.copy()
    position=np.asarray(start[:3])
    orientation=state_rotation(start)
    for name,target in waypoints:
        end = np.asarray(target[:3])
        end_orientation = state_rotation(target)
        slerp = Slerp([0,1], Rotation.concatenate([orientation,end_orientation]))
        start_seed=seed.copy()
        for ratio in (.25,.5,.75,1):
            p=packed(position+ratio*(end-position),slerp(ratio))
            reachable, solution=model.reachable(p,seed.tolist(),False)
            if not reachable:
                raise RuntimeError(f"Unreachable waypoint along {name}")
            joints=np.asarray(solution)
            if (len(joints)!=7 or not np.isfinite(joints).all()
                    or np.min(np.minimum(joints-jlimits.q_min,jlimits.q_max-joints))<math.radians(4)
                    or np.max(np.abs(seed-joints))>math.radians(10)
                    or np.max(np.abs(first-joints))>math.radians(32)):
                raise RuntimeError(f"Poor joint clearance or a discontinuous IK solution along {name}")
            seed=joints
        joint_change_deg = float(np.max(np.rad2deg(np.abs(seed-start_seed))))
        print("CHECKED", name, np.round(end*1000,2).tolist(),
              "max_joint_change_deg", round(joint_change_deg,2), flush=True)
        position=end
        orientation=state_rotation(target)


def read_jaws(fd,check=True):
    status=read_status_registers(fd,9)
    if check and not fingers.is_ready(status):
        raise RuntimeError(f"Gripper is not ready: {status}")
    return status


def is_reached(state,target_xyz,target_rotation):
    return (np.linalg.norm(np.asarray(state.tcp_pose[:3])-target_xyz) < .0012
            and (target_rotation.inv()*state_rotation(state.tcp_pose)).magnitude() < math.radians(.5)
            and np.linalg.norm(np.asarray(state.tcp_vel[:3])) < .002
            and np.linalg.norm(np.asarray(state.tcp_vel[3:])) < .025)


def move(robot, fd, name, target, max_speed, *, monitor=None):
    check_health(robot, rdk.Mode.NRT_CARTESIAN_MOTION_FORCE)
    state=robot.states()
    start_xyz=np.asarray(state.tcp_pose[:3])
    start_force=np.asarray(state.ext_wrench_in_world[:3])
    xyz=np.asarray(target[:3])
    rot=state_rotation(target)
    displacement=xyz-start_xyz
    length=np.linalg.norm(displacement)
    vector=displacement/length if length>.0001 else np.zeros(3)
    robot.SendCartesianMotionForce(target, [0.]*6, max_speed, .12, .08, .25)
    deadline=time.monotonic()+max(10.,2.*length/max_speed+6)
    arrived_on=None
    next_gripper=0.
    while time.monotonic()<deadline:
        check_health(robot, rdk.Mode.NRT_CARTESIAN_MOTION_FORCE)
        state=robot.states()
        traveled=np.asarray(state.tcp_pose[:3])-start_xyz
        along=np.dot(traveled,vector)
        force=np.asarray(state.ext_wrench_in_world[:3])
        if (not np.isfinite(traveled).all() or not np.isfinite(force).all()
                or np.linalg.norm(traveled-along*vector)>.010
                or not -.004<=along<=length+.004
                or np.linalg.norm(force-start_force)>14.):
            raise RuntimeError(f"Unexpected TCP motion or force during {name}.")
        if monitor is not None:
            monitor(traveled,force-start_force)
        now=time.monotonic()
        if now>=next_gripper:
            read_jaws(fd)
            next_gripper=now+.1
        reached = is_reached(state,xyz,rot)
        arrived_on = (arrived_on or now) if reached else None
        if arrived_on is not None and now-arrived_on>.25:
            print("ARRIVED",name,np.round(np.asarray(state.tcp_pose[:3])*1000,2).tolist(),flush=True)
            return
        time.sleep(.035)
    raise TimeoutError(f"TCP did not settle at {name}.")


def jaw_command(fd, requested, allowed_objects):
    read_jaws(fd)
    fingers.write_action(fd,9,fingers.GO_TO,requested)
    return fingers.wait_for_status(
        fd,9,
        lambda status: fingers.is_ready(status) and status["gGTO"]==1
        and status["requested_position_raw"]==requested and status["gOBJ"] in allowed_objects,
        "jaw position or contact", {fingers.NO_FAULT})


def enter_motion(robot):
    robot.SwitchMode(rdk.Mode.NRT_CARTESIAN_MOTION_FORCE)
    check_health(robot,rdk.Mode.NRT_CARTESIAN_MOTION_FORCE)
    robot.SetForceControlAxis([False]*6)
    robot.SetMaxContactWrench([15.,15.,15.,3.,3.,3.])


def evidence(camera, fd, destination):
    try:
        for _ in range(3):
            read_jaws(fd)
            sample = camera.read()
            if sample is not None and cv2.imwrite(str(destination), sample["rgb_image"]):
                print("IMAGE", destination, flush=True)
                return
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print("Evidence image unavailable:", error, flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("measurements",type=Path)
    parser.add_argument("--hover",action="store_true")
    parser.add_argument("--grasp",action="store_true")
    args=parser.parse_args()
    if args.hover and args.grasp:
        parser.error("Select one execution stage.")
    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    scene=json.loads(args.measurements.read_text())
    robot=ready_robot()
    current=robot.states().tcp_pose
    R=np.asarray(scene["world_from_tcp"])
    initial=packed(R[:3,3],Rotation.from_matrix(R[:3,:3]))
    planned=waypoints(scene,initial)
    anchor=planned["hover"] if args.grasp else initial
    if (np.linalg.norm(np.asarray(current[:3])-anchor[:3])>.003
            or (state_rotation(current).inv()*state_rotation(anchor)).magnitude()>math.radians(1)):
        raise RuntimeError("Live robot pose no longer matches the observed start configuration.")
    names = ("grasp","lift","grasp","hover") if args.grasp else ("orient","translate","hover","grasp")
    ik_path(robot,[(name,planned[name]) for name in names],current)
    if not (args.hover or args.grasp):
        return
    with ExitStack() as sessions:
        camera=None
        if args.grasp:
            camera=Orbbec(30)
            sessions.callback(camera.close)
        fd=sessions.enter_context(serial_port("/dev/ttyUSB0"))
        if args.hover:
            fingers.activate_if_needed(fd,9)
            print("OPEN",jaw_command(fd,0,{3}),flush=True)
        else:
            jaw=read_jaws(fd,False)
            if not (jaw["activation_bit"] and jaw["gSTA"]==3 and jaw["position_raw"]<=8):
                raise RuntimeError("The fingers are not positioned open at the hover point.")
            if not fingers.is_ready(jaw):
                # At the non-contact hover the jaws are clear of the object.
                fingers.activate_if_needed(fd,9)
                jaw_command(fd,0,{3})
        try:
            enter_motion(robot)
            if args.hover:
                for name in ("orient","translate","hover"):
                    move(robot,fd,name,planned[name],.018)
            else:
                move(robot,fd,"grasp",planned["grasp"],.008)
                result=jaw_command(fd,255,{2,3})
                print("CLOSE",result,flush=True)
                if result["gOBJ"]!=2 or not 70<=result["position_raw"]<=205:
                    jaw_command(fd,0,{3})
                    move(robot,fd,"hover after failed grasp",planned["hover"],.012)
                    raise RuntimeError("The gripper did not confirm contact at the expected opening.")
                move(robot,fd,"lift",planned["lift"],.012)
                hold=read_jaws(fd)
                print("HOLD",hold,flush=True)
                if hold["gOBJ"]!=2 or abs(hold["position_raw"]-result["position_raw"])>6:
                    raise RuntimeError("Gripper contact changed during the lift.")
                evidence(camera, fd, args.measurements.parent/"lifted.png")
                for _ in range(6):
                    time.sleep(.1)
                    read_jaws(fd)
                move(robot,fd,"place",planned["grasp"],.008)
                print("RELEASE",jaw_command(fd,0,{3}),flush=True)
                move(robot,fd,"retract",planned["hover"],.012)
                evidence(camera, fd, args.measurements.parent/"released.png")
        finally:
            robot.Stop()
    print("FINAL",robot.mode().name,robot.stopped(),flush=True)


if __name__=="__main__":
    main()
