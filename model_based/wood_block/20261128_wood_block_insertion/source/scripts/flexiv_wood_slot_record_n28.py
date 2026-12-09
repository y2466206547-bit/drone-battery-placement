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
from scipy.spatial.transform import Rotation

from camera_interface import create_camera
from flexiv_yellow_pick_control_n27 import (
    enter_motion, fingers, ik_path, jaw_command, move, packed,
    read_jaws, serial_port, state_rotation, unit,
)
from teaching.devices import Flexiv
from teaching.return_to_start import check_health
from teaching.wood_slot_geometry import measure_closure_shift
from slot_rim_alignment_n28 import RimRegistration
from slot_insertion_record_n28 import insertion_recording
from slot_multiview_align_n28 import (
    JAW_CENTER_TCP, View, angle, assess, assess_grasp, assess_open_grasp,
    dimensions_for, held_outline, locate_pick, measure_aperture, pickup_texture, verify_scene,
)

PICK_CENTER_TOLERANCE_M = .00030
CLAMPED_CENTER_TOLERANCE_M = .00025
PICK_INSPECTION_HEIGHT_M = .032


def approach(edge, normal, current_x):
    x = unit(np.asarray(edge) - np.dot(edge, normal)*normal)
    if x @ current_x < 0:
        x = -x
    z = -normal
    return Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z)))


def calculate(geometry):
    start = geometry["start_tcp_pose"]
    n = unit(np.array(geometry["table_normal_world"]))
    current = state_rotation(start)
    current_x = current.as_matrix()[:, 0]
    pick_rotation = approach(geometry["block"]["edge_direction_world"], n, current_x)
    slot_rotation = approach(geometry["opening"]["edge_direction_world"], n, current_x)
    pick_floor = np.array(geometry["block"]["floor_at_center_world_m"])
    slot_floor = np.array(geometry["opening"]["floor_at_center_world_m"])
    pick_axis = pick_floor - pick_rotation.apply(JAW_CENTER_TCP)
    slot_axis = slot_floor - slot_rotation.apply(JAW_CENTER_TCP)
    return n, {
        "raise clear": packed(np.asarray(start[:3]) + .035*n,current),
        "face cube": packed(np.asarray(start[:3]) + .035*n,pick_rotation),
        "cube hover": packed(pick_axis + .139*n, pick_rotation),
        "grasp": packed(pick_axis+.046*n,pick_rotation),
        "transfer": packed(slot_axis+.139*n,pick_rotation),
        "slot hover": packed(slot_axis+.139*n,slot_rotation),
        "release": packed(slot_axis+.054*n,slot_rotation),
    }


def capture(camera, fd, path):
    for _ in range(3):
        read_jaws(fd)
        frame = camera.capture_frame().require_color()
        if cv2.imwrite(str(path), frame):
            print("IMAGE",path,flush=True)
            return
    raise RuntimeError(f"Failed to save {path.name}")


def hold_state(robot, fd):
    status=read_jaws(fd)
    if status["gOBJ"] != 2 or not 85 <= status["position_raw"] <= 220 or robot.fault():
        raise RuntimeError("The gripper did not retain a contact at the cube opening.")
    return status


def readiness():
    robot=Flexiv("Rizon4-REPLACE-ME",["192.0.2.10"]).robot
    tool=rdk.Tool(robot)
    if (robot.fault() or not robot.estop_released() or not robot.stopped() or robot.busy()
            or robot.mode()!=rdk.Mode.IDLE
            or robot.operational_status().name not in ("READY","NOT_ENABLED")):
        raise RuntimeError(f"The controller is not available for remote motion: {robot.operational_status().name}")
    if tool.name()!="Robotiq-2F-85" or not np.allclose(tool.params().tcp_location,
            [0.,0.,.15,1.,0.,0.,0.],atol=1.e-4):
        raise RuntimeError("The active tool and TCP do not match the calibration.")
    return robot


def enable_if_needed(robot):
    if not robot.operational():
        robot.Enable()
        deadline=time.monotonic()+10
        while time.monotonic()<deadline and not robot.operational():
            if robot.fault() or not robot.estop_released():
                raise RuntimeError("The controller reported a fault or released status changed during enable.")
            time.sleep(.1)
    check_health(robot,rdk.Mode.IDLE)


def visual_samples(camera, directory, robot, fd, geometry, label, analyze, holding,
                   *, max_frames=3, burst=1):
    measurements=[]
    intrinsics=camera.get_intrinsics().to_dict()
    # The SDK can retain frames collected during the previous move.
    for _ in range(9):
        if holding:
            hold_state(robot,fd)
        else:
            read_jaws(fd)
        check_health(robot,rdk.Mode.NRT_CARTESIAN_MOTION_FORCE)
        camera.capture_frame()
    anchor=robot.states().tcp_pose
    previous_timestamp=None
    for index in range(max_frames):
        if holding:
            hold_state(robot,fd)
        else:
            jaw=read_jaws(fd)
            if jaw["gOBJ"]!=3 or jaw["position_raw"]>8 or jaw["requested_position_raw"]!=0:
                raise RuntimeError("Expected fully open jaws during pre-grasp vision.")
        check_health(robot,rdk.Mode.NRT_CARTESIAN_MOTION_FORCE)
        frames=[]
        first_pose=robot.states().tcp_pose
        for _ in range(burst):
            if holding:
                hold_state(robot,fd)
            frame=camera.capture_frame()
            if (frame.timestamp_s is None
                    or (previous_timestamp is not None and frame.timestamp_s<=previous_timestamp)):
                raise ValueError("The camera did not supply a fresh frame.")
            previous_timestamp=frame.timestamp_s
            state=robot.states()
            if burst>1 and (np.linalg.norm(np.asarray(state.tcp_pose[:3])-first_pose[:3])>.0001
                    or (state_rotation(first_pose).inv()*state_rotation(state.tcp_pose)).magnitude()
                    >math.radians(.06)):
                raise ValueError("The robot moved while acquiring a stationary image burst.")
            frames.append(frame.require_color().copy())
        image=frames[0] if burst==1 else np.rint(np.mean(frames,axis=0)).astype(np.uint8)
        if (np.linalg.norm(np.asarray(state.tcp_pose[:3])-anchor[:3])>.0003
                or (state_rotation(anchor).inv()*state_rotation(state.tcp_pose)).magnitude()>math.radians(.15)):
            raise ValueError("TCP shifted while the calibration was gathering stationary frames.")
        view=View(geometry,state.tcp_pose,intrinsics)
        evidence=directory/f"{label}-{index+1}"
        try:
            measurement,overlay=analyze(geometry,view,image)
        except (ValueError,RuntimeError,cv2.error) as error:
            cv2.imwrite(str(evidence)+"-rejected.png",image)
            evidence.with_suffix(".json").write_text(json.dumps({
                "tcp":list(state.tcp_pose), "intrinsics":intrinsics,
                "frame_timestamp_s":frame.timestamp_s, "averaged_frames":burst, "error":str(error),
            },indent=2))
            print(f"{label} frame {index+1}: {error}",flush=True)
            continue
        measurements.append(measurement)
        cv2.imwrite(str(evidence)+".png",overlay)
        if label.startswith(("slot-","pre-grasp","pre-close-","closed-at-pickup","lifted")):
            cv2.imwrite(str(evidence)+"-raw.png",image)
        evidence.with_suffix(".json").write_text(json.dumps({
            "tcp":list(state.tcp_pose), "intrinsics":intrinsics,
            "frame_timestamp_s":frame.timestamp_s, "averaged_frames":burst, "measurement":measurement,
        },indent=2))
        if len(measurements)==3:
            break
    return measurements


def consensus(measurements):
    if len(measurements)<2:
        raise ValueError("Too few valid visual measurements.")
    translations=np.asarray([m["correction_world_m"] for m in measurements])
    angles=np.asarray([m["yaw_deg"] for m in measurements])
    translation=np.median(translations,axis=0)
    if np.max(np.linalg.norm(translations-translation,axis=1))>.00065 or np.ptp(angles)>.9:
        raise ValueError("Visual measurements of center or angle disagree.")
    return translation, float(np.median(angles))


def pick_measurement(geometry, view, image):
    translation,yaw,overlay=locate_pick(geometry,view,image)
    return {"correction_world_m":translation.tolist(), "yaw_deg":yaw}, overlay


def corrected_pick(planned, reference, normal, translation, yaw):
    rotation=Rotation.from_rotvec(normal*math.radians(yaw))
    result={}
    for name in ("cube hover","grasp"):
        target=planned[name]
        orientation=state_rotation(target)
        jaw_shift=orientation.apply(JAW_CENTER_TCP)-(rotation*orientation).apply(JAW_CENTER_TCP)
        result[name]=packed(np.asarray(target[:3])+translation+jaw_shift,rotation*orientation)
    ik_path(reference,list(result.items()),reference.states().tcp_pose)
    return result


def grasp_clearance(measurements,*,check_center=True):
    if len(measurements)<3:
        raise ValueError("Need three views of the held cube before transferring.")
    center=max(np.linalg.norm(m["center_error_tcp_xy_m"]) for m in measurements)
    yaw=max(abs(m["yaw_deg"]) for m in measurements)
    print("VERIFIED held center deviation mm",round(center*1000,2),"yaw deg",round(yaw,2),flush=True)
    if (check_center and center>.0013) or yaw>2.5:
        raise ValueError("The cube is held too far from the intended grasp center.")


def verify_open_grasp(measurements,*,center_tolerance=PICK_CENTER_TOLERANCE_M):
    if len(measurements)<3:
        raise ValueError("Need three views of the cube at the grasp height before closing.")
    consensus(measurements)
    center=max(np.linalg.norm(m["correction_world_m"]) for m in measurements)
    yaw=max(abs(m["yaw_deg"]) for m in measurements)
    print("VERIFIED pre-close center deviation mm",round(center*1000,2),
          "yaw deg",round(yaw,2),flush=True)
    if center>center_tolerance or yaw>2.:
        raise ValueError("The open gripper is not centered on the cube.")


def pickup_inspection_pose(grasp,normal):
    return packed(np.asarray(grasp[:3])+PICK_INSPECTION_HEIGHT_M*normal,state_rotation(grasp))


def center_before_closing(camera,directory,robot,fd,geometry,planned,normal,analyze,
                          *, prefix="pre-close",expected_shift=None,origin=None):
    start=planned["grasp"] if origin is None else origin
    for attempt in range(3):
        grasp=planned["grasp"]
        inspect=pickup_inspection_pose(grasp,normal)
        ik_path(robot,[("inspection height",inspect),("pickup",grasp),("retract",inspect)],
                robot.states().tcp_pose)
        move(robot,fd,"center above wood block",inspect,.012)
        move(robot,fd,"open at pickup",grasp,.008)
        samples=[]
        label=f"{prefix}-{attempt+1}"
        try:
            samples=visual_samples(camera,directory,robot,fd,geometry,label,analyze,
                                   holding=False,max_frames=8,burst=3)
            verify_open_grasp(samples)
            if expected_shift is not None:
                errors=np.asarray([item["correction_world_m"] for item in samples])+expected_shift
                if np.max(np.linalg.norm(errors,axis=1))>CLAMPED_CENTER_TOLERANCE_M:
                    raise ValueError("The predicted clamped center is outside the permitted offset.")
            return planned,samples,label
        except ValueError:
            move(robot,fd,"retract open jaws",inspect,.012)
            if attempt==2 or len(samples)!=3:
                raise
            delta,yaw=consensus(samples)
            if expected_shift is not None:
                delta+=expected_shift
            if np.linalg.norm(delta)>.0025 or abs(delta@normal)>.0001 or abs(yaw)>3.:
                raise
            updated=planned|corrected_pick(planned,robot,normal,delta,yaw)
            total=np.asarray(updated["grasp"][:3])-start[:3]
            total_rotation=(state_rotation(start).inv()*state_rotation(updated["grasp"])).magnitude()
            if np.linalg.norm(total)>.0035 or total_rotation>math.radians(4.):
                raise ValueError("The total pre-close correction exceeds the safe local range.")
            print("OPEN-JAW recenter mm",np.round(delta*1000,2).tolist(),
                  "yaw deg",round(yaw,2),flush=True)
            planned=updated
    raise RuntimeError("The pre-close routine did not return a verified pose.")


def last_valid_capture(directory,label):
    snapshots=sorted((path for path in directory.glob(f"{label}-*.json")
                      if path.stem.removeprefix(label+"-").isdigit()),
                     key=lambda path:int(path.stem.rsplit("-",1)[1]),reverse=True)
    for snapshot in snapshots:
        record=json.loads(snapshot.read_text())
        if "measurement" in record:
            image=cv2.imread(str(snapshot.with_suffix(""))+"-raw.png")
            if image is not None:
                return record,image
    raise ValueError(f"No valid raw capture for {label}.")


def closure_analyzer(directory,label,geometry,*,contour=False):
    record,image=last_valid_capture(directory,label)
    before_view=View(geometry,record["tcp"],record["intrinsics"])
    center=np.asarray(record["measurement"]["block_center_world_m"])
    across=np.asarray(geometry["block"]["edge_direction_world"])
    dimensions=dimensions_for(geometry["block"])

    def analyze(geo,view,current):
        if np.linalg.norm(view.world_tcp[:3,3]-before_view.world_tcp[:3,3])>.0004:
            raise ValueError("The TCP changed position since the open-jaw observation.")
        if contour:
            _,corners=held_outline(geo,view,current)
            observed=corners.mean(axis=0)
            displacement=observed-center
            displacement-=view.normal*(displacement@view.normal)
            source={"method":"contour"}
        else:
            displacement,score=measure_closure_shift(
                image,before_view,current,view,center,across,dimensions)
            observed=center+displacement
            source={"method":"texture","match_score":score}
        pivot=view.world_tcp
        jaw=pivot[:3,3]+pivot[:3,:3]@JAW_CENTER_TCP
        error=observed-jaw
        error-=view.normal*(error@view.normal)
        before_pixel,after_pixel=view.project([jaw+view.normal*((observed-jaw)@view.normal),
                                             observed]).round().astype(int)
        overlay=current.copy()
        cv2.drawMarker(overlay,tuple(before_pixel),(255,0,255),cv2.MARKER_TILTED_CROSS,18,1)
        cv2.drawMarker(overlay,tuple(after_pixel),(0,220,0),cv2.MARKER_CROSS,18,1)
        return {"displacement_world_m":displacement.tolist(),**source,
                "block_center_world_m":observed.tolist(),
                "closed_center_error_world_m":error.tolist()},overlay

    return analyze


def verify_closure_shift(measurements):
    if len(measurements)<3:
        raise ValueError("Need three views of the block after closing, before lifting.")
    displacements=np.asarray([item["displacement_world_m"] for item in measurements])
    median=np.median(displacements,axis=0)
    maximum=np.max(np.linalg.norm(displacements,axis=1))
    if np.max(np.linalg.norm(displacements-median,axis=1))>.00025:
        raise ValueError("Closure measurements disagree.")
    print("VERIFIED closing shift mm",round(maximum*1000,2),flush=True)
    if maximum>.0006:
        raise ValueError("Closing the jaws shifted the block at the pickup height.")


def single_descent_grasp(camera,directory,robot,fd,geometry,planned,analyze):
    hover=planned["cube hover"]
    grasp=planned["grasp"]
    ik_path(robot,[("pickup",grasp),("lift",hover)],robot.states().tcp_pose)
    move(robot,fd,"single descent to pickup",grasp,.008)
    closed_label="closed-at-pickup"
    try:
        before=visual_samples(camera,directory,robot,fd,geometry,"pre-close-1",analyze,
                              holding=False,max_frames=8,burst=3)
        verify_open_grasp(before,center_tolerance=.0015)
        measure=closure_analyzer(directory,"pre-close-1",geometry)
        geometry["grasp_tcp_m"]=list(robot.states().tcp_pose[:3])
        contact=jaw_command(fd,255,{2,3})
        if contact["gOBJ"]!=2 or not 85<=contact["position_raw"]<=220:
            raise ValueError("The block did not reach the expected closing contact.")
        closed=visual_samples(camera,directory,robot,fd,geometry,closed_label,measure,
                              holding=True,max_frames=8,burst=3)
        if len(closed)<3:
            closed_label="closed-at-pickup-contour"
            outline=closure_analyzer(directory,"pre-close-1",geometry,contour=True)
            closed=visual_samples(camera,directory,robot,fd,geometry,closed_label,outline,
                                  holding=True,max_frames=6,burst=3)
        verify_closure_shift(closed)
    except ValueError:
        jaw_command(fd,0,{3})
        move(robot,fd,"retract open jaws",hover,.012)
        raise
    center=max(np.linalg.norm(item["closed_center_error_world_m"]) for item in closed)
    print("MEASURED clamped center offset mm",round(center*1000,2),flush=True)
    return closed_label,contact


def clamped_grasp(camera,directory,robot,fd,geometry,planned,normal,analyze):
    original=planned["grasp"]
    expected_shift=None
    for attempt in range(2):
        suffix="-retry" if attempt else ""
        planned,before,label=center_before_closing(
            camera,directory,robot,fd,geometry,planned,normal,analyze,
            prefix="pre-close"+suffix,expected_shift=expected_shift,origin=original)
        inspect=pickup_inspection_pose(planned["grasp"],normal)
        measure=closure_analyzer(directory,label,geometry)
        pose=list(robot.states().tcp_pose)
        geometry["grasp_tcp_m"]=pose[:3]
        contact=jaw_command(fd,255,{2,3})
        closed_label="closed-at-pickup"+suffix
        try:
            if contact["gOBJ"]!=2 or not 85<=contact["position_raw"]<=220:
                raise ValueError("The block did not reach the expected closing contact.")
            closed=visual_samples(camera,directory,robot,fd,geometry,closed_label,measure,
                                  holding=True,max_frames=8,burst=3)
            verify_closure_shift(closed)
        except ValueError:
            jaw_command(fd,0,{3})
            move(robot,fd,"retract released jaws",inspect,.012)
            raise
        center=max(np.linalg.norm(item["closed_center_error_world_m"]) for item in closed)
        print("VERIFIED clamped center deviation mm",round(center*1000,2),flush=True)
        if center<=CLAMPED_CENTER_TOLERANCE_M:
            return planned,pose,before,closed,closed_label,contact
        jaw_command(fd,0,{3})
        move(robot,fd,"retract before regrasp",inspect,.012)
        travel=np.linalg.norm(np.asarray(planned["grasp"][:3])-original[:3])
        if attempt or travel>.003:
            raise ValueError("The clamped block is off-center and cannot be corrected locally.")
        expected_shift=np.median([item["displacement_world_m"] for item in closed],axis=0)
        size=np.linalg.norm(expected_shift)
        if size>.00020:
            expected_shift*=.00020/size
        print("REGRASP closing-shift compensation mm",np.round(expected_shift*1000,2).tolist(),flush=True)
    raise RuntimeError("Grasp verification did not return a clamped block.")


def lift_analyzer(directory,label,geometry):
    record,image=last_valid_capture(directory,label)
    before=View(geometry,record["tcp"],record["intrinsics"])
    center=np.asarray(record["measurement"]["block_center_world_m"])
    inverse_tcp=np.linalg.inv(before.world_tcp)
    across=np.asarray(geometry["block"]["edge_direction_world"])
    dimensions=dimensions_for(geometry["block"])

    def compare(geo,view,current):
        expected=view.world_tcp@inverse_tcp
        delta,score=measure_closure_shift(
            image,before,current,view,center,across,dimensions,expected_motion=expected)
        wanted=expected[:3,:3]@center+expected[:3,3]
        observed=wanted+expected[:3,:3]@delta
        pivot=view.world_tcp
        error=pivot[:3,:2].T@(observed-pivot[:3,3])-JAW_CENTER_TCP[:2]
        a,b=view.project([wanted,observed]).round().astype(int)
        overlay=current.copy()
        cv2.drawMarker(overlay,tuple(a),(255,0,255),cv2.MARKER_TILTED_CROSS,18,1)
        cv2.drawMarker(overlay,tuple(b),(0,220,0),cv2.MARKER_CROSS,18,1)
        measurement={"displacement_world_m":delta.tolist(),"match_score":score,
                     "held_center_error_tcp_xy_m":error.tolist()}
        try:
            contour,_=assess_grasp(geo,view,current)
        except (ValueError,cv2.error):
            contour=None
        if contour is not None:
            measurement["contour_center_error_tcp_xy_m"]=contour["center_error_tcp_xy_m"]
            measurement["held_yaw_deg"]=contour["yaw_deg"]
        return measurement,overlay

    return compare


def verify_lifted_center(samples):
    if len(samples)!=3:
        raise ValueError("Need three views to verify centering after lift.")
    centers=np.asarray([item["held_center_error_tcp_xy_m"] for item in samples])
    maximum=np.max(np.linalg.norm(centers,axis=1))
    print("VERIFIED tracked center after lift mm",round(maximum*1000,2),flush=True)
    motion=max(np.linalg.norm(item["displacement_world_m"]) for item in samples)
    print("VERIFIED planar motion during lift mm",round(motion*1000,2),flush=True)
    if maximum>PICK_CENTER_TOLERANCE_M or motion>.00025:
        raise ValueError("The object was off-center after lifting.")


def slot_clearance(measurements):
    if len(measurements)<3:
        raise ValueError("Need three views at the corrected hover before descending.")
    consensus(measurements)
    center=max(np.linalg.norm(m["center_error_world_m"]) for m in measurements)
    yaw=max(abs(m["yaw_deg"]) for m in measurements)
    margin=min(m["minimum_margin_m"] for m in measurements)
    lateral=max(abs(m["lateral_center_error_m"]) for m in measurements)
    left_right=np.min([m["left_right_clearance_m"] for m in measurements],axis=0)
    print("VERIFIED residual mm",round(center*1000,2),"yaw deg",round(yaw,2),
          "minimum corner margin mm",round(margin*1000,2),
          "left/right minima mm",np.round(left_right*1000,2).tolist(),
          "lateral offset mm",round(lateral*1000,2),flush=True)
    if lateral>.00030 or min(left_right)<.0008:
        raise ValueError("The wood block is not centered with clearance on both side walls.")
    if center>.00075 or yaw>1.5 or margin<.0008:
        raise ValueError("Insufficient measured clearance for the insertion.")


def aperture_reference(samples,normal):
    if len(samples)!=3:
        raise ValueError("Need three independent views of the unobstructed rim.")
    centers=np.asarray([sample["center_m"] for sample in samples])
    dimensions=np.asarray([sample["dimensions_m"] for sample in samples])
    axes=np.asarray([sample["axis"] for sample in samples])
    center=np.median(centers,axis=0)
    axis=unit(np.median(axes,axis=0))
    if (np.max(np.linalg.norm(centers-center,axis=1))>.00065
            or np.max(np.ptp(dimensions,axis=0))>.00085
            or max(abs(angle(axis,item,normal)) for item in axes)>1.):
        raise ValueError("Unobstructed rim measurements disagree.")
    conservative_size=np.min(dimensions,axis=0)
    print("APERTURE reference mm",np.round(conservative_size*1000,2).tolist(),flush=True)
    return {"center_m":center.tolist(),"axis":axis.tolist(),
            "dimensions_m":conservative_size.tolist()}


def align_over_slot(camera,directory,robot,fd,geometry,normal):
    origin=robot.states().tcp_pose
    record,image=last_valid_capture(directory,"slot-survey")
    saved_view=View(geometry,record["tcp"],record["intrinsics"])
    rim=RimRegistration(saved_view,image,geometry["aperture_reference"])

    def measure(geo,view,frame):
        return assess(geo,view,frame,rim_registration=rim)

    def read_stable(label):
        samples=visual_samples(camera,directory,robot,fd,geometry,label,measure,
                               holding=True,max_frames=6,burst=3)
        try:
            consensus(samples)
        except ValueError:
            samples=visual_samples(camera,directory,robot,fd,geometry,label+"-repeat",measure,
                                   holding=True,max_frames=6,burst=3)
            consensus(samples)
        return samples

    samples=read_stable("slot-initial")
    for attempt in range(2):
        delta,yaw=consensus(samples)
        anchor=robot.states().tcp_pose
        xyz=np.asarray(anchor[:3])+delta
        rotation=Rotation.from_rotvec(normal*math.radians(yaw))*state_rotation(anchor)
        total_yaw=(state_rotation(origin).inv()*rotation).magnitude()
        if (np.linalg.norm(xyz-origin[:3])>.005 or abs(delta@normal)>.0001
                or total_yaw>math.radians(6.)):
            raise ValueError("Slot correction exceeded the safe hover adjustment.")
        adjusted=packed(xyz,rotation)
        print("SLOT hover adjustment mm",np.round(delta*1000,2).tolist(),
              "yaw deg",round(yaw,2),flush=True)
        ik_path(robot,[("corrected slot hover",adjusted)],anchor)
        move(robot,fd,"corrected slot hover",adjusted,.009)
        samples=read_stable(f"slot-verified-{attempt+1}")
        try:
            slot_clearance(samples)
            return unit(np.median([item["slot_lateral_axis_world"] for item in samples],axis=0))
        except ValueError:
            if attempt or len(samples)<3:
                raise


def recover_pick(robot, fd, planned):
    for label, point in (("return above pickup", planned["cube hover"]),
                         ("return to source", planned["grasp"])):
        hold_state(robot,fd)
        move(robot,fd,label,point,.009 if label=="return to source" else .017)
    print("REOPEN",jaw_command(fd,0,{3}),flush=True)
    move(robot,fd,"recover hover",planned["cube hover"],.015)


def descend_with_lateral_check(robot,fd,release,directory,axis):
    samples=[]
    excessive_force=0
    started=time.monotonic()

    def monitor(traveled,force_delta):
        nonlocal excessive_force
        lateral_mm=1000*float(traveled@axis)
        lateral_force=float(force_delta@axis)
        samples.append({"seconds":time.monotonic()-started,
                        "lateral_travel_mm":lateral_mm,"lateral_force_change_n":lateral_force})
        if abs(lateral_mm)>.35:
            raise RuntimeError("Insertion stopped after excess left/right TCP motion.")
        excessive_force=excessive_force+1 if abs(lateral_force)>3. else 0
        if excessive_force>=3:
            raise RuntimeError("Insertion stopped after detecting sustained lateral force.")

    try:
        move(robot,fd,"release",release,.006,monitor=monitor)
    except BaseException:
        robot.Stop()
        raise
    finally:
        (directory/"insertion-lateral-trace.json").write_text(json.dumps(samples,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--resume-hover",action="store_true")
    parser.add_argument("--wood-demo",action="store_true")
    args=parser.parse_args()
    directory=args.directory
    geometry=json.loads((directory/"plan_geometry.json").read_text())
    n, planned=calculate(geometry)
    texture_profile=directory/"pickup-texture-reference.json"
    texture_target=pickup_texture(texture_profile,geometry) if texture_profile.exists() else None

    def verify_target(geo,view,image):
        if texture_target is not None:
            try:
                return texture_target(geo,view,image)
            except ValueError:
                pass
        return assess_open_grasp(geo,view,image)

    def measure_demo_approach(geo,view,image):
        target,overlay=verify_target(geo,view,image)
        top=np.asarray(geo["block"]["top_center_world_m"])
        delta=np.asarray(target["block_center_world_m"])-top
        delta-=view.normal*(delta@view.normal)
        return {"correction_world_m":delta.tolist(),"yaw_deg":0.,
                "block_center_world_m":target["block_center_world_m"]},overlay

    robot=readiness()
    current=robot.states().tcp_pose
    initial=geometry["start_tcp_pose"]
    if (np.linalg.norm(np.asarray(current[:3])-initial[:3])>.002
            or (state_rotation(current).inv()*state_rotation(initial)).magnitude()>math.radians(.7)):
        raise RuntimeError("The robot moved after the two objects were measured.")
    support=np.asarray(geometry["block"]["floor_at_center_world_m"])
    if (np.asarray(current[:3])-support)@n>=.136:
        planned["face cube"]=packed(current[:3],state_rotation(planned["cube hover"]))
        approach_stages=("face cube","cube hover")
    else:
        approach_stages=("raise clear","face cube","cube hover")
    sequence=("grasp","cube hover","transfer","slot hover","release","slot hover")
    if args.resume_hover:
        hover=planned["cube hover"]
        if (np.linalg.norm(np.asarray(current[:3])-hover[:3])>.006
                or (state_rotation(current).inv()*state_rotation(hover)).magnitude()>math.radians(3.)):
            raise RuntimeError("Resuming requires the robot to be at the cube hover.")
    route=sequence if args.resume_hover else approach_stages+sequence
    ik_path(robot,[(key,planned[key]) for key in route],current)
    if not args.execute:
        return

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM,interrupted)
    with ExitStack() as stack:
        camera=stack.enter_context(create_camera("orbbec-gemini305",width=1280,height=800,fps=10))
        verify_scene(directory,camera.capture_frame(warmup_frames=5).require_color())
        enable_if_needed(robot)
        if np.linalg.norm(np.asarray(robot.states().tcp_pose[:3])-current[:3])>.002:
            raise RuntimeError("The TCP moved while the controller was being enabled.")
        fd=stack.enter_context(serial_port("/dev/ttyUSB0"))
        fingers.activate_if_needed(fd,9)
        print("OPEN",jaw_command(fd,0,{3}),flush=True)
        try:
            enter_motion(robot)
            if not args.resume_hover:
                for name in approach_stages:
                    move(robot,fd,name,planned[name],.017)
            rim_samples=visual_samples(camera,directory,robot,fd,geometry,
                                       "slot-survey",measure_aperture,holding=False)
            geometry["aperture_reference"]=aperture_reference(rim_samples,n)
            (directory/"aperture-reference.json").write_text(
                json.dumps(geometry["aperture_reference"],indent=2))
            analyzer=measure_demo_approach if args.wood_demo else pick_measurement
            pick_samples=visual_samples(camera,directory,robot,fd,geometry,
                                        "pre-grasp",analyzer,holding=False,
                                        max_frames=6,burst=3)
            pick_delta,pick_yaw=consensus(pick_samples)
            planned.update(corrected_pick(planned,robot,n,pick_delta,pick_yaw))
            print("PICK CENTER correction mm",np.round(pick_delta*1000,2).tolist(),
                  "yaw deg",round(pick_yaw,2),flush=True)
            if args.wood_demo:
                record,image=last_valid_capture(directory,"pre-grasp")
                refreshed=directory/"pickup-hover-texture.png"
                if not cv2.imwrite(str(refreshed),image):
                    raise RuntimeError("The verified pickup image could not be saved.")
                profile=directory/"pickup-hover-texture.json"
                profile.write_text(json.dumps({
                    "path":str(refreshed),"tcp":record["tcp"],"intrinsics":record["intrinsics"],
                    "center_m":record["measurement"]["block_center_world_m"],
                    "axis":geometry["block"]["edge_direction_world"],
                    "dims_m":dimensions_for(geometry["block"]).tolist(),
                },indent=2))
                texture_target=pickup_texture(profile,geometry)
                move(robot,fd,"set pickup approach",planned["cube hover"],.012)
                closed_label,contact=single_descent_grasp(
                    camera,directory,robot,fd,geometry,planned,verify_target)
            else:
                planned,_,_,_,closed_label,contact=clamped_grasp(
                    camera,directory,robot,fd,geometry,planned,n,verify_target)
            print("PICK CONTACT",contact,flush=True)
            if args.wood_demo:
                move(robot,fd,"single lift to transfer height",planned["cube hover"],.012)
                after_lift=hold_state(robot,fd)
                if abs(after_lift["position_raw"]-contact["position_raw"])>3:
                    recover_pick(robot,fd,planned)
                    raise ValueError("The jaw opening changed during the lift.")
            else:
                measure_lift=lift_analyzer(directory,closed_label,geometry)
                inspect=pickup_inspection_pose(planned["grasp"],n)
                move(robot,fd,"lift to inspect grasp",inspect,.012)
                try:
                    lifted=visual_samples(camera,directory,robot,fd,geometry,"lifted",measure_lift,
                                          holding=True,max_frames=8,burst=3)
                    verify_lifted_center(lifted)
                except ValueError:
                    hold_state(robot,fd)
                    move(robot,fd,"return off-center block",planned["grasp"],.009)
                    jaw_command(fd,0,{3})
                    move(robot,fd,"retract after return",inspect,.012)
                    raise
                move(robot,fd,"lift clear for transfer",planned["cube hover"],.012)
            try:
                grasp_samples=visual_samples(camera,directory,robot,fd,geometry,
                                             "held-grasp",assess_grasp,holding=True,
                                             max_frames=6,burst=3)
                grasp_clearance(grasp_samples,check_center=not args.wood_demo)
            except ValueError:
                recover_pick(robot,fd,planned)
                raise
            try:
                for name in ("transfer","slot hover"):
                    move(robot,fd,name,planned[name],.017)
                    hold_state(robot,fd)
                slot_side=align_over_slot(camera,directory,robot,fd,geometry,n)
            except ValueError:
                recover_pick(robot,fd,planned)
                raise

            above=robot.states().tcp_pose
            descent=(np.asarray(planned["release"][:3])-above[:3])@n
            release=packed(np.asarray(above[:3])+descent*n,state_rotation(above))
            ik_path(robot,[("release",release),("retract",above)],above)
            with insertion_recording(camera,directory) as mark:
                hold_state(robot,fd)
                mark("descent start")
                descend_with_lateral_check(robot,fd,release,directory,slot_side)
                mark("descent settled")
                actual=robot.states().tcp_pose
                lateral=np.asarray(actual[:3])-above[:3]
                lateral-=n*(n@lateral)
                rotated=(state_rotation(above).inv()*state_rotation(actual)).magnitude()
                if np.linalg.norm(lateral)>.0005 or rotated>math.radians(.4):
                    move(robot,fd,"retract held cube",above,.008)
                    recover_pick(robot,fd,planned)
                    raise ValueError("The measured descent drift exceeded the release limit.")
                hold_state(robot,fd)
                mark("open command")
                print("RELEASE",jaw_command(fd,0,{3}),flush=True)
                mark("jaws open")
                move(robot,fd,"retract vertically",above,.012)
                mark("retract settled")
            capture(camera,fd,directory/"placed-in-slot.png")
        finally:
            robot.Stop()
    print("FINAL",robot.mode().name,robot.stopped(),flush=True)


if __name__=="__main__":
    main()
