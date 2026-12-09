import json
from pathlib import Path
import sys
import time

import cv2
import flexivrdk
import numpy as np
from scipy.spatial.transform import Rotation

from checker_camera_n27 import CheckerDetector
from teaching.check_table_depth import camera_model
from teaching.check_yellow_cube import select_yellow, YELLOW_LOW, YELLOW_HIGH
from teaching.devices import Flexiv, Orbbec


calibration = Path("../drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json")


def matrix(pose):
    transform=np.eye(4)
    transform[:3,:3]=Rotation.from_quat(np.asarray(pose)[[4,5,6,3]]).as_matrix()
    transform[:3,3]=pose[:3]
    return transform


def homogeneous(points):
    points = np.asarray(points)
    return np.column_stack((points, np.ones(len(points))))


def live_capture(directory):
    robot=Flexiv("Rizon4-REPLACE-ME",["192.0.2.10"]).robot
    tool=flexivrdk.Tool(robot)
    if not robot.stopped() or robot.fault() or tool.name() != "Robotiq-2F-85":
        raise RuntimeError("Expected the stopped robot and the calibrated gripper.")
    before=robot.states()
    extrinsic=np.array(json.loads(calibration.read_text())["T_camera_to_gripper"])
    camera=Orbbec(30)
    try:
        ob=camera.ob
        align=ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        K,D=camera_model(camera.metadata["rgb"])
        detector=CheckerDetector(K,D)
        observations=[]
        image=None
        deadline=time.monotonic()+7
        while time.monotonic() < deadline and len(observations) < 14:
            frames=camera.pipeline.wait_for_frames(150)
            if frames is None:
                continue
            aligned=align.process(frames)
            if aligned is None:
                continue
            aligned=aligned.as_frame_set()
            c,d=aligned.get_color_frame(), aligned.get_depth_frame()
            if c is None or d is None:
                continue
            image=camera.color_image(c)
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            board=detector.detect(gray)
            mask=select_yellow(image,None)
            if board is None or mask is None:
                continue
            hsv_mask=cv2.inRange(cv2.cvtColor(image,cv2.COLOR_BGR2HSV),YELLOW_LOW,YELLOW_HIGH)
            mass=cv2.dilate(mask,np.ones((7,7),np.uint8)) & hsv_mask
            contours=cv2.findContours(mass,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            contour=max(contours,key=cv2.contourArea).reshape(-1,2)
            if len(contour)<4:
                continue
            y,x=np.nonzero(mask)
            aligned_depth=np.frombuffer(d.get_data(),dtype="<u2").reshape(d.get_height(),d.get_width())
            depths=aligned_depth[y,x].astype(float)*d.get_depth_scale()/1000
            valid=depths>0
            if valid.sum()<100:
                continue
            uv=np.column_stack((x[valid],y[valid]))
            rays=homogeneous(cv2.undistortPoints(uv.reshape(-1,1,2).astype(float),K,D).reshape(-1,2))
            rotation=cv2.Rodrigues(board[0])[0]
            normal=-rotation[:,2]
            board_xyz=board[1].ravel()
            heights=(rays*depths[valid,None]-board_xyz)@normal
            lower,h,upper=np.quantile(heights,[.2,.5,.8])
            if not .008 < h < .085 or upper-lower > .018:
                continue
            contour_rays=homogeneous(cv2.undistortPoints(contour.reshape(-1,1,2).astype(float),K,D).reshape(-1,2))
            top=contour_rays*((board_xyz@normal+h)/(contour_rays@normal))[:,None]
            board_xy=((top-board_xyz)@rotation)[:,:2]
            center,dimensions,rotation_2d=cv2.minAreaRect(board_xy.astype(np.float32))
            if not all(.012 < width < .075 for width in dimensions):
                continue
            top_center=board_xyz+rotation[:,:2]@np.asarray(center)+normal*h
            observations.append((top_center,normal,h,dimensions,board_xyz,rotation,top,hsv_mask,contour,
                                 float(valid.mean()),board[-1]))
        after=robot.states()
        if np.max(np.abs(np.asarray(after.q)-before.q))>np.deg2rad(.03):
            raise RuntimeError("Robot moved during the read-only observation.")
        if len(observations)<8:
            if image is not None:
                cv2.imwrite(str(directory/"scene.png"),image)
            raise RuntimeError(f"Only {len(observations)} repeatable board and yellow-block observations.")
        world_tcp=matrix(after.tcp_pose)
        world_color=world_tcp@extrinsic
        chosen=observations[-1]
        top_world=np.stack([(world_color@np.r_[item[0],1])[:3] for item in observations])
        top=np.median(top_world,axis=0)
        surface=np.median([item[2] for item in observations])
        plane_world=world_color[:3,:3]@chosen[1]
        world_board=world_color@np.r_[chosen[4],1]
        orientation=world_color[:3,:3]@chosen[5]
        tcp_in_color=np.linalg.inv(extrinsic)[:3,3]
        tcp_uv=cv2.projectPoints(tcp_in_color.reshape(1,3),np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
        overlay=image.copy()
        cv2.polylines(overlay,[chosen[8].astype(np.int32)],True,(255,0,255),2,cv2.LINE_AA)
        center_uv=cv2.projectPoints(chosen[0].reshape(1,3),np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
        cv2.drawMarker(overlay,tuple(np.around(center_uv[0]).astype(int)),(0,0,255),cv2.MARKER_CROSS,18,2)
        cv2.drawMarker(overlay,tuple(np.around(tcp_uv[0]).astype(int)),(255,255,0),cv2.MARKER_CROSS,18,2)
        assert cv2.imwrite(str(directory/"annotated.png"),overlay)
        d={
            "views":len(observations),"tool":tool.name(),"mode":robot.mode().name,
            "world_from_tcp":world_tcp.tolist(),"joint_start_rad":list(after.q),
            "top_center_world_m":top.tolist(),
            "top_position_peak_to_peak_mm":(np.ptp(top_world,axis=0)*1000).tolist(),
            "block_height_m":float(surface),
            "top_size_m":np.median([item[3] for item in observations],axis=0).tolist(),
            "table_normal_world":plane_world.tolist(),
            "table_point_world_m":world_board[:3].tolist(),
            "board_rotation_world":orientation.tolist(),
            "median_valid_depth_fraction":float(np.median([item[9] for item in observations])),
            "table_rms_px":chosen[-1],
        }
        (directory/"scene.json").write_text(json.dumps(d,indent=2)+"\n")
        print(json.dumps(d),flush=True)
    finally:
        camera.close()


if __name__ == "__main__":
    live_capture(Path(sys.argv[1]))
