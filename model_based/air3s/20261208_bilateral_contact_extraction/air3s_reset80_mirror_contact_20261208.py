"""Reflect the measured Air 3S left shell patch and check existing right views."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion, camera_model


def read(path):
    return json.loads(path.read_text())


def load_capture(folder):
    meta = read(folder/'manifest.json')['devices']['camera']
    rows = [json.loads(line) for line in (folder/'camera.jsonl').read_text().splitlines()]
    return meta, rows


def project(point, pose, intrinsic):
    local = (np.asarray(point)-pose[:3, 3]*1000.)@pose[:3, :3]
    return cv2.projectPoints(np.asarray(local).reshape(-1,3),np.zeros(3),np.zeros(3),*intrinsic)[0].reshape(-1,2)


def coordinate(pixels):
    return tuple(map(int, np.rint(pixels[0])))


def validate_right(folder, hand, point):
    meta,rows=load_capture(folder)
    intrinsic=camera_model(meta['rgb'])
    near=[]
    annotated=None
    for index,row in enumerate(rows):
        pose=from_wxyz(row['tcp_pose_m_wxyz'])@hand
        pixel=coordinate(project(point,pose,intrinsic))
        x,y=pixel
        region=NativeDepthRegion(meta,intrinsic,(x-24,y-24,49,49))
        raw=cv2.imread(str(folder/row['depth_file']),cv2.IMREAD_UNCHANGED)*row['depth_mm_per_unit']
        local=region.points(raw)[0]
        world=local@pose[:3,:3].T+pose[:3,3]*1000.
        if not len(world):
            near.append(dict(nearest_distance_mm=None,points_within_2mm=0))
            continue
        distance, closest = cKDTree(world).query(point)
        count=int(np.sum(np.linalg.norm(world-point,axis=1)<=2.))
        near.append(dict(nearest_distance_mm=float(distance),points_within_2mm=count,
                         nearest_world_mm=world[closest].tolist(),candidate_uv=list(pixel)))
        if index==1:
            annotated=cv2.imread(str(folder/row['rgb_file']))
            pt=coordinate(project(world[closest],pose,intrinsic))
            cv2.circle(annotated,pt,8,(255,190,30),1,cv2.LINE_AA)
            cv2.drawMarker(annotated,pixel,(20,230,255),cv2.MARKER_CROSS,12,2,cv2.LINE_AA)
            annotated=annotated[max(0,y-128):y+128,max(0,x-185):x+185]
    return near,annotated


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    capture=args.root/'real_robot_data/commissioning'
    left=capture/'20261208T071623.130418Z'
    right=capture/'20261208T072805.417877Z'
    nearer=capture/'20261208T074900.279833Z'
    hand_eye=args.root/'drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json'
    hand=np.asarray(read(hand_eye)['T_camera_to_gripper'])
    g=read(right/'lower_flank_review.json')['geometry']
    plane=np.asarray(g['current_frame'])[:3,0]
    centre=np.asarray(g['rear_center_mm'])
    forward=np.asarray(g['guide_forward_unit'])
    frames=read(left/'left_measurement.json')['left_flank_measurements']
    left_xyz=np.array([row['lower']['center_world_mm'] for row in frames])
    signed=(left_xyz-centre)@plane
    right_xyz=left_xyz-2*signed[:,None]*plane
    before=np.median(left_xyz,axis=0)
    after=before-2*((before-centre)@plane)*plane
    normal=np.median([row['lower']['normal_world'] for row in frames],axis=0)
    normal/=np.linalg.norm(normal)
    old, old_image=validate_right(right/'right',hand,after)
    new,new_image=validate_right(nearer/'right',hand,after)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,img in (('mirror_right_observation.png',old_image),('mirror_right_nearer.png',new_image)):
        if img is not None:
            cv2.imwrite(str(args.output/name),img)
    report=dict(left_measured_world_mm=before.tolist(),right_mirrored_world_mm=after.tolist(),
                left_samples_world_mm=left_xyz.tolist(),right_mirrored_samples_world_mm=right_xyz.tolist(),
                axial_distances_from_tail_mm=((left_xyz-centre)@forward).tolist(),
                symmetry_point_world_mm=centre.tolist(),symmetry_normal=plane.tolist(),
                lower_patch_normal_world=normal.tolist(),
                measured_support_in_earlier_right=old,measured_support_in_nearer_right=new,
                scope='Geometric candidate from the measured left shell patch under bilateral symmetry. The low contact patch is sloped, and the tool pad placement and fixture clearance are independent.')
    (args.output/'mirror_contact_review.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
