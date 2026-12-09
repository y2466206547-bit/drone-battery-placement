"""Render the two candidate contact points on the existing oblique images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import camera_model


def mark(folder, point, hand):
    files=(folder/'camera.jsonl').read_text().splitlines()
    sample=json.loads(files[1])
    camera=json.loads((folder/'manifest.json').read_text())['devices']['camera']
    W=from_wxyz(sample['tcp_pose_m_wxyz'])@hand
    local=(np.asarray(point)-W[:3,3]*1000.)@W[:3,:3]
    projected=cv2.projectPoints(local.reshape(1,3),np.zeros(3),np.zeros(3),*camera_model(camera['rgb']))[0][0,0]
    px,py=map(int,np.rint(projected))
    image=cv2.imread(str(folder/sample['rgb_file']))
    cv2.circle(image,(px,py),11,(15,15,15),4,cv2.LINE_AA)
    cv2.circle(image,(px,py),11,(24,236,255),2,cv2.LINE_AA)
    cv2.drawMarker(image,(px,py),(24,236,255),cv2.MARKER_CROSS,13,2,cv2.LINE_AA)
    return image[py-145:py+116,px-145:px+155]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    calibration=args.root/'drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json'
    hand=np.asarray(json.loads(calibration.read_text())['T_camera_to_gripper'])
    data=args.root/'real_robot_data/commissioning'
    report=json.loads((data/'20261208T075253.613042Z/mirror_contact_review.json').read_text())
    images=[
        mark(data/'20261208T071623.130418Z',report['left_measured_world_mm'],hand),
        mark(data/'20261208T072805.417877Z/right',report['right_mirrored_world_mm'],hand),
    ]
    gutter=np.full((images[0].shape[0],8,3),238,np.uint8)
    cv2.imwrite(str(args.output),np.hstack((images[0],gutter,images[1])))


if __name__=='__main__':
    main()
