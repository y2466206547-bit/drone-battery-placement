"""Measure the visible open fingertips and verify the wrist axis after descent."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion, camera_model, rays_for_pixels


def read(p):
    return json.loads(p.read_text())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    commissioning=args.root/'real_robot_data/commissioning'
    folder=commissioning/'20261208T081217.554433Z'
    mark_pairs=[((490,656),(849,659)),((488,667),(860,677)),((482,692),(871,693))]
    meta=read(folder/'manifest.json')['devices']['camera']
    k=camera_model(meta['rgb'])
    cal=args.root/'drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json'
    hand=np.asarray(read(cal)['T_camera_to_gripper'])
    geom=read(commissioning/'20261208T072805.417877Z/lower_flank_review.json')['geometry']
    contact=read(commissioning/'20261208T075253.613042Z/mirror_contact_review.json')
    pair=np.asarray([contact['left_measured_world_mm'],contact['right_mirrored_world_mm']])
    markers=[(NativeDepthRegion(meta,k,(x-4,y-4,9,9)),rays_for_pixels([(x,y)],k)[0])
             for points in mark_pairs for x,y in points]
    result=[]
    for row in map(json.loads,(folder/'camera.jsonl').read_text().splitlines()):
        depth=cv2.imread(str(folder/row['depth_file']),-1)*row['depth_mm_per_unit']
        observed=[]
        for region,ray in markers:
            p=region.points(depth)[0]
            if len(p)<10:
                raise RuntimeError('Insufficient depth at the visible printed-tip landmark')
            value=(ray*np.median(p[:,2]))@hand[:3,:3].T+hand[:3,3]*1000.
            observed.append(value)
        paired=np.asarray(observed).reshape(-1,2,3)
        midpoints=paired[:,:,0].mean(axis=1)
        T=from_wxyz(row['tcp_pose_m_wxyz'])
        axis=T[:3,2]
        local=(pair-T[:3,3]*1000.)@T[:3,:3]
        result.append(dict(visible_hardware_midpoint_x_mm=midpoints.tolist(),
            candidate_midpoint_x_mm=float(local[:,0].mean()),
            contact_midpoint_minus_hardware_x_mm=(local[:,0].mean()-midpoints).tolist(),
            tool_pitch_deg=float(np.rad2deg(np.arctan2(axis[2],np.linalg.norm(axis[:2]))))))
    rec=dict(battery_pitch_deg=geom['body_pitch_deg'],
             observed_tool_pitch_deg=float(np.median([row['tool_pitch_deg'] for row in result])),
             median_candidate_centre_relative_to_tcp_mm=float(np.median([row['candidate_midpoint_x_mm'] for row in result])),
             median_visible_hardware_centre_relative_to_tcp_mm=float(np.median([n for row in result for n in row['visible_hardware_midpoint_x_mm']])),
             median_candidate_relative_to_visible_hardware_mm=float(np.median([n for row in result for n in row['contact_midpoint_minus_hardware_x_mm']])),
             frames=result,scope='Tracks matching visible mounting features on fully open jaws. The actual gripping planes remain unverified.')
    args.output.mkdir(exist_ok=True,parents=True)
    (args.output/'descent_visual_axis_check.json').write_text(json.dumps(rec,indent=2)+'\n')
    img=cv2.imread(str(folder/'rgb/002.png'))
    for c, points in zip(((230,204,30),(10,185,255),(135,230,110)),mark_pairs):
        for point in points:
            cv2.circle(img,point,7,c,2,cv2.LINE_AA)
    cv2.imwrite(str(args.output/'visible_fingertip_landmarks.png'),img)
    print({k:v for k,v in rec.items() if k!='frames'})


if __name__=='__main__':
    main()
