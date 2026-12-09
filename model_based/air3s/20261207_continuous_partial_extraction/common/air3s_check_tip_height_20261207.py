import json
from pathlib import Path

import cv2
import numpy as np

from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion, camera_model, plane_summary, rays_for_pixels


ROOT=Path('..')
CV=Path('/tmp/air3s-opposite-latch-HD-20261204/20261207T113445.412767Z')
OLD=ROOT/'real_robot_data/commissioning/20261204T054518.556667Z'
HAND=ROOT/'drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json'
REFERENCE=ROOT/'results/air3s_latch_alignment_reference_20261204.json'


def read(path):
    return json.loads(path.read_bytes())


def sample(folder,power_uv,power_patch,tip_uvs,tip_radius):
    hand=np.asarray(read(HAND)['T_camera_to_gripper'])
    camera=read(folder/'manifest.json')['devices']['camera']
    model=camera_model(camera['rgb'])
    tail_region=NativeDepthRegion(camera,model,power_patch)
    ray=rays_for_pixels([power_uv],model)[0]
    tips=[NativeDepthRegion(camera,model,(u-tip_radius,v-tip_radius,1+2*tip_radius,1+2*tip_radius))
          for u,v in tip_uvs]
    result=[]
    for row in map(json.loads,(folder/'camera.jsonl').read_text().splitlines()):
        raw=cv2.imread(str(folder/row['depth_file']),cv2.IMREAD_UNCHANGED)*row['depth_mm_per_unit']
        tail_points=tail_region.points(raw)[0]
        plane=plane_summary(tail_points)
        if not plane or plane['fraction_within_3mm'] < .70 or plane['optical_axis_z_mm'] is None:
            raise RuntimeError('Tail face is unreliable')
        normal=np.array(plane['normal_color'])
        pole=ray*(plane['optical_axis_z_mm']*normal[2])/(normal@ray)
        if abs(pole[2]-np.median(tail_points[:,2])) > 6:
            raise RuntimeError('Tail plane does not match the observed surface depth')
        world=from_wxyz(row['tcp_pose_m_wxyz'])
        cam=world@hand
        tip_color=[]
        for tip in tips:
            pp=tip.points(raw)[0]
            pp=pp[(pp[:,2]>105.) & (pp[:,2]<176.)]
            if len(pp)<8:
                raise RuntimeError('Insufficient visible tip samples')
            tip_color.append(np.median(pp,axis=0))
        points=np.r_[pole.reshape(1,3),tip_color]
        pts_world=(cam[:3,:3]@points.T).T+1000.*cam[:3,3]
        pts_tcp=(hand[:3,:3]@points.T).T+1000.*hand[:3,3]
        result.append({
          'frame':row['rgb_file'],'tail_power_and_tip_world_mm':pts_world.tolist(),
          'tail_power_and_tip_tcp_mm':pts_tcp.tolist(),
          'tcp_z_world_mm':1000.*world[2,3],
          'tcp_axis_pitch_deg':float(np.rad2deg(np.arcsin(world[2,2]))),
          'tcp_axis_yaw_deg':float(np.rad2deg(np.arctan2(world[1,2],world[0,2]))),
          'tool_rotation_in_world':world[:3,:3].tolist(),
        })
    return result


def main():
    now=sample(CV,(635,670),(598,648,116,54),((495,656),(858,658)),10)
    old=sample(OLD,(319,426),(311,407,48,34),((281,376),(394,378)),5)
    last=np.median([r['tail_power_and_tip_world_mm'] for r in old],axis=0)
    current=np.median([r['tail_power_and_tip_world_mm'] for r in now],axis=0)
    catalog=read(REFERENCE)
    historical_stroke=np.asarray(catalog['tip_median_motion_tcp_mm'])
    current_rotation=np.array(now[1]['tool_rotation_in_world'])
    estimated_closed=current[1:]+(current_rotation@historical_stroke.T).T
    desired_height=current[0,2]+(last[1:,2]-last[0,2])
    result={
      'status':'indirect_height_check_requires_side_view',
      'capture_ids':[CV.name,OLD.name],
      'current_frames':now,
      'historical_frames':old,
      'current_world_height_open_tips_mm':current[1:,2].tolist(),
      'current_tail_power_world_height_mm':float(current[0,2]),
      'past_tail_power_world_height_mm':float(last[0,2]),
      'past_closed_tips_world_height_mm':last[1:,2].tolist(),
      'projected_closed_tip_height_mm':estimated_closed[:,2].tolist(),
      'past_relative_tip_height_mapped_to_current_mm':desired_height.tolist(),
      'vertical_error_current_tip_minus_reference_mm':(estimated_closed[:,2]-desired_height).tolist(),
      'limitations':'Visible metal-area RGB-D patches and past average stroke. Direct current latch contact heights are not observable from the rear.',
    }
    Path('/tmp/air3s_tip_height_check_20261207.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if not k.endswith('_frames')},indent=2))


if __name__=='__main__':
    main()
