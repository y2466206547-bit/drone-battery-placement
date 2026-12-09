"""Compute the lock contact from two observed latch faces in the current cycle."""
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from air3s_modelbased_bilateral_repeat_plan_20261208 import common_contact,contact_cloud
from air3s_new_station_align_20261208 import HAND_EYE,read,records


def capture_identity(manifest):
    devices=manifest['devices']
    return (devices['camera']['serial'],devices['robot']['serial'],devices['robot']['tool_readback'])


def solve(observations,cycle_start,guide):
    """Use marked pressure faces in synchronized RGB-D and their measured TCP poses."""
    description=read(observations)
    reference=read(cycle_start/'manifest.json')
    start=datetime.fromisoformat(reference['started_utc'])
    identity=capture_identity(reference)
    hand=np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
    axis=np.asarray(guide['guide_forward_world'])
    across=np.cross([0.,0.,1.],axis)
    clouds={}
    provenance={}
    for side in ('left','right'):
        entry=description[side]
        folder=(observations.parent/entry['capture']).resolve()
        manifest=read(folder/'manifest.json')
        if datetime.fromisoformat(manifest['started_utc'])<start or capture_identity(manifest)!=identity:
            raise RuntimeError(f'{side} latch image belongs to an earlier cycle or a different device configuration')
        frames=records(folder)
        if not frames or any(frame['tcp_before']['mode']!='IDLE' or frame['tcp_after']['mode']!='IDLE' for frame in frames):
            raise RuntimeError(f'{side} latch requires a stationary paired RGB-D/TCP view')
        polygon=np.asarray(entry['polygon_uv'],dtype=np.float32)
        profile=manifest['devices']['camera']['rgb']['profile']
        if (polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3 or not np.isfinite(polygon).all()
                or cv2.contourArea(polygon)<=0. or (polygon<0).any()
                or (polygon>=[profile['width'],profile['height']]).any()):
            raise RuntimeError(f'{side} latch polygon is outside the RGB image or has no area')
        clouds[side]=contact_cloud(folder,polygon.tolist(),hand)
        provenance[side]=dict(capture=entry['capture'],polygon_uv=polygon.tolist(),
                              points_by_frame=[len(points) for points in clouds[side]],
                              center_world_mm=np.median(np.concatenate(clouds[side]),axis=0).tolist())
    transverse=[np.median(np.concatenate(clouds[side])@across) for side in ('left','right')]
    if transverse[0]<=transverse[1]:
        raise RuntimeError('Latch observations do not describe the two opposing pressure faces')
    axial_mm,height_mm,overlap_mm=common_contact(clouds['left'],clouds['right'],axis)
    return dict(axial_mm=float(axial_mm),height_mm=float(height_mm),common_contact_radius_mm=float(overlap_mm),
                lateral_center_mm=float(np.mean(transverse)),observations=provenance)
