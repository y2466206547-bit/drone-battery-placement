"""Project measured close-approach obstacles into each current Air 3S view."""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.spatial import cKDTree

from air3s_reset80_lower_flank_photo_20261208 import repeated_photo_cloud
from air3s_regrasp_observation_20261208 import HAND
from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import camera_model

BASE=Path('../real_robot_data/commissioning')
CAPTURES={'left':BASE/'20261208T071623.130418Z','right':BASE/'20261208T072805.417877Z/right',
          'rear':BASE/'20261208T073623.525261Z','initial_rear':BASE/'20261208T071045.149817Z'}
PROBES=np.array([[.163,-.612,.063],[.161,-.673,.069],[.222,-.700,.052],[.181,-.668,.051]])
OUT=Path('/tmp/air3s-reset80-fixture-projection-20261208')


def main():
    OUT.mkdir(exist_ok=True)
    results={}
    for label,folder in CAPTURES.items():
        meta=json.loads((folder/'manifest.json').read_text())['devices']['camera']
        row=json.loads((folder/'camera.jsonl').read_text().splitlines()[1])
        tcp=from_wxyz(row['tcp_pose_m_wxyz'])@HAND
        near=repeated_photo_cloud(folder)
        dist,ids=cKDTree(near).query(PROBES)
        camera=(PROBES-tcp[:3,3])@tcp[:3,:3]
        uv=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),*camera_model(meta['rgb']))[0].reshape(-1,2)
        image=cv2.imread(str(folder/'rgb/002.png'))
        for i,(x,y) in enumerate(np.round(uv).astype(int)):
            cv2.drawMarker(image,(x,y),(30,255,250),cv2.MARKER_CROSS,14,2)
            cv2.putText(image,f'{i+1}  {dist[i]*1000:.1f}mm',(x+5,y-7),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,230,240),2)
        valid=(uv[:,0]>=0.)&(uv[:,0]<image.shape[1])&(uv[:,1]>=0.)&(uv[:,1]<image.shape[0])
        left,top=np.maximum(np.min(uv[valid],axis=0)-100,0).astype(int)
        right,bottom=np.minimum(np.max(uv[valid],axis=0)+100,[image.shape[1],image.shape[0]]).astype(int)
        cv2.imwrite(str(OUT/f'{label}.png'),image[top:bottom,left:right])
        results[label]=dict(distances_to_repeated_depth_mm=(dist*1000.).tolist(),projected_uv=uv.tolist(),
                            closest_measured_points_mm=(near[ids]*1000.).tolist())
    (OUT/'review.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({key:value['distances_to_repeated_depth_mm'] for key,value in results.items()}))

if __name__=='__main__':
    main()
