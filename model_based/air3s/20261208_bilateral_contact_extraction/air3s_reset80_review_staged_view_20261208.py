"""Measure the current right lower-face coverage and label the expected contact bands."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from air3s_reset80_staged_camera_path_20261208 import repeated_photo_cloud
from air3s_regrasp_observation_20261208 import HAND
from air3s_reset80_regrasp_corridor_20261208 import evaluate
from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import camera_model

BASE=Path('/tmp/air3s-reset80-current-clearance-20261208')
PROBE=np.array([.163,-.612,.063])


def right_coverage(cloud, geometry):
    body=np.asarray(geometry['current_frame'])
    side=(cloud-body[:3,3])@body[:3,0]
    lower={}
    for a,b in ((156,166),(166,177),(177,191)):
        for lo,hi in ((44,54),(54,62),(62,72)):
            hit=((cloud[:,0]>=a*.001)&(cloud[:,0]<b*.001)&
                 (cloud[:,2]>=lo*.001)&(cloud[:,2]<hi*.001)&(side<-.022)&(side>-.044))
            lower[f'X{a}-{b}_Z{lo}-{hi}']=int(hit.sum())
    return lower


def annotate(folder, output):
    metadata=json.loads((folder/'manifest.json').read_text())['devices']['camera']
    record=json.loads((folder/'camera.jsonl').read_text().splitlines()[1])
    W=from_wxyz(record['tcp_pose_m_wxyz'])@HAND
    probes=np.array([[.166,-.666,.044],[.191,-.666,.044],[.191,-.666,.054],[.166,-.666,.054],PROBE])
    camera=(probes-W[:3,3])@W[:3,:3]
    uv=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),*camera_model(metadata['rgb']))[0]
    points=np.round(uv.reshape(-1,2)).astype(np.int32)
    image=cv2.imread(str(folder/'rgb/002.png'))
    cv2.polylines(image,[points[:4]],True,(20,220,255),2,cv2.LINE_AA)
    cv2.drawMarker(image,tuple(points[-1]),(255,220,30),cv2.MARKER_CROSS,18,2)
    cv2.putText(image,'Lower right contact band',tuple(points[0]+[10,22]),0,.52,(20,220,255),1,cv2.LINE_AA)
    cv2.imwrite(str(output/'contact_band_projection.png'),image)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('capture',type=Path)
    p.add_argument('--screen',action='store_true')
    args=p.parse_args()
    base=json.loads((BASE/'review.json').read_text())
    new=repeated_photo_cloud(args.capture/'right')
    scan=right_coverage(new,base['geometry'])
    old={key:base['right_support_by_band'][key]['points'] for key in scan}
    dist,index=cKDTree(new).query(PROBE)
    report=dict(comparison={key:dict(old=int(old[key]),new=value) for key,value in scan.items()},
                near_left_obstacle_dist_mm=float(dist*1000.),
                near_left_obstacle_closest_mm=(new[index]*1000.).tolist())
    annotate(args.capture/'right',args.capture)
    result=args.capture/'lower_flank_comparison.json'
    result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if args.screen:
        # The wrist moved approximately 57 mm between views. Only add the
        # freshly measured part of the workcell near the battery to the
        # established collision scene, where the open tool is already absent.
        patch = new[np.all((new >= [.134,-.738,.016]) & (new <= [.245,-.549,.122]),axis=1)]
        merged=np.vstack((patch,np.load(BASE/'current_cloud.npy')))
        a=evaluate(merged,base['geometry'])
        report['screen']=dict(candidates=len(a),passing_open=sum(min(v['open_left_mm'],v['open_right_mm'])>=3.2 for v in a),
                              passing_open_and_closure=sum(min(v['open_left_mm'],v['open_right_mm'])>=3.2
                                  and v['closure_external_margin_mm']>=6. for v in a),best=a[:8])
        result.write_text(json.dumps(report,indent=2)+'\n')
        print('New scene screen', {key:value for key,value in report['screen'].items() if key!='best'},flush=True)

if __name__=='__main__':
    main()
