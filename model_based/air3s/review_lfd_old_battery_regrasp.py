"""Compare old-battery demonstration phase transitions using raw timestamps."""
from pathlib import Path
import argparse
import json
from bisect import bisect_left
from collections import Counter

import cv2
import numpy as np
from policy.deployment.hand_eye import from_wxyz

AUDIT=Path('data/deployment_audit/20261206T132900Z_air3s_old47/split.json')
RAW=Path('data/battery_trials/old_extraction')
OUTPUT=Path('/tmp/air3s_lfd_regrasp_review_20261208.json')


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def closest(rows,stamps,t):
    idx=min(bisect_left(stamps,t),len(stamps)-1)
    if idx and abs(stamps[idx-1]-t)<abs(stamps[idx]-t):
        idx-=1
    return rows[idx]


def events_for(path):
    rows=read_rows(path/'events.jsonl')
    phase={row['phase']:row for row in rows if row['event']=='phase'}
    marks={row['checkpoint']:row for row in rows if row['event']=='operator_checkpoint'}
    required=('initial_pull_old','support_release_old','regrasp_old','finish_extract_old','place_release_old')
    if not all(p in phase for p in required):
        return None
    cmd=[row for row in rows if row['event']=='gripper_command' and row.get('phase')=='regrasp_old' and row['action']=='close']
    if not cmd:
        return None
    return dict(press=phase['initial_pull_old']['t_ns'],supported=marks['supported_for_regrasp']['t_ns'],
                open_ready=phase['regrasp_old']['t_ns'],regrasp=cmd[-1]['t_ns'],
                grip=marks['stable_regrasp']['t_ns'],place=marks['supported_at_deposit']['t_ns']),cmd[-1],marks


def displacement(a,b):
    return (b[:3,3]-a[:3,3])*1000.


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--montage-dir', type=Path)
    args=parser.parse_args()
    split=json.loads(AUDIT.read_text())
    episodes=[]
    for episode in split['archive_order']:
        if not isinstance(episode,str):
            raise TypeError(episode)
        path=RAW/episode
        info=events_for(path)
        if info is None:
            continue
        events,command,marks=info
        robot=read_rows(path/'robot.jsonl')
        stamps=[r['t_ns'] for r in robot]
        poses={k:from_wxyz(closest(robot,stamps,t)['tcp_pose_m_wxyz']) for k,t in events.items()}
        axis=poses['press'][:3,2].copy()
        axis[2]=0.
        axis/=np.linalg.norm(axis)
        side=np.cross([0.,0.,1.],axis)
        p_local=np.vstack((axis,side,[0.,0.,1.]))
        items=dict(episode=episode,arm_initial_pull_mm=-float(displacement(poses['press'],poses['supported'])@axis),
                   local_supported_to_regrasp_mm=(p_local@displacement(poses['supported'],poses['regrasp'])).tolist(),
                   local_regrasp_ready_to_close_mm=(p_local@displacement(poses['open_ready'],poses['regrasp'])).tolist(),
                   grasp_request_raw=command['target_raw'],grasp_force_raw=command['force_raw'],
                   grasp_actual_raw=marks['stable_regrasp']['position_raw'],
                   deposit_tcp_world_mm=(poses['place'][:3,3]*1000.).tolist())
        episodes.append(items)
    start=np.array([row['arm_initial_pull_mm'] for row in episodes])
    supported=np.array([row['local_supported_to_regrasp_mm'] for row in episodes])
    ready=np.array([row['local_regrasp_ready_to_close_mm'] for row in episodes])
    deposit=np.array([row['deposit_tcp_world_mm'] for row in episodes])
    report=dict(episodes_count=len(episodes),
                axis_convention='Positive forward toward the aircraft along the horizontal TCP approach, positive vertical up.',
                evaluated_percentiles=[0,10,50,90,100],
                arm_initial_pull_mm=np.percentile(start,[0,10,50,90,100],axis=0).tolist(),
                support_to_second_close_mm=np.percentile(supported,[0,10,50,90,100],axis=0).tolist(),
                regrasp_phase_start_to_second_close_mm=np.percentile(ready,[0,10,50,90,100],axis=0).tolist(),
                deposit_tcp_world_span_mm=np.ptp(deposit,axis=0).tolist(),
                raw_position_counter=dict(Counter(row['grasp_actual_raw'] for row in episodes)),
                request_counter={str(k):v for k,v in Counter((row['grasp_request_raw'],row['grasp_force_raw']) for row in episodes).items()},
                episodes=episodes)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='episodes'},ensure_ascii=False,indent=2))
    if args.montage_dir is None:
        return
    args.montage_dir.mkdir(parents=True, exist_ok=True)
    # Representative trace plus a demonstration near the median approach offsets.
    targets=[RAW/'20261206T081533.537895Z',
             RAW/min(episodes,key=lambda r:np.linalg.norm(np.asarray(r['local_supported_to_regrasp_mm'])-np.median(supported,axis=0)))['episode']]
    for index,path in enumerate(targets):
        events,_,_=events_for(path)
        cameras=read_rows(path/'camera.jsonl')
        stamps=[r['t_ns'] for r in cameras]
        frames=[]
        for label,t in [('before pull',events['press']),('at support',events['supported']),
                        ('open at support',events['supported']+2_500_000_000),
                        ('second grip',events['grip']),('supported at deposit',events['place'])]:
            sample=closest(cameras,stamps,t)
            frame=cv2.resize(cv2.imread(str(path/sample['rgb_file'])),(416,312))
            cv2.putText(frame,label,(12,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(50,250,255),2)
            frames.append(frame)
        cv2.imwrite(str(args.montage_dir/f'air3s_lfd_regrasp_demo_{index}.png'),np.hstack(frames))
        print('example',path.name,flush=True)


if __name__=='__main__':
    main()
