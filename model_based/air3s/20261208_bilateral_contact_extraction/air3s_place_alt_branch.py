from air3s_place_upright_on_acrylic_20261208 import *
from scipy.linalg import null_space
f=Path('/tmp/air3s-held-board-centered-scan-20261208/20261208T092010.276521Z'); a=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True);r=a.robot;m=Model(r);q0=np.asarray(r.states().q)
start=robot_sample(r,Mode.IDLE)['tcp_pose_m_wxyz'];W=from_wxyz(start); T=inverse(np.array(read(GRIP)['T_battery_tcp_confirmed']));lims=np.array(r.info().q_min),np.array(r.info().q_max);geom=load_geometry(RESOURCE)[0]
shortlist=read(Path('/tmp/air3s-placement-wide-yaw-probe.json')); rows=[]
for x,y in [(102,-385),(96,-388),(102,-395),(92,-373),(110,-375),(100,-406),(100,-417)]:
 E=start.copy(); E[:2]=np.array([x,y])*.001-((W@T@np.array([0,0,.11835,1]))[:3]-W[:3,3])[:2]; H=E.copy();E[2]=.0645
 for index in (0,1,2,10,11):
  q=np.array(shortlist[index][-1]);q[-1]+=np.deg2rad(shortlist[index][5]);good,current=m.reachable(E.tolist(),q.tolist(),False)
  if not good: continue
  q=np.array(current); track=[]
  for z in sample_path(E,H):
   yes,next_q=m.reachable(z.tolist(),q.tolist(),False)
   if not yes or max(abs(np.array(next_q)-q))>np.deg2rad(5.):break
   q=np.array(next_q);v,k=jacobian_metrics(q,geom); j=np.rad2deg(np.min(np.minimum(q-lims[0],lims[1]-q)))
   track.append([z.tolist(),q.tolist(),[v,k,j]])
  if not track: continue
  u=np.asarray([v[2] for v in track]); metrics=[u[:,0].min(),u[:,1].max(),u[:,2].min()]; delta=float(np.rad2deg(max(abs(q-q0))));rows.append(dict(target=[x,y],path=track,quality=metrics,shift=delta));
for row in sorted(rows,key=lambda row:(row['path'][-1][0][2]>.229,min(row['quality'][0]/.082,row['quality'][2]/5.)),reverse=True)[:14]:print(row['target'],np.round(row['quality'],3),row['shift'], row['path'][-1][0][2], np.rad2deg(row['path'][-1][1]).round(1));
Path('/tmp/air3s-placement-alt-branch.json').write_text(json.dumps(rows,indent=2)+'\n')
