#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"results/step_22_5_empty_bay_observation_baseline"
mask=np.asarray(Image.open(D/"empty_bay_aperture_prediction_mask.png"),dtype=bool); ys,xs=np.where(mask); x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max()
def line(points):
    p=np.asarray(points); c=p.mean(0); _,_,vh=np.linalg.svd(p-c,full_matrices=False); d=vh[0]; return np.array([d[1],-d[0],-(d[1]*c[0]-d[0]*c[1])])
top=[]; bot=[]; left=[]; right=[]
for x in range(x0,x1+1):
    r=np.flatnonzero(mask[:,x]);
    if len(r): top.append((x,r.min())); bot.append((x,r.max()))
for y in range(y0,y1+1):
    c=np.flatnonzero(mask[y]);
    if len(c): left.append((c.min(),y)); right.append((c.max(),y))
lines=[line(top),line(bot),line(left),line(right)]
def intersect(a,b):
    q=np.cross(a,b); return [round(float(q[0]/q[2]),3),round(float(q[1]/q[2]),3)]
corners=[intersect(lines[0],lines[2]),intersect(lines[0],lines[3]),intersect(lines[1],lines[2]),intersect(lines[1],lines[3])]
out={"stage":7,"step":"22.5","ground_truth_accessed":False,"method":"predicted aperture contour line intersection","boundary_points":{"top":len(top),"bottom":len(bot),"left":len(left),"right":len(right)},"predicted_rim_corners_uv":corners,"boundary":"Contour corners are a 2D proposal; RGB-D 3D evaluation follows separately."}
path=D/"step_22_5_rim_contour_prediction.json"; path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
print(f"STEP_22_5_RIM_CONTOUR: SUCCESS corners={corners}"); print(path)
