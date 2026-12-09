#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"results/step_22_5_empty_bay_observation_baseline"
data=json.loads((D/"step_22_5_depth_edge_candidates.json").read_text())
selected=data["selected_candidates"]
lines={}
for name in ("top","bottom","left","right"):
    pts=np.asarray([[r[1],r[2]] for r in selected if r[0]==name],float)
    if len(pts)<2: continue
    c=pts.mean(0); _,_,vh=np.linalg.svd(pts-c,full_matrices=False); d=vh[0]; lines[name]=[float(d[1]),float(-d[0]),float(-(d[1]*c[0]-d[0]*c[1]))]
def cross(a,b):
    q=np.cross(a,b); return [round(float(q[0]/q[2]),3),round(float(q[1]/q[2]),3)]
corners=[]
if len(lines)==4:
    corners=[cross(lines["top"],lines["left"]),cross(lines["top"],lines["right"]),cross(lines["bottom"],lines["left"]),cross(lines["bottom"],lines["right"])]
out={"stage":7,"step":"22.5","ground_truth_accessed":False,"method":"depth-gradient grouped edge line fit","line_point_counts":{k:sum(r[0]==k for r in selected) for k in ("top","bottom","left","right")},"lines":lines,"predicted_rim_corners_uv":corners,"boundary":"Depth-gradient line intersections are a corner proposal; RGB-D 3D evaluation remains separate."}
path=D/"step_22_5_depth_edge_line_fit.json"; path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
print(f"STEP_22_5_DEPTH_EDGE_LINES: SUCCESS corners={corners}"); print(path)
