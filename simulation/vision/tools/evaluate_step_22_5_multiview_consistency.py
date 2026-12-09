#!/usr/bin/env python3
import json, subprocess, tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
dirs=[ROOT/"results/step_22_5_dynamic_perturb_dyminus10_dzplus10",ROOT/"results/step_22_5_dynamic_perturb_dzplus10",ROOT/"results/step_22_5_dynamic_perturb_dyminus10"]
script=ROOT/"tools/run_step_22_5_empty_bay_observation_baseline.py"; rows=[]
with tempfile.TemporaryDirectory() as t:
    for i,d in enumerate(dirs):
        out=Path(t)/str(i)
        subprocess.run(["python3",str(script),"--rgb",str(d/"empty_bay_observation_rgb.png"),"--depth",str(d/"empty_bay_observation_depth_mm.png"),"--output-dir",str(out)],check=True,capture_output=True,text=True)
        p=json.loads((out/"step_22_5_empty_bay_prediction.json").read_text())
        rows.append({"view":d.name,"rim_center_uv":p["prediction"]["entrance_rim_center_uv"],"bbox":p["prediction"]["bbox_xyxy"],"depth_m":p["prediction"]["median_depth_m"],"ground_truth_accessed":p["ground_truth_accessed"]})
centers=np.asarray([r["rim_center_uv"] for r in rows],float); spread=float(np.max(np.linalg.norm(centers-centers.mean(0),axis=1)))
stats={"center_mean_uv":centers.mean(0).round(3).tolist(),"max_center_spread_px":round(spread,4),"depth_range_m":[float(min(r["depth_m"] for r in rows)),float(max(r["depth_m"] for r in rows))]}
out={"stage":7,"step":"22.5","method":"four-view no-GT RGB-D consistency","views":rows,"statistics":stats,"boundary":"Cross-view pixel consistency is not yet metric 3D fusion because camera poses are not jointly optimized."}
path=ROOT/"results/step_22_5_multiview_consistency.json"; path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
print(f"STEP_22_5_MULTIVIEW: SUCCESS views={len(rows)} max_center_spread_px={spread:.3f}"); print(path)
