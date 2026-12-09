#!/usr/bin/env python3
import json
from pathlib import Path
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/"results/step_22_5_empty_bay_observation_baseline"; S=ROOT/"results/step_22_4_rear_empty_bay_observation"
p=json.loads((D/"step_22_5_depth_edge_candidates.json").read_text())
im=Image.open(S/"empty_bay_observation_rgb.png").convert("RGB")
draw=ImageDraw.Draw(im)
for side,u,v,g in p["all_candidates"]:
    draw.point((u,v),fill=(255,0,0) if g>=p["gradient_threshold"] else (0,255,255))
out=D/"step_22_5_depth_edge_candidates_overlay.png"
im.save(out)
print(out)
