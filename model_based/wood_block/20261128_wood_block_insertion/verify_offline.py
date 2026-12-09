"""Verify archived inputs and replay the three final visual measurements offline."""

import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

archive = Path(__file__).resolve().parent
project = Path(sys.argv[1]).resolve()
manifest = json.loads((archive/'manifest.json').read_text())
for name, expected in manifest['files'].items():
    data = (archive/name).read_bytes()
    if len(data) != expected['bytes'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
        raise ValueError(f'Snapshot hash mismatch: {name}')
result_index = project/manifest['results']['project_path']
if hashlib.sha256(result_index.read_bytes()).hexdigest() != manifest['results']['sha256']:
    raise ValueError('The linked commissioning result index differs from the archived hash.')

results = json.loads(result_index.read_text())
for name, expected in results['files_sha256'].items():
    if hashlib.sha256((result_index.parent/name).read_bytes()).hexdigest() != expected:
        raise ValueError(f'Commissioning evidence hash mismatch: {name}')

source = archive/'source'
sys.path[:0] = [str(path) for path in (source/'scripts', source/'LFD', source/'tools',
                                       source/'drone-battery-placement/hand-eye-calibration')]
os.chdir(source/'LFD')
from flexiv_wood_slot_record_n28 import calculate, last_valid_capture, slot_clearance
from slot_multiview_align_n28 import View, assess, verify_scene
from slot_rim_alignment_n28 import RimRegistration

for run in manifest['historical_runs']:
    raw = archive/run['inputs']
    geometry = json.loads((raw/'plan_geometry.json').read_text())
    _, waypoints = calculate(geometry)
    if len(waypoints) != 7 or any(len(tcp) != 7 or not np.isfinite(tcp).all() for tcp in waypoints.values()):
        raise ValueError(f'Invalid planned waypoints in {raw.name}')
    verify_scene(raw, cv2.imread(str(raw/'hd.png')))

raw = archive/manifest['historical_runs'][-1]['inputs']
geometry = json.loads((raw/'plan_geometry.json').read_text())
geometry['aperture_reference'] = json.loads((raw/'aperture-reference.json').read_text())
# The last logged pose before closure approximates the controller read used at the instant of closure.
geometry['grasp_tcp_m'] = json.loads((raw/'pre-close-1-3.json').read_text())['tcp'][:3]
survey, survey_image = last_valid_capture(raw,'slot-survey')
rim = RimRegistration(View(geometry,survey['tcp'],survey['intrinsics']),survey_image,geometry['aperture_reference'])
fields = ('left_right_clearance_m', 'lateral_center_error_m', 'yaw_deg', 'minimum_margin_m')
maximum_differences = dict.fromkeys(fields, 0.)
measurements = []
for index in range(1,4):
    name = f'slot-verified-1-{index}'
    record = json.loads((result_index.parent/f'{name}.json').read_text())
    view = View(geometry,record['tcp'],record['intrinsics'])
    image = cv2.imread(str(raw/f'{name}-raw.png'))
    actual,_ = assess(geometry,view,image,rim_registration=rim)
    for field in fields:
        delta = float(np.max(np.abs(np.asarray(actual[field])-record['measurement'][field])))
        maximum_differences[field] = max(maximum_differences[field], delta)
    measurements.append(actual)
slot_clearance(measurements)
print('Largest difference from the live records', json.dumps(maximum_differences))
print(f'PASS: {len(manifest["files"])} file hashes, 2 initial plans, 3 recorded alignment frames and {len(results["files_sha256"])} linked evidence hashes.')
