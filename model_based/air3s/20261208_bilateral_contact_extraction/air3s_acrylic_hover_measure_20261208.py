"""Refresh the board height from stationary, close acrylic edge depth."""
import argparse
import json
from pathlib import Path

import numpy as np

from air3s_deposit_board_geometry_20261208 import clipped_cloud, records
from air3s_place_upright_on_acrylic_20261208 import GRIP, HAND_EYE, read
from policy.deployment.hand_eye import from_wxyz, inverse


def measure(original, current):
    rows = records(current)
    tcp = rows[1]['tcp_pose_m_wxyz']
    body = from_wxyz(tcp) @ inverse(np.asarray(read(GRIP)['T_battery_tcp_confirmed']))
    tip = (body @ np.array([0., 0., .11835, 1.]))[:3] * 1000.
    hand = np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
    near_edge = []
    for row in rows:
        points, uv, _, _ = clipped_cloud(current, row, hand, (194, 278, 105, 58))
        in_patch = ((uv[:, 0] >= 198) & (uv[:, 0] <= 272) & (uv[:, 1] >= 290) & (uv[:, 1] <= 332))
        in_height = (points[:, 2] > -13) & (points[:, 2] < -5)
        near_edge.append(points[in_patch & in_height])
    observed = np.vstack(near_edge)
    if len(observed) < 100:
        raise RuntimeError('Current acrylic edge lacks usable depth')
    height = float(np.median(observed[:, 2]))
    estimate = read(original/'board_target.json')
    estimate.update(target_board_xyz_mm=[float(tip[0]), float(tip[1]), height],
                    geometry_reference=str(original), new_nearby_depth_samples=len(observed),
                    estimated_hover_gap_mm=float(tip[2]-height),
                    stationary_depth_quantiles_mm=np.quantile(observed[:, 2], [.1, .5, .9]).tolist())
    (current/'board_target.json').write_text(json.dumps(estimate, indent=2)+'\n')
    (current/'result.json').write_text(json.dumps(dict(tcp=tcp))+'\n')
    print('BOARD_ESTIMATE', estimate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('current', type=Path)
    args = parser.parse_args()
    measure(args.original, args.current)
