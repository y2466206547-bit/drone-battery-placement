"""Compare the supported shell centre with the TCP axis on paired rear RGB-D."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion, camera_model, plane_summary, rays_for_pixels

DEFAULT_HAND_EYE = (Path(__file__).resolve().parents[3] / "drone-battery-placement/hand-eye-calibration/captures"
                    / "flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json")
MARKS = (
    ((341, 398, 66, 46), (((332, 414), (421, 414)), ((333, 427), (421, 427)), ((334, 437), (421, 437)))),
    ((607, 708, 139, 75), (((582, 712), (779, 712)), ((583, 726), (778, 726)), ((584, 740), (777, 740)))),
)


def measure(folder, roi, edges, hand):
    metadata = json.loads((folder/'manifest.json').read_text())['devices']['camera']
    intrinsics = camera_model(metadata['rgb'])
    region = NativeDepthRegion(metadata, intrinsics, roi)
    rgb = cv2.imread(str(folder/'rgb/002.png'))
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    measurements = []
    for row in map(json.loads, (folder/'camera.jsonl').read_text().splitlines()):
        image = cv2.cvtColor(cv2.imread(str(folder/row['rgb_file'])), cv2.COLOR_BGR2GRAY)
        tracked, flags, _ = cv2.calcOpticalFlowPyrLK(
            gray, image, np.asarray(edges, dtype=np.float32).reshape(-1, 1, 2), None, winSize=(25, 25), maxLevel=2)
        if not flags.all() or np.max(np.linalg.norm(tracked[:, 0]-np.asarray(edges).reshape(-1, 2), axis=1)) > 2.:
            raise RuntimeError('Tail edge positions have changed')
        depth = cv2.imread(str(folder/row['depth_file']), cv2.IMREAD_UNCHANGED)*row['depth_mm_per_unit']
        plane = plane_summary(region.points(depth)[0])
        if not plane or plane['fraction_within_3mm'] < .67:
            raise RuntimeError('Tail plane lacks depth support')
        rays = rays_for_pixels(tracked[:, 0], intrinsics)
        n = np.asarray(plane['normal_color'])
        camera = rays * (plane['optical_axis_z_mm'] * n[2] / (rays@n))[:, None]
        tcp = camera@hand[:3, :3].T + 1000. * hand[:3, 3]
        pair_widths = np.linalg.norm(tcp[1::2]-tcp[::2],axis=1)
        if not np.all((pair_widths>=43.) & (pair_widths<=53.)):
            raise RuntimeError(f'Incoherent measured tail widths {pair_widths}')
        centres = tcp.reshape(3, 2, 3).mean(axis=1)
        tf = from_wxyz(row['tcp_pose_m_wxyz'])
        world = centres@tf[:3, :3].T + 1000.*tf[:3, 3]
        measurements.append(dict(tool_lateral_mm=centres[:, 0].tolist(), world_center_mm=world.tolist(),
                                 tail_width_mm=pair_widths.tolist(), plane_inlier_fraction=plane['fraction_within_3mm']))
    for pair in edges:
        a,b=pair
        cv2.line(rgb,a,b,(5,220,235),1,cv2.LINE_AA)
        cv2.circle(rgb,a,4,(30,210,55),-1,cv2.LINE_AA)
        cv2.circle(rgb,b,4,(30,210,55),-1,cv2.LINE_AA)
    (x,y,w,h)=roi
    cv2.rectangle(rgb,(x,y),(x+w,y+h),(235,105,70),1)
    return measurements, rgb


def transferred_marks(before, after):
    images = [cv2.imread(str(folder/'rgb/002.png'), cv2.IMREAD_GRAYSCALE) for folder in (before, after)]
    roi, edges = MARKS[1]
    pixels = np.asarray(edges, dtype=np.float32).reshape(-1, 1, 2)
    tracked, good, _ = cv2.calcOpticalFlowPyrLK(*images, pixels, None, winSize=(31, 31), maxLevel=2)
    back, reverse_good, _ = cv2.calcOpticalFlowPyrLK(*images[::-1], tracked, None, winSize=(31, 31), maxLevel=2)
    if not good.all() or not reverse_good.all() or np.max(np.linalg.norm(back[:, 0]-pixels[:, 0], axis=1)) > .8:
        raise RuntimeError('Could not reliably track the same six battery tail points through the small lateral trim')
    d = np.median((tracked-pixels)[:, 0], axis=0).round().astype(int)
    x, y, w, h = roi
    return (x+int(d[0]), y+int(d[1]), w, h), np.round(tracked.reshape(3, 2, 2)).astype(int).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--local-trim', action='store_true')
    parser.add_argument('--hand-eye', type=Path, default=DEFAULT_HAND_EYE)
    args = parser.parse_args()
    before_marks = MARKS[1 if args.local_trim else 0]
    after_marks = transferred_marks(args.before, args.after) if args.local_trim else MARKS[1]
    hand = np.asarray(json.loads(args.hand_eye.read_text())['T_camera_to_gripper'])
    before, before_view = measure(args.before, *before_marks, hand)
    after, after_view = measure(args.after, *after_marks, hand)
    value = lambda samples: float(np.median([v for row in samples for v in row['tool_lateral_mm']]))
    before_med, after_med = value(before), value(after)
    result = dict(before=before, after=after, before_lateral_tail_to_tcp_mm=before_med,
                  after_lateral_tail_to_tcp_mm=after_med,
                  improvement_in_absolute_lateral_mm=abs(before_med)-abs(after_med),
                  notes='Tail edge midpoints relative to the configured TCP x=0. This does not measure the active pad midline at closing height.')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'near_center_review.json').write_text(json.dumps(result,indent=2)+'\n')
    cv2.imwrite(str(args.output/'center_before.png'),before_view)
    cv2.imwrite(str(args.output/'center_after.png'),after_view)
    print(json.dumps({k:v for k,v in result.items() if k not in ('before','after')},indent=2))


if __name__ == '__main__':
    main()
