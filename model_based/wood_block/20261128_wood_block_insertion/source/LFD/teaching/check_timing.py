"""Review host-clock coverage and nearest sensor samples in a recorded episode."""

import argparse
import json
import sys
from bisect import bisect_left
from math import ceil
from pathlib import Path
from statistics import median


STREAMS = ("robot", "gripper", "camera")


def read_stream(episode, name, manifest):
    with (episode / f"{name}.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if not rows or len(rows) != manifest["sample_counts"][name]:
        raise ValueError(f"{name}: empty stream or sample count differs from manifest")

    stamps = [row["t_ns"] for row in rows]
    start, end = manifest["start_monotonic_ns"], manifest["end_monotonic_ns"]
    if not all(type(stamp) is int and start <= stamp <= end for stamp in stamps):
        raise ValueError(f"{name}: invalid host timestamp or timestamp outside episode")
    if any(right <= left for left, right in zip(stamps, stamps[1:])):
        raise ValueError(f"{name}: host timestamps must strictly increase")
    return rows, stamps


def milliseconds(ns):
    return round(ns / 1_000_000, 3)


def describe_gaps(stamps):
    gaps = [right - left for left, right in zip(stamps, stamps[1:])]
    return {
        "sample_count": len(stamps),
        "median_interval_ms": milliseconds(median(gaps)) if gaps else None,
        "max_interval_ms": milliseconds(max(gaps)) if gaps else None,
    }


def match_camera_times(camera_times, stamps):
    absolute_offsets = []
    outside = 0
    for frame_time in camera_times:
        if not stamps[0] <= frame_time <= stamps[-1]:
            outside += 1
            continue
        right = bisect_left(stamps, frame_time)
        nearest = min(stamps[max(0, right - 1):right + 1], key=lambda sample: abs(sample - frame_time))
        absolute_offsets.append(abs(nearest - frame_time))

    absolute_offsets.sort()
    matched = len(absolute_offsets)
    return {
        "frames_matched_within_stream_coverage": matched,
        "frames_outside_stream_coverage": outside,
        "median_absolute_host_offset_ms": milliseconds(median(absolute_offsets)) if matched else None,
        "p95_absolute_host_offset_ms": milliseconds(absolute_offsets[ceil(0.95 * matched) - 1]) if matched else None,
        "max_absolute_host_offset_ms": milliseconds(absolute_offsets[-1]) if matched else None,
    }


def review(episode):
    manifest = json.loads((episode / "manifest.json").read_text(encoding="utf-8"))
    streams = {name: read_stream(episode, name, manifest) for name in STREAMS}
    start = max(stamps[0] for _, stamps in streams.values())
    end = min(stamps[-1] for _, stamps in streams.values())
    camera_rows, camera_times = streams["camera"]

    missing_indices = {}
    for channel in ("rgb", "depth"):
        indices = [row[f"{channel}_frame_index"] for row in camera_rows]
        increments = [right - left for left, right in zip(indices, indices[1:])]
        if any(increment <= 0 for increment in increments):
            raise ValueError(f"{channel}: frame indices must strictly increase")
        missing_indices[channel] = sum(increment - 1 for increment in increments)

    return {
        "episode": episode.name,
        "data_role": manifest.get("data_role"),
        "status": manifest["status"],
        "simulated": manifest["simulated"],
        "shared_host_time_window_ms": milliseconds(max(0, end - start)),
        "camera_pairs_within_shared_host_window": sum(start <= stamp <= end for stamp in camera_times),
        "camera_missing_frame_indices": missing_indices,
        "streams": {name: describe_gaps(stamps) for name, (_, stamps) in streams.items()},
        "nearest_to_camera_by_host_timestamp": {
            name: match_camera_times(camera_times, streams[name][1]) for name in ("robot", "gripper")
        },
        "scope": "Host receive and poll-midpoint timestamps only. Actual acquisition latency is unmeasured.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="episode directory containing manifest and three JSONL streams")
    parser.add_argument("--output", type=Path, help="optional new JSON report file")
    args = parser.parse_args()
    try:
        report = json.dumps(review(args.episode), ensure_ascii=False, indent=2) + "\n"
        if args.output is None:
            print(report, end="")
        else:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(report)
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"Timing review: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
