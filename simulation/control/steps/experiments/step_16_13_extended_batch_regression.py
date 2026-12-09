#!/usr/bin/env python3
"""Run batch perturbation regressions for the drone battery swap demo.

The script launches ``pick_place_ik.py`` once per configured case, parses the
machine-readable ``RESULT_METRICS`` line added in step 16.9, and writes a CSV
plus a compact Markdown summary table for reporting.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
PICK_PLACE_SCRIPT = PROJECT_DIR / "pick_place_ik.py"
DEFAULT_ISAAC_PYTHON = Path("/home/roboticlab/isaacsim/python.sh")
DEFAULT_RESULTS_DIR = PROJECT_DIR / "results"
DEFAULT_OUTPUT_PREFIX = "step_16_batch"
CSV_FIELDNAMES = [
    "case",
    "note",
    "return_code",
    "result",
    "old_xy_error_mm",
    "new_xy_error_mm",
    "old_angle_deg",
    "new_angle_deg",
    "max_lateral_force_n",
    "max_old_extraction_lateral_force_n",
    "max_gripper_bay_force_n",
    "min_old_clearance_mm",
    "min_new_clearance_mm",
    "max_axial_force_n",
    "log_path",
]


@dataclass(frozen=True)
class RegressionCase:
    name: str
    args: tuple[str, ...]
    note: str


SMOKE_CASES = (
    RegressionCase("nominal", (), "名义工况"),
    RegressionCase(
        "new_xy_1_-1_yaw_0p5",
        ("--new-battery-xy-mm", "1.0", "-1.0", "--new-battery-yaw-deg", "0.5"),
        "新电池初始位置和 yaw 小扰动",
    ),
    RegressionCase(
        "old_xy_1_0p5_yaw_0p3",
        ("--old-battery-xy-mm", "1.0", "0.5", "--old-battery-yaw-deg", "0.3"),
        "旧电池仓内初始位置和 yaw 小扰动",
    ),
)


EXTENDED_CASES = SMOKE_CASES + (
    RegressionCase(
        "new_xy_-1_1_yaw_-0p5",
        ("--new-battery-xy-mm", "-1.0", "1.0", "--new-battery-yaw-deg", "-0.5"),
        "新电池反向初始扰动",
    ),
    RegressionCase(
        "mass_0p65",
        ("--battery-mass", "0.65"),
        "电池质量提高到 0.65 kg",
    ),
    RegressionCase(
        "friction_0p8",
        ("--friction-scale", "0.8"),
        "摩擦系数降低到 0.8 倍",
    ),
)


def parse_key_values(line: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for token in line.strip().split()[1:]:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        result[key] = value
    return result


def parse_run_output(output: str) -> tuple[str, dict[str, str]]:
    result = "UNKNOWN"
    metrics: dict[str, str] = {}
    for line in output.splitlines():
        if line.startswith("RESULT_METRICS "):
            metrics = parse_key_values(line)
        elif line.startswith("RESULT: "):
            result = line.removeprefix("RESULT: ").strip()
    return result, metrics


def case_set(name: str) -> tuple[RegressionCase, ...]:
    if name == "smoke":
        return SMOKE_CASES
    if name == "extended":
        return EXTENDED_CASES
    raise ValueError(f"Unknown case set: {name}")


def run_case(
    case: RegressionCase,
    isaac_python: Path,
    max_steps: int,
    timeout: int,
    log_dir: Path,
) -> dict[str, str]:
    command = [
        str(isaac_python),
        str(PICK_PLACE_SCRIPT),
        "--headless",
        "--max-steps",
        str(max_steps),
        "--step-delay",
        "0.0",
        *case.args,
    ]
    completed = subprocess.run(
        command,
        cwd=str(PROJECT_DIR),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    log_path = log_dir / f"{case.name}.log"
    log_path.write_text(completed.stdout, encoding="utf-8", errors="replace")
    result, metrics = parse_run_output(completed.stdout)
    row = {
        "case": case.name,
        "note": case.note,
        "return_code": str(completed.returncode),
        "result": result,
        "log_path": str(log_path.relative_to(PROJECT_DIR)),
        **metrics,
    }
    for field in CSV_FIELDNAMES:
        row.setdefault(field, "")
    return row


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, str]], case_set_name: str) -> None:
    lines = [
        f"# Step 16 perturbation regression ({case_set_name})",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "| case | result | old xy mm | new xy mm | lateral N | old extract N | gripper-bay N | min new clearance mm | axial peak N | note |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        values = {field: row.get(field, "") for field in CSV_FIELDNAMES}
        lines.append(
            "| {case} | {result} | {old_xy_error_mm} | {new_xy_error_mm} | "
            "{max_lateral_force_n} | {max_old_extraction_lateral_force_n} | "
            "{max_gripper_bay_force_n} | {min_new_clearance_mm} | "
            "{max_axial_force_n} | {note} |".format_map(values)
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-set", choices=("smoke", "extended"), default="smoke")
    parser.add_argument("--max-steps", type=int, default=8500)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--isaac-python", type=Path, default=DEFAULT_ISAAC_PYTHON)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--tag", default=None, help="Optional output filename tag")
    args = parser.parse_args()

    if not args.isaac_python.exists():
        print(f"Isaac Python launcher not found: {args.isaac_python}", file=sys.stderr)
        return 2
    if not PICK_PLACE_SCRIPT.exists():
        print(f"Main script not found: {PICK_PLACE_SCRIPT}", file=sys.stderr)
        return 2

    cases = case_set(args.case_set)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = args.results_dir / f"{DEFAULT_OUTPUT_PREFIX}_{args.case_set}_{tag}.csv"
    md_path = args.results_dir / f"{DEFAULT_OUTPUT_PREFIX}_{args.case_set}_{tag}.md"
    log_dir = args.results_dir / f"{DEFAULT_OUTPUT_PREFIX}_{args.case_set}_{tag}_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] running {case.name}: {case.note}", flush=True)
        row = run_case(case, args.isaac_python, args.max_steps, args.timeout, log_dir)
        rows.append(row)
        print(
            f"  result={row.get('result')} "
            f"new_xy={row.get('new_xy_error_mm', '')} mm "
            f"axial={row.get('max_axial_force_n', '')} N",
            flush=True,
        )

    write_csv(csv_path, rows)
    write_markdown(md_path, rows, args.case_set)
    print(f"CSV: {csv_path}")
    print(f"Markdown: {md_path}")
    print(f"Logs: {log_dir}")
    failed = [row for row in rows if not row.get("result", "").startswith("SUCCESS")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
