#!/usr/bin/env python3
"""Record the local Step-30.1 learning-environment feasibility facts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import re
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def source_number(text: str, name: str) -> float:
    match = re.search(rf"^{re.escape(name)}\s*=\s*([-+0-9.eE_/ ]+)$", text, re.MULTILINE)
    if match is None:
        raise RuntimeError(f"Cannot locate numeric source constant: {name}")
    expression = match.group(1).strip()
    if expression == "1.0 / 60.0":
        return 1.0 / 60.0
    return float(expression)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/step_30_1_environment_audit.json",
    )
    args = parser.parse_args()

    modules = {
        name: module_available(name)
        for name in (
            "torch",
            "gymnasium",
            "numpy",
            "scipy",
            "stable_baselines3",
            "skrl",
            "rl_games",
            "isaaclab",
            "warp",
        )
    }
    torch_record: dict[str, object] = {
        "available": modules["torch"],
        "version": None,
        "cuda_build": None,
        "cuda_available_in_current_managed_shell": False,
        "visible_device_count": 0,
    }
    if modules["torch"]:
        import torch

        torch_record.update(
            {
                "version": torch.__version__,
                "cuda_build": torch.version.cuda,
                "cuda_available_in_current_managed_shell": torch.cuda.is_available(),
                "visible_device_count": torch.cuda.device_count(),
            }
        )

    controller_path = ROOT / "pick_place_ik.py"
    controller_text = controller_path.read_text(encoding="utf-8")
    controller_constants = {
        name: source_number(controller_text, name)
        for name in (
            "PRE_ENTRY_STANDOFF",
            "BATTERY_BAY_CLEARANCE",
            "BATTERY_SEATED_Z_TOLERANCE",
            "BATTERY_SEATED_XY_TOLERANCE",
            "AXIAL_FORCE_TARGET",
            "AXIAL_FORCE_MAX_SAFE",
            "HORIZONTAL_INSERT_FREE_ADVANCE_STEP",
            "HORIZONTAL_INSERT_LATERAL_MAX_STEP",
            "AXIAL_ADMITTANCE_DAMPING",
            "AXIAL_ADMITTANCE_DT",
        )
    }

    validation_path = ROOT / "results/step_29_unified_ablation_validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    supported_elapsed = [
        float(row["elapsed_s"])
        for row in validation["runs"]
        if row["condition_class"] == "supported_joint"
    ]

    mouth_gaps: list[float] = []
    pattern = re.compile(r"mouth_gap=([-+0-9.]+) mm")
    raw_root = ROOT / "results/step_29_unified_ablation_formal_raw"
    for path in sorted(raw_root.glob("step29_supported_*/*/run_001/run.log")):
        matches = [float(value) for value in pattern.findall(path.read_text(errors="replace"))]
        if matches:
            mouth_gaps.append(matches[-1])

    core_ready = all(modules[name] for name in ("torch", "gymnasium", "numpy", "scipy"))
    vector_backend_present = any(modules[name] for name in ("isaaclab", "warp"))
    full_run_median = median(supported_elapsed)
    accepted = bool(
        core_ready
        and len(supported_elapsed) == 160
        and len(mouth_gaps) >= 150
        and controller_constants["PRE_ENTRY_STANDOFF"] == 0.160
        and controller_constants["AXIAL_FORCE_MAX_SAFE"] == 30.0
    )
    result = {
        "schema": "step_30_1_environment_audit_v1",
        "date": "2026-08-20",
        "status": "accepted_for_contract_freeze" if accepted else "blocked",
        "accepted": accepted,
        "python_version": platform.python_version(),
        "modules": modules,
        "torch": torch_record,
        "controller": {
            "path": "pick_place_ik.py",
            "sha256": sha256(controller_path),
            "insertion_axis": "world_+X",
            "constants": controller_constants,
        },
        "step_29_runtime_evidence": {
            "path": "results/step_29_unified_ablation_validation.json",
            "sha256": sha256(validation_path),
            "supported_run_count": len(supported_elapsed),
            "minimum_full_swap_elapsed_s": min(supported_elapsed),
            "median_full_swap_elapsed_s": full_run_median,
            "maximum_full_swap_elapsed_s": max(supported_elapsed),
            "total_supported_elapsed_s": sum(supported_elapsed),
            "locked_preentry_mouth_gap_sample_count": len(mouth_gaps),
            "locked_preentry_mouth_gap_min_mm": min(mouth_gaps),
            "locked_preentry_mouth_gap_median_mm": median(mouth_gaps),
            "locked_preentry_mouth_gap_max_mm": max(mouth_gaps),
        },
        "feasibility_decision": {
            "full_swap_per_training_episode_allowed": False,
            "reason": "Step-29 supported full swaps have about 99 s median wall time",
            "two_tier_environment_required": True,
            "tier_a": "fast resettable local insertion Gymnasium environment calibrated from frozen Isaac traces",
            "tier_b": "full Isaac Sim controller integration for development gates and sealed confirmation",
            "vectorized_isaac_backend_present": vector_backend_present,
            "stable_baselines3_present": modules["stable_baselines3"],
            "algorithm_specification_independent_of_backend": True,
            "installation_or_network_action_performed": False,
            "gpu_training_must_be_rechecked_before_step_30_2": True,
        },
        "claim_boundary": (
            "Current managed-shell CUDA invisibility does not invalidate earlier Isaac GPU results, "
            "but Step-30 training cannot be reported as GPU-enabled until rechecked in the actual run session."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_1_ENVIRONMENT_AUDIT: "
        f"{'PASS' if accepted else 'FAIL'} "
        f"(full-swap median={full_run_median:.3f}s, mouth-gap samples={len(mouth_gaps)}, "
        f"torch={modules['torch']}, gymnasium={modules['gymnasium']}, "
        f"sb3={modules['stable_baselines3']}, isaaclab={modules['isaaclab']})"
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
