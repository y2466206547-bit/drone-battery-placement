#!/usr/bin/env python3
"""Freeze the Step-26.5 protocol and summarize the two GUI diagnostics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments.step_26_5_gui_consistency_protocol import build_protocol
from tools.build_step_25_2_dataset import FEATURE_NAMES, feature_vector

RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_26_5_gui_consistency_protocol.json"
SUMMARY = RESULTS / "step_26_5_gui_consistency_protocol.md"
DIAGNOSTIC = RESULTS / "step_26_5_gui_domain_diagnostic.json"
DIAGNOSTIC_DIR = RESULTS / "step_26_5_gui_diagnostic_runtime"
MODEL = RESULTS / "step_25_5_remediated_behavior_cloning_model.json"
SOURCES = (
    (
        "normal_speed_y_pos_z_pos",
        Path("/tmp/step_26_gui_authorized_20260801/step_26_runtime.json"),
    ),
    (
        "slow_review_y_pos_z_neg",
        Path("/tmp/step_26_gui_demo_20260801/step_26_runtime.json"),
    ),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    for path in (PROTOCOL, SUMMARY, DIAGNOSTIC):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite frozen evidence: {path}")
    if DIAGNOSTIC_DIR.exists():
        raise FileExistsError(DIAGNOSTIC_DIR)
    protocol = build_protocol()
    model = load_json(MODEL)
    score_index = FEATURE_NAMES.index("detector_score")
    mean = float(model["normalization"]["mean"][score_index])
    scale = float(model["normalization"]["scale"][score_index])
    support = float(model["ood_gate"]["training_support_abs_z"][score_index])
    limit = float(model["ood_gate"]["support_score_max"])
    DIAGNOSTIC_DIR.mkdir(parents=True)
    runs = []
    for label, source in SOURCES:
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = DIAGNOSTIC_DIR / f"{label}.json"
        shutil.copy2(source, destination)
        runtime = load_json(destination)
        application = runtime["visual_preentry_application"]
        arbitration = application["step_26_limited_learned_control"]
        consensus = set(application["consensus_inlier_sequence_ids"])
        frames = [row for row in runtime["frames"] if int(row["sequence_id"]) in consensus]
        scores = []
        score_support_ratios = []
        for frame in frames:
            sensor = load_json(Path(frame["sensor_frame_path"]))
            vector = feature_vector(frame, sensor)
            value = float(vector[score_index])
            scores.append(value)
            score_support_ratios.append(abs((value - mean) / scale) / support)
        runs.append(
            {
                "diagnostic_id": label,
                "source_runtime_sha256": sha256(source),
                "preserved_runtime_path": destination.relative_to(ROOT).as_posix(),
                "preserved_runtime_sha256": sha256(destination),
                "consensus_frame_count": len(frames),
                "detector_score_min_median_max": [
                    round(float(np.min(scores)), 6),
                    round(float(np.median(scores)), 6),
                    round(float(np.max(scores)), 6),
                ],
                "detector_score_ood_ratio_min_max": [
                    round(float(np.min(score_support_ratios)), 9),
                    round(float(np.max(score_support_ratios)), 9),
                ],
                "frozen_model_ood_limit": limit,
                "analytical_correction_yz_mm": application["aggregated_correction_yz_mm"],
                "arbitration_decision": arbitration["decision"],
                "arbitration_reason": arbitration["reason"],
                "learned_authority_granted": arbitration["learned_authority_granted"],
                "learned_control_event_count": arbitration["learned_control_event_count"],
                "mechanical_result_not_reused_as_confirmation": True,
            }
        )
    diagnostic = {
        "schema": "step_26_5_gui_domain_diagnostic_v1",
        "date": "2026-08-01",
        "result": "CONFIRMED_RENDERER_SENSITIVE_SCORE_SHIFT",
        "feature": "detector_score",
        "feature_index_in_step_25_model": score_index,
        "frozen_model_normalization": {
            "mean": mean,
            "scale": scale,
            "training_support_abs_z": support,
            "support_score_max": limit,
        },
        "runs": runs,
        "diagnostic_runs_used_for_training": False,
        "diagnostic_runs_count_as_confirmation": False,
        "video_created": False,
    }
    write_json(DIAGNOSTIC, diagnostic)
    protocol["diagnostic_evidence"] = {
        "path": DIAGNOSTIC.relative_to(ROOT).as_posix(),
        "sha256": sha256(DIAGNOSTIC),
        "run_count": 2,
    }
    write_json(PROTOCOL, protocol)
    SUMMARY.write_text(
        "# Step 26.5 GUI/无头一致性修复协议\n\n"
        "状态：已在修复训练和新确认运行前冻结。\n\n"
        "两次 GUI 展示均安全回退到解析修正，但学习权限因 `detector_score` 的渲染域尺度变化被 OOD 门撤销；它们只作为开发诊断，不能作为确认成功。修复固定为从输入白名单中移除这个非几何排序分数，并用原有开发边界重新训练 33 维同构模型，禁止放宽阈值、裁剪分数或加入 GUI 专用旁路。\n\n"
        "全新确认采用四个此前未运行的 Y/Z 平衡扰动，每个工况配对运行冻结解析组和有限学习组。两组均须 4/4 完整换电成功，学习组须 4/4 各实际授权一次，碰撞、穿模和非接口接触为 0；动作序列、观察次数、世界 X/旋转/接触阶段权限及全部传统安全门保持不变。\n",
        encoding="utf-8",
    )
    print(
        "STEP_26_5_PROTOCOL_FREEZE: PASS "
        "(2 GUI diagnostics preserved; 4 new conditions / 8 paired runs frozen)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
