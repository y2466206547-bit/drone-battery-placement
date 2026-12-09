#!/usr/bin/env python3
"""Freeze the revised Step-26.5 geometry-feature protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments.step_26_5b_geometry_feature_protocol import build_protocol

RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_26_5_geometry_feature_protocol.json"
SUMMARY = RESULTS / "step_26_5_geometry_feature_protocol.md"
FIRST_PROTOCOL = RESULTS / "step_26_5_gui_consistency_protocol.json"
FIRST_FAILURE = RESULTS / "step_26_5_first_remediation_development_evaluation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists() or SUMMARY.exists():
        raise FileExistsError("Refusing to overwrite revised Step-26.5 protocol")
    protocol = build_protocol()
    protocol["immutable_predecessor_evidence"] = {
        "first_protocol_path": FIRST_PROTOCOL.relative_to(ROOT).as_posix(),
        "first_protocol_sha256": sha256(FIRST_PROTOCOL),
        "first_failure_path": FIRST_FAILURE.relative_to(ROOT).as_posix(),
        "first_failure_sha256": sha256(FIRST_FAILURE),
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    SUMMARY.write_text(
        "# Step 26.5 几何特征修订协议\n\n"
        "第一版仅移除 `detector_score` 的 33 维候选保留为开发失败证据；剩余 `detector_area_px` 仍在 GUI 复放中触发 OOD，因此没有打开新确认，也没有采用该模型控制。\n\n"
        "修订方案在重新训练前冻结：移除 7 个依赖连通域外观、排序或粗形状的字段，保留相机位姿、深度有效性、光线—平面尺度、亚像素仓口中心和全部时空安全门。训练数据边界、确认工况、控制权限和安全阈值均不变，不允许裁剪、放宽阈值或 GUI 专用旁路。\n",
        encoding="utf-8",
    )
    print("STEP_26_5B_PROTOCOL_FREEZE: PASS (27 retained features; confirmation still unopened)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
