#!/usr/bin/env python3
"""Stage-7 Step-23.9 single-wrist RGB-D visual checkpoint.

Parrot's official STEP assembly supplies both the empty ANAFI Ai body and the
factory ``ANA2_BATTERY_ASSY``.  The visible battery is the separated official
mesh; a hidden cuboid with the same length and grasp width, but reduced height,
carries mass, gravity, friction and stable contact for Isaac Sim.  The installed
pack is removed along world -X and inserted along world +X.  Keeping this as a
parameterized insertion axis lets a later vertical UAV replace the assets, axis
and measured parameters without discarding the task-state, friction-grasp and
contact-control interfaces.

Step 20.4.9 remains frozen in
``steps/stage_06_hybrid_force_position_insertion.py``.  Step 21 established the
flange-mounted RGB-D sensor.  Step 22 established the detector, spatial and
temporal safety gates, bounded outside-mouth correction, and a direct-path
baseline with every experimental observation detour removed.  Its visual
output is disabled before ``force_insert_new``, which remains the frozen Stage
6 controller.

Step 23.1 adds a world-fixed axial RGB-D feasibility view at
``[0.00,-0.25,0.32] m``.  It sees the empty bay during the already existing
``open_old`` motion, so it does not reintroduce any observation waypoint.
Step 23.2 runs 24 live frames through a separately calibrated working-distance
band plus the existing spatial/temporal failure-closed gates.  Step 23.3 adds a
visible static camera body, arm, post and foot with collision enabled, then
audits every component against the complete moving task.  Step 23.4 explicitly
enables that same fixed stream for one bounded contact-free pre-entry
correction and validates it against an otherwise identical no-correction
control run.  Per-frame outputs remain zero, the aggregate is frozen outside
the mouth, and insertion still uses the frozen Stage 6 controller.

Step 23.5 retains that fixed-camera implementation as comparison evidence and
extends its paired test to three planar directions.  Step 23.6 returns to the
single wrist-camera main solution: the existing ``approach_old`` state captures
an old-battery pre-grasp RGB-D frame without adding motion, and each capture
also writes a target-free sensor packet for truth-isolated shadow inference.
Step 23.7 samples only the late, already existing approach motion and fuses
CAD-supported gray-shell RGB-D geometry without reading object pose or audit
targets.  Step 23.8 uses the estimate as a guide-consistency gate rather than
chasing it: an installed pack is constrained by the bay datum, so accepted
vision authorizes the existing guide-frame grasp and rejected vision stops
before descent.  This adds no waypoint, hold or return motion, fails closed
before contact, and does not modify the new-battery pickup or Stage-6
insertion controller.

Step 23.9 completes the empty-bay wrist branch.  Natural frames on
``open_old``, ``retreat_recycle`` and ``approach_new`` place the bay behind the
wrist camera, so the ordinary recycle retreat is replaced by one necessary,
collision-audited observation pose.  The active sequence is
``open_old -> clear_old_recycle_safe -> observe_empty_bay_route ->
depart_empty_bay_safe -> approach_new``.  The first segment is a straight,
orientation-held lift out of the released pack's envelope; only after that
clearance is established may the wrist turn toward the empty bay.  Frames are
taken during observation-pose convergence, followed by one high-clearance
forward departure with no return segment.
The truth-isolated RGB-D estimate is frozen in world coordinates and may apply
one bounded Y/Z correction only to the contact-free pre-entry target.  Three
full-swap control/visual pairs span the Y/Z plane; all preserve zero
non-interface contact and the original Stage-6 insertion boundary.

Step 24.1 freezes that accepted route and introduces bounded, independently
logged robustness perturbations.  A physical mount offset changes the rendered
camera-to-flange pose, a reported hand-eye offset changes only the target-free
sensor-packet pose consumed by localization, and timestamp delay changes only
the temporal safety-gate input.  Zero perturbation must reproduce Step 23;
stale or inconsistent inputs must fail closed before contact.

Step 24.2 separates the controller's frozen nominal bay datum from the actual
rendered ANAFI body/bay translation.  Runtime localization receives only clean
RGB-D and the reported wrist-camera pose; it never receives the injected bay
translation.  Subpixel depth-contour localization plus temporal consensus
freezes one world-frame Y/Z reference outside the mouth, then disables live
vision before contact.  A post-contact latch and a resolution-consistent
horizontal advance remove solver-noise dependence while preserving the 30 N,
lateral-clearance, geometry-crossing and non-interface-contact safety gates.
The accepted checkpoint contains a zero regression and a paired nonzero
visual/no-visual causal test; broader translation directions, X error,
rotations and random seeds remain later robustness work.

Step 24.3 keeps the Step 24.2 estimator and safety boundary unchanged while
adding an explicit experiment-sampling seed to every perturbation record.  A
separate reproducible runner expands bay translation, physical camera
installation and reported hand-eye errors one factor at a time.  The seed
selects explicit bounded perturbation values; it is evidence provenance, not
an unreported source of controller randomness.  The installed old pack now
provides an independently gated lateral proxy for the guide datum.  Step 27.3
removes visual Z authority because the official thin rear-shell height edge is
not cross-view stable; vertical extraction remains governed by geometric
clearance, lower-guide support force and upright control.  A fixed one-sided Y
projection compensates the measured gripper bias without treating the
constrained pack as a free object.  The later empty-bay estimate must agree
within 0.5 mm before both observations are fused.

The frozen matrix contains zero, four quadrant and three seeded bay
translations plus four one-factor camera/hand-eye calibration perturbations.
Six of eight bay cases complete the swap and two stop safely before contact
after numerical +X progress times out; all four calibration-error cases are
rejected by the old-pack multiview gate before grasp.  No unsafe or geometry
crossing result is accepted as success.

Step 24.4 repeats the two timeouts with per-step joint/Jacobian traces.  They
occur when global IK returns a distant redundant-arm branch near a
low-manipulability region: per-joint clipping then produces almost no +X
progress even though IK reports success.  Free-space insertion now uses
continuous damped differential IK; contact control and every force, clearance,
collision and geometry gate remain unchanged.

Step 26 adds a default-off, explicit-opt-in pilot for one supervised learned
world-Y/Z pre-entry reference.  The frozen Step-24 empty-bay aggregate must
accept first; the frozen Step-25.5 model must pass every per-frame gate plus a
stricter consensus, output and analytical-disagreement arbiter.  A learned-only
rejection returns to the accepted analytical correction, while a shared
upstream rejection still aborts.  Learned authority is disabled before
``force_insert_new`` and cannot change motion states, X/rotation, joint targets,
force/admittance control, collision limits or clearance limits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without the Isaac Sim window")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=40000,
        help="Stop after this many physics steps (default: 40000)",
    )
    parser.add_argument(
        "--step-delay",
        type=float,
        default=0.0,
        help="Wall-clock delay after each physics step; use 0.04 for a slower demo",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the Isaac Sim window open after the task finishes",
    )
    parser.add_argument(
        "--renderer-aa",
        choices=("disabled", "taa", "fxaa", "dlss", "rtxaa"),
        default="taa",
        help=(
            "Renderer anti-aliasing mode. TAA retains the adopted material and "
            "small-feature clarity; FXAA remains available for diagnostics "
            "without temporal accumulation (default: taa)."
        ),
    )
    parser.add_argument(
        "--old-battery-xy-mm",
        type=float,
        nargs=2,
        metavar=("DX", "DY"),
        default=(0.0, 0.0),
        help="Initial old-battery XY perturbation in millimeters, relative to the nominal bay pose",
    )
    parser.add_argument(
        "--new-battery-xy-mm",
        type=float,
        nargs=2,
        metavar=("DX", "DY"),
        default=(0.0, 0.0),
        help="Initial new-battery XY perturbation in millimeters, relative to the nominal pickup pose",
    )
    parser.add_argument(
        "--old-battery-yaw-deg",
        type=float,
        default=0.0,
        help="Initial old-battery yaw perturbation in degrees",
    )
    parser.add_argument(
        "--new-battery-yaw-deg",
        type=float,
        default=0.0,
        help="Initial new-battery yaw perturbation in degrees",
    )
    parser.add_argument(
        "--battery-mass",
        type=float,
        default=0.366,
        help="Battery mass in kilograms for regression tests",
    )
    parser.add_argument(
        "--friction-scale",
        type=float,
        default=1.0,
        help="Scale factor applied to battery/finger static and dynamic friction",
    )
    parser.add_argument(
        "--trace-axial-force",
        type=Path,
        default=None,
        help="Optional CSV path for per-step force_insert_new axial force diagnostics",
    )
    parser.add_argument(
        "--trace-contact-breakdown",
        type=Path,
        default=None,
        help="Optional CSV path for per-step force_insert_new contact component and equivalent force diagnostics",
    )
    parser.add_argument(
        "--trace-ik-stability",
        type=Path,
        default=None,
        help=(
            "Step 24.4 optional CSV path for read-only force_insert_new "
            "IK/Jacobian repeatability diagnostics"
        ),
    )
    parser.add_argument(
        "--ik-stability-trace-stride",
        type=int,
        default=10,
        help="Record one Step 24.4 IK stability row every N insertion steps",
    )
    parser.add_argument(
        "--camera-audit-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory for eye-in-hand RGB, metric depth and calibration audit outputs "
            "at the stable battery and bay-observation task poses"
        ),
    )
    parser.add_argument(
        "--capture-wrist-old-approach-stream",
        action="store_true",
        help=(
            "Capture target-free wrist RGB-D packets at fixed samples along "
            "the existing approach_old motion; never changes robot motion"
        ),
    )
    parser.add_argument(
        "--capture-wrist-empty-bay-route-stream",
        action="store_true",
        help=(
            "Step 23.9 diagnostic: capture target-free wrist RGB-D along "
            "the existing open_old, retreat_recycle and approach_new route; "
            "never adds a robot state or physics step"
        ),
    )
    parser.add_argument(
        "--enable-wrist-empty-bay-route-observation",
        action="store_true",
        help=(
            "Step 23.9 candidate: replace the ordinary post-recycle retreat "
            "with one collision-audited wrist-camera observation pose, then "
            "continue directly to the new battery"
        ),
    )
    parser.add_argument(
        "--wrist-empty-bay-runtime-output",
        type=Path,
        default=None,
        help=(
            "Step 23.9 target-free wrist empty-bay spatial/temporal runtime "
            "log captured during the route-integrated observation pose"
        ),
    )
    parser.add_argument(
        "--enable-wrist-empty-bay-visual-preentry-correction",
        action="store_true",
        help=(
            "Step 23.9: aggregate the route-integrated wrist observation and "
            "apply one bounded Y/Z correction only before bay contact"
        ),
    )
    parser.add_argument(
        "--enable-step28-safe-bay-datum-arbitration",
        action="store_true",
        help=(
            "Step 28 development candidate: keep the route-integrated empty-"
            "bay RGB-D stream as a contact-free consistency gate, but derive "
            "the new-pack pre-entry Y datum from the already accepted old-pack "
            "bay observation and retain zero visual Z authority"
        ),
    )
    parser.add_argument(
        "--enable-step28-6-late-view-preentry-fusion",
        action="store_true",
        help=(
            "Step 28.6 development candidate: retain the frozen old-pack "
            "grasp/extraction datum, but derive new-pack contact-free pre-entry "
            "Y from a fixed nonnegative fusion of already captured 0240, "
            "0250 and terminal pregrasp observations"
        ),
    )
    parser.add_argument(
        "--enable-step28-8-quality-residual-preentry",
        action="store_true",
        help=(
            "Step 28.8 opt-in development candidate: apply the frozen, "
            "dual-bounded quality residual to the Step-28.6 late-view Y "
            "fusion; old-pack control, visual Z, motion and contact logic "
            "remain unchanged"
        ),
    )
    parser.add_argument(
        "--step28-8-quality-residual-model-path",
        type=Path,
        default=Path("results/step_28_8_quality_residual_model.json"),
        help="Exact frozen Step-28.8 development model; its hash is checked",
    )
    parser.add_argument(
        "--enable-limited-learned-preentry-control",
        action="store_true",
        help=(
            "Step 26 explicit opt-in: let the frozen Step-25.5 model replace "
            "one accepted analytical empty-bay Y/Z proposal only after the "
            "Step-26 supervisory arbiter grants authority"
        ),
    )
    parser.add_argument(
        "--limited-learned-model-path",
        type=Path,
        default=Path("results/step_25_5_remediated_behavior_cloning_model.json"),
        help=(
            "Exact frozen Step-25.5 model used by the Step-26 limited-control "
            "pilot; its hash is checked before runtime inference"
        ),
    )
    parser.add_argument(
        "--wrist-old-nominal-reference-dir",
        type=Path,
        default=None,
        help=(
            "Step 23.7 nominal target-free RGB-D reference directory for "
            "old-battery multiview localization"
        ),
    )
    parser.add_argument(
        "--wrist-old-multiview-output",
        type=Path,
        default=None,
        help=(
            "Optional Step 23.7/23.8 truth-isolated old-battery multiview "
            "localization output directory"
        ),
    )
    parser.add_argument(
        "--enable-wrist-old-grasp-visual-gate",
        action="store_true",
        help=(
            "Step 23.8: require an accepted, tightly bounded wrist RGB-D "
            "old-battery estimate before authorizing the existing "
            "guide-frame grasp"
        ),
    )
    parser.add_argument(
        "--enable-wrist-old-bay-datum-correction",
        action="store_true",
        help=(
            "Step 24.3: use the constrained installed-pack multiview Y/Z "
            "estimate for the extraction centreline and a fixed one-sided "
            "Y grasp projection before contact; requires the wrist old-grasp "
            "visual gate"
        ),
    )
    parser.add_argument(
        "--fixed-bay-camera-audit-dir",
        type=Path,
        default=None,
        help=(
            "Optional Step 23 fixed-camera feasibility capture. The camera "
            "observes the empty bay during the existing old-pack recycle "
            "motion and never adds a controller state."
        ),
    )
    parser.add_argument(
        "--fixed-bay-camera-position",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.15, -0.60, 0.40),
        help="Step 23 fixed bay-camera optical-centre position in world metres",
    )
    parser.add_argument(
        "--fixed-bay-camera-focal-length",
        type=float,
        default=3.6,
        help="Step 23 fixed bay-camera focal length in Isaac camera API units",
    )
    parser.add_argument(
        "--fixed-bay-runtime-output",
        type=Path,
        default=None,
        help=(
            "Optional Step 23.2 fixed-camera spatial/temporal shadow log. "
            "Samples existing open_old motion and never adds a controller state."
        ),
    )
    parser.add_argument(
        "--enable-fixed-bay-visual-preentry-correction",
        action="store_true",
        help=(
            "Step 23.4: aggregate the fixed bay-camera tracking stream into "
            "one bounded Y/Z correction applied only at contact-free pre-entry."
        ),
    )
    parser.add_argument(
        "--visual-shadow-runtime-output",
        type=Path,
        default=None,
        help=(
            "Optional Step 22.8 per-frame spatial/temporal shadow log. "
            "Requires --camera-audit-dir and never modifies control targets."
        ),
    )
    parser.add_argument(
        "--enable-visual-preentry-correction",
        action="store_true",
        help=(
            "Step 22.9: apply one robustly aggregated visual Y/Z correction "
            "only to the contact-free pre-entry target. Requires the runtime "
            "shadow stream; insertion control remains unchanged."
        ),
    )
    parser.add_argument(
        "--preentry-reference-bias-yz-mm",
        type=float,
        nargs=2,
        metavar=("DY", "DZ"),
        default=(0.0, 0.0),
        help=(
            "Step 22.9 controlled experiment: inject a bounded Y/Z error in "
            "the contact-free pre-entry reference, in millimetres."
        ),
    )
    parser.add_argument(
        "--wrist-mount-translation-error-mm",
        type=float,
        nargs=3,
        metavar=("DX", "DY", "DZ"),
        default=(0.0, 0.0, 0.0),
        help=(
            "Step 24.1 physical wrist-camera installation offset in the "
            "flange frame, in millimetres"
        ),
    )
    parser.add_argument(
        "--wrist-mount-rpy-error-deg",
        type=float,
        nargs=3,
        metavar=("ROLL", "PITCH", "YAW"),
        default=(0.0, 0.0, 0.0),
        help=(
            "Step 24.1 physical wrist-camera installation rotation in the "
            "flange frame, in degrees"
        ),
    )
    parser.add_argument(
        "--hand-eye-translation-error-mm",
        type=float,
        nargs=3,
        metavar=("DX", "DY", "DZ"),
        default=(0.0, 0.0, 0.0),
        help=(
            "Step 24.1 reported hand-eye translation error in the camera "
            "frame, in millimetres; rendering keeps the physical pose"
        ),
    )
    parser.add_argument(
        "--hand-eye-rpy-error-deg",
        type=float,
        nargs=3,
        metavar=("ROLL", "PITCH", "YAW"),
        default=(0.0, 0.0, 0.0),
        help=(
            "Step 24.1 reported hand-eye rotation error in the camera "
            "frame, in degrees; rendering keeps the physical pose"
        ),
    )
    parser.add_argument(
        "--wrist-observation-delay-ms",
        type=float,
        default=0.0,
        help=(
            "Step 24.1 timestamp age injected into each wrist empty-bay "
            "observation; values above 150 ms must fail closed"
        ),
    )
    parser.add_argument(
        "--bay-body-translation-error-mm",
        type=float,
        nargs=3,
        metavar=("DX", "DY", "DZ"),
        default=(0.0, 0.0, 0.0),
        help=(
            "Step 24.2 actual ANAFI body/bay translation relative to the "
            "controller's frozen nominal world datum, in millimetres; the "
            "current wrist correction can compensate only Y/Z"
        ),
    )
    parser.add_argument(
        "--robustness-sample-seed",
        type=int,
        default=-1,
        help=(
            "Step 24.3 experiment-sampling seed recorded with the explicit "
            "bounded perturbation; -1 denotes a manual/non-random case"
        ),
    )
    parser.add_argument(
        "--rear-camera-dy",
        type=float,
        default=0.0,
        help="Rear observation camera Y offset in metres",
    )
    parser.add_argument(
        "--rear-camera-dz",
        type=float,
        default=0.0,
        help="Rear observation camera Z offset in metres",
    )
    parser.add_argument(
        "--rear-camera-yaw-deg",
        type=float,
        default=0.0,
        help="Rear observation camera world-Z yaw perturbation in degrees",
    )
    parser.add_argument(
        "--rear-camera-pitch-deg",
        type=float,
        default=0.0,
        help="Rear observation camera world-Y pitch perturbation in degrees",
    )
    parser.add_argument(
        "--isolated-kit-cache",
        type=Path,
        default=None,
        help="Optional writable Kit cache directory",
    )
    parser.add_argument(
        "--disable-omni-client",
        action="store_true",
        help="Disable omni.client extension for offline runs",
    )
    args = parser.parse_args()
    if (
        args.visual_shadow_runtime_output is not None
        and args.camera_audit_dir is None
    ):
        parser.error(
            "--visual-shadow-runtime-output requires --camera-audit-dir"
        )
    if (
        args.capture_wrist_old_approach_stream
        and args.camera_audit_dir is None
    ):
        parser.error(
            "--capture-wrist-old-approach-stream requires --camera-audit-dir"
        )
    if (
        args.capture_wrist_empty_bay_route_stream
        and args.camera_audit_dir is None
    ):
        parser.error(
            "--capture-wrist-empty-bay-route-stream requires "
            "--camera-audit-dir"
        )
    if (
        args.enable_wrist_empty_bay_route_observation
        and args.camera_audit_dir is None
    ):
        parser.error(
            "--enable-wrist-empty-bay-route-observation requires "
            "--camera-audit-dir"
        )
    if (
        args.wrist_empty_bay_runtime_output is not None
        and not args.enable_wrist_empty_bay_route_observation
    ):
        parser.error(
            "--wrist-empty-bay-runtime-output requires "
            "--enable-wrist-empty-bay-route-observation"
        )
    if (
        args.enable_wrist_empty_bay_visual_preentry_correction
        and args.wrist_empty_bay_runtime_output is None
    ):
        parser.error(
            "--enable-wrist-empty-bay-visual-preentry-correction requires "
            "--wrist-empty-bay-runtime-output"
        )
    if (
        args.enable_step28_safe_bay_datum_arbitration
        and args.wrist_empty_bay_runtime_output is None
    ):
        parser.error(
            "--enable-step28-safe-bay-datum-arbitration requires "
            "--wrist-empty-bay-runtime-output"
        )
    if (
        args.enable_step28_safe_bay_datum_arbitration
        and not args.enable_wrist_old_bay_datum_correction
    ):
        parser.error(
            "--enable-step28-safe-bay-datum-arbitration requires the "
            "accepted old-pack bay-datum correction"
        )
    if (
        args.enable_step28_6_late_view_preentry_fusion
        and not args.enable_step28_safe_bay_datum_arbitration
    ):
        parser.error(
            "--enable-step28-6-late-view-preentry-fusion requires the "
            "Step-28 safe bay-datum arbitration boundary"
        )
    if (
        args.enable_step28_8_quality_residual_preentry
        and not args.enable_step28_6_late_view_preentry_fusion
    ):
        parser.error(
            "--enable-step28-8-quality-residual-preentry requires the "
            "Step-28.6 late-view fusion boundary"
        )
    if (
        args.enable_step28_safe_bay_datum_arbitration
        and args.enable_wrist_empty_bay_visual_preentry_correction
    ):
        parser.error(
            "Select either direct empty-bay correction or the Step-28 safe "
            "bay-datum arbitration, not both"
        )
    if (
        args.enable_limited_learned_preentry_control
        and not args.enable_wrist_empty_bay_visual_preentry_correction
    ):
        parser.error(
            "--enable-limited-learned-preentry-control requires the accepted "
            "route-integrated wrist empty-bay correction pipeline"
        )
    if (
        args.wrist_old_multiview_output is not None
        and not args.capture_wrist_old_approach_stream
    ):
        parser.error(
            "--wrist-old-multiview-output requires "
            "--capture-wrist-old-approach-stream"
        )
    if (
        args.wrist_old_multiview_output is not None
        and args.wrist_old_nominal_reference_dir is None
    ):
        parser.error(
            "--wrist-old-multiview-output requires "
            "--wrist-old-nominal-reference-dir"
        )
    if (
        args.wrist_old_nominal_reference_dir is not None
        and args.wrist_old_multiview_output is None
    ):
        parser.error(
            "--wrist-old-nominal-reference-dir requires "
            "--wrist-old-multiview-output"
        )
    if (
        args.enable_wrist_old_grasp_visual_gate
        and args.wrist_old_multiview_output is None
    ):
        parser.error(
            "--enable-wrist-old-grasp-visual-gate requires "
            "--wrist-old-multiview-output"
        )
    if (
        args.enable_wrist_old_bay_datum_correction
        and not args.enable_wrist_old_grasp_visual_gate
    ):
        parser.error(
            "--enable-wrist-old-bay-datum-correction requires "
            "--enable-wrist-old-grasp-visual-gate"
        )
    if (
        args.wrist_old_nominal_reference_dir is not None
        and not args.wrist_old_nominal_reference_dir.is_dir()
    ):
        parser.error("--wrist-old-nominal-reference-dir must exist")
    if (
        args.wrist_old_nominal_reference_dir is not None
        and args.camera_audit_dir is not None
        and args.wrist_old_nominal_reference_dir.resolve()
        == args.camera_audit_dir.resolve()
    ):
        parser.error(
            "Nominal wrist reference and live camera audit directories "
            "must be different"
        )
    preentry_bias_norm_mm = float(
        sum(value * value for value in args.preentry_reference_bias_yz_mm)
        ** 0.5
    )
    if preentry_bias_norm_mm > 3.0:
        parser.error("--preentry-reference-bias-yz-mm norm must not exceed 3 mm")
    if (
        args.enable_visual_preentry_correction
        and args.visual_shadow_runtime_output is None
    ):
        parser.error(
            "--enable-visual-preentry-correction requires "
            "--visual-shadow-runtime-output"
        )
    if (
        args.enable_fixed_bay_visual_preentry_correction
        and args.fixed_bay_runtime_output is None
    ):
        parser.error(
            "--enable-fixed-bay-visual-preentry-correction requires "
            "--fixed-bay-runtime-output"
        )
    if (
        sum(
            (
                bool(args.enable_visual_preentry_correction),
                bool(args.enable_fixed_bay_visual_preentry_correction),
                bool(
                    args.enable_wrist_empty_bay_visual_preentry_correction
                ),
                bool(args.enable_step28_safe_bay_datum_arbitration),
            )
        )
        > 1
    ):
        parser.error(
            "Select only one visual pre-entry correction source per run"
        )
    if (
        preentry_bias_norm_mm > 0.0
        and args.visual_shadow_runtime_output is None
        and args.fixed_bay_runtime_output is None
        and args.wrist_empty_bay_runtime_output is None
    ):
        parser.error(
            "--preentry-reference-bias-yz-mm requires "
            "a wrist or fixed-bay runtime output"
        )
    if args.fixed_bay_camera_focal_length <= 0.0:
        parser.error("--fixed-bay-camera-focal-length must be positive")
    for option, values, limit in (
        (
            "--wrist-mount-translation-error-mm",
            args.wrist_mount_translation_error_mm,
            5.0,
        ),
        (
            "--hand-eye-translation-error-mm",
            args.hand_eye_translation_error_mm,
            5.0,
        ),
        (
            "--wrist-mount-rpy-error-deg",
            args.wrist_mount_rpy_error_deg,
            5.0,
        ),
        (
            "--hand-eye-rpy-error-deg",
            args.hand_eye_rpy_error_deg,
            5.0,
        ),
        (
            "--bay-body-translation-error-mm",
            args.bay_body_translation_error_mm,
            5.0,
        ),
    ):
        if any(abs(float(value)) > limit for value in values):
            parser.error(f"{option} components must not exceed {limit:g}")
    if not -50.0 <= args.wrist_observation_delay_ms <= 500.0:
        parser.error(
            "--wrist-observation-delay-ms must be within [-50, 500] ms"
        )
    if args.robustness_sample_seed < -1:
        parser.error("--robustness-sample-seed must be -1 or nonnegative")
    if args.ik_stability_trace_stride < 1:
        parser.error("--ik-stability-trace-stride must be positive")
    if (
        (
            any(args.wrist_mount_translation_error_mm)
            or any(args.wrist_mount_rpy_error_deg)
            or any(args.hand_eye_translation_error_mm)
            or any(args.hand_eye_rpy_error_deg)
            or args.wrist_observation_delay_ms != 0.0
            or any(args.bay_body_translation_error_mm)
        )
        and args.wrist_empty_bay_runtime_output is None
    ):
        parser.error(
            "Step 24 wrist perturbations require "
            "--wrist-empty-bay-runtime-output"
        )
    if (
        args.fixed_bay_runtime_output is not None
        and args.fixed_bay_camera_audit_dir is None
    ):
        parser.error(
            "--fixed-bay-runtime-output requires "
            "--fixed-bay-camera-audit-dir"
        )
    return args

PROJECT_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "assets").is_dir() and (parent / "steps").is_dir()
)
# Historical snapshots live under steps/experiments.  Add the stable project
# root explicitly so both the current entry point and every rollback copy can
# import the shared Step 22 helper.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ARGS = parse_args()
sys.stdout.reconfigure(line_buffering=True)

STEP_28_8_MODEL_SHA256 = (
    "24abafee90657044b8c7d377a7499a34a71398f32bb61da63cf00b56637337b0"
)


def load_step_28_8_quality_residual_model(path: Path) -> dict[str, object]:
    """Load only the exactly frozen Step-28.8 development estimator."""
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if hashlib.sha256(path.read_bytes()).hexdigest() != STEP_28_8_MODEL_SHA256:
        raise ValueError("Step-28.8 quality-residual model hash differs")
    model = json.loads(path.read_text(encoding="utf-8"))
    if (
        model.get("schema") != "step_28_8_bounded_quality_residual_model_v1"
        or model.get("ridge_lambda") != 0.1
        or len(model.get("feature_order", [])) != 9
        or len(model.get("feature_mean", [])) != 9
        or len(model.get("feature_scale", [])) != 9
        or len(model.get("coefficients", [])) != 9
        or model.get("output_bounds", {}).get(
            "maximum_absolute_residual_from_step_28_6_fixed_fusion_mm"
        )
        != 0.15
        or model.get("output_bounds", {}).get(
            "source_y_convex_hull_margin_mm"
        )
        != 0.05
        or model.get("control_boundary", {}).get(
            "old_pack_grasp_and_extraction_datum_unchanged"
        )
        is not True
        or model.get("control_boundary", {}).get(
            "new_pack_contact_free_preentry_y_only"
        )
        is not True
        or model.get("control_boundary", {}).get("visual_z_control_authority")
        is not False
        or model.get("control_boundary", {}).get("added_waypoint_hold_or_return")
        is not False
        or model.get("control_boundary", {}).get("truth_available_at_runtime")
        is not False
    ):
        raise ValueError("Step-28.8 quality-residual model contract differs")
    return model


def apply_step_28_8_quality_residual(
    fixed_fusion_y_mm: float,
    measurements: list[dict[str, object]],
    model: dict[str, object],
) -> tuple[float, dict[str, object]]:
    """Apply a translation-equivariant residual inside two physical bounds."""
    if len(measurements) != 3:
        raise ValueError("Step-28.8 requires exactly three late measurements")
    features: list[float] = []
    source_y_mm: list[float] = []
    for measurement in measurements:
        point_ratio = float(measurement["point_count_ratio"])
        height_drift_mm = float(measurement["height_drift_mm"])
        source_y_mm.append(float(measurement["lateral_estimate_mm"]))
        features.extend(
            [point_ratio - 1.0, height_drift_mm, abs(height_drift_mm)]
        )
    vectors = (
        features,
        model["feature_mean"],
        model["feature_scale"],
        model["coefficients"],
    )
    if not all(np.all(np.isfinite(np.asarray(vector, dtype=float))) for vector in vectors):
        raise ValueError("Step-28.8 model input or coefficient is non-finite")
    normalized = (
        np.asarray(features, dtype=float)
        - np.asarray(model["feature_mean"], dtype=float)
    ) / np.asarray(model["feature_scale"], dtype=float)
    raw_residual_mm = float(
        normalized @ np.asarray(model["coefficients"], dtype=float)
        + float(model["target_mean"])
    )
    residual_limit_mm = float(
        model["output_bounds"][
            "maximum_absolute_residual_from_step_28_6_fixed_fusion_mm"
        ]
    )
    hull_margin_mm = float(
        model["output_bounds"]["source_y_convex_hull_margin_mm"]
    )
    lower_y_mm = max(
        fixed_fusion_y_mm - residual_limit_mm,
        min(source_y_mm) - hull_margin_mm,
    )
    upper_y_mm = min(
        fixed_fusion_y_mm + residual_limit_mm,
        max(source_y_mm) + hull_margin_mm,
    )
    bounded_y_mm = float(
        np.clip(fixed_fusion_y_mm + raw_residual_mm, lower_y_mm, upper_y_mm)
    )
    record = {
        "schema": "step_28_8_bounded_quality_residual_runtime_v1",
        "model_sha256": STEP_28_8_MODEL_SHA256,
        "feature_order": model["feature_order"],
        "feature_values": [round(value, 9) for value in features],
        "fixed_step_28_6_fusion_y_mm": round(fixed_fusion_y_mm, 6),
        "raw_residual_mm": round(raw_residual_mm, 6),
        "runtime_lower_bound_y_mm": round(lower_y_mm, 6),
        "runtime_upper_bound_y_mm": round(upper_y_mm, 6),
        "bounded_y_mm": round(bounded_y_mm, 6),
        "old_pack_grasp_and_extraction_datum_unchanged": True,
        "new_pack_contact_free_preentry_y_only": True,
        "visual_z_control_authority": False,
        "added_waypoint_hold_or_return": False,
    }
    return bounded_y_mm, record


RENDERER_AA_MODES = {
    "disabled": 0,
    "taa": 1,
    "fxaa": 2,
    "dlss": 3,
    "rtxaa": 4,
}
TAA_REVIEW_ALPHA = 0.25
simulation_config = {
    "headless": ARGS.headless,
    # Render at the requested pixel grid instead of reconstructing the 640x480
    # wrist stream from DLSS Performance's 320x240 internal image.  TAA keeps
    # temporal edge stability without the detector perturbation previously
    # observed with FXAA or DLSS Quality mode.
    "anti_aliasing": RENDERER_AA_MODES[ARGS.renderer_aa],
    # The task is evaluated from exact rigid-body poses.  Motion blur only
    # obscures thin gripper/battery edges in the external review viewport and
    # is therefore kept off for both scientific captures and demonstrations.
    "extra_args": [
        "--/rtx/post/motionblur/enabled=false",
        "--/rtx/post/motionblur/exposureFraction=0.0",
        "--/rtx/post/motionblur/maxBlurDiameterFraction=0.0",
        # Isaac Sim's stock TAA alpha retains roughly ten percent of a moving
        # edge even after the 30-frame empty-bay hold.  Give the current frame
        # more weight so the thin inner fingers settle cleanly while keeping
        # the same TAA colour and edge treatment accepted in the last review.
        f"--/rtx/post/taa/alpha={TAA_REVIEW_ALPHA}",
    ],
}
if ARGS.isolated_kit_cache is not None:
    ARGS.isolated_kit_cache.mkdir(parents=True, exist_ok=True)
    simulation_config["extra_args"].append(
        f"--/app/cachePath={ARGS.isolated_kit_cache.resolve()}"
    )
if ARGS.disable_omni_client:
    simulation_config.setdefault("extra_args", []).append("--/exts/omni.client/enabled=false")
simulation_app = SimulationApp(simulation_config)

# Isaac Sim modules must be imported after SimulationApp is created.
import carb
import numpy as np
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.core.api.robots import Robot
from isaacsim.core.api.sensors import RigidContactView
from isaacsim.core.prims import SingleRigidPrim, SingleXFormPrim
from isaacsim.core.utils.numpy.rotations import quats_to_rot_matrices, rot_matrices_to_quats
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.core.utils.xforms import get_world_pose
from isaacsim.robot_motion.motion_generation import ArticulationKinematicsSolver, LulaKinematicsSolver
from isaacsim.robot_motion.motion_generation.interface_config_loader import (
    load_supported_lula_kinematics_solver_config,
)
from isaacsim.sensors.camera import Camera
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
from tools.run_step_22_5_empty_bay_observation_baseline import (
    detect_empty_bay_aperture,
)
from tools.step_22_6_visual_correction import (
    build_shadow_correction,
    intersect_pixel_ray_with_world_x_plane,
)
from tools.step_22_7_temporal_shadow import TemporalShadowGate
from tools.step_22_10_visual_preentry_gate import (
    aggregate_visual_preentry_correction,
)
from tools.step_23_7_wrist_old_battery_multiview_shadow import (
    write_multiview_shadow_result,
)
from tools.step_28_4_wrist_old_battery_terminal_anchor_consensus import (
    localize_multiview_shadow,
)
from tools.step_23_9_wrist_empty_bay_route_localizer import (
    STEP_24_2_DEPTH_CONTOUR_CALIBRATION as WRIST_EMPTY_BAY_ROUTE_CALIBRATION_PATH,
    localize_wrist_empty_bay,
)
from steps.experiments.step_26_2_limited_preentry_arbiter import (
    arbitrate_limited_preentry,
)
from tools.step_26_3_runtime_limited_control import (
    infer_runtime_records,
    load_frozen_limited_model,
)

# SimulationApp forwards command-line defaults before the RTX settings schema
# is fully registered.  Reassert the live values after startup so the review
# viewport cannot silently retain motion blur.
_rtx_settings = carb.settings.get_settings()
_rtx_settings.set("/rtx/post/motionblur/enabled", False)
_rtx_settings.set("/rtx/post/motionblur/exposureFraction", 0.0)
_rtx_settings.set("/rtx/post/motionblur/maxBlurDiameterFraction", 0.0)
_rtx_settings.set("/rtx/post/taa/alpha", TAA_REVIEW_ALPHA)
print(
    "Review renderer: "
    f"aa={ARGS.renderer_aa}, motion_blur=False, "
    f"taa_current_frame_alpha={_rtx_settings.get('/rtx/post/taa/alpha')}, "
    f"taa_samples={_rtx_settings.get('/rtx/post/taa/samples')}"
)

ROBOT_PRIM_PATH = "/World/Rizon4"
ROBOT_NAME = "rizon4"
LULA_ROBOT_NAME = "Rizon4"
END_EFFECTOR_FRAME = "flange"
END_EFFECTOR_PRIM_PATH = f"{ROBOT_PRIM_PATH}/flange"
GRIPPER_MODEL_NAME = "ROBOTIQ 2F-85 Adaptive Gripper"
PHYSICAL_GRIPPER_ROOT_PATH = f"{END_EFFECTOR_PRIM_PATH}/ROBOTIQ2F85Adaptive"
OLD_BATTERY_VISUAL_PATH = "/World/OldBattery/OfficialAnafiBatteryVisual"
LOCAL_ROBOTIQ_2F85_USD_PATH = (
    PROJECT_ROOT
    / "assets"
    / "robotiq_2f85"
    / "usd"
    / "robotiq_arg2f_85_imported.usd"
)
LOCAL_ANAFI_BODY_VISUAL_USD_PATH = (
    PROJECT_ROOT
    / "assets"
    / "commercial_drones"
    / "parrot_anafi_ai"
    / "anafi_ai_body_empty_visual.usd"
)
LOCAL_ANAFI_BODY_COLLISION_USD_PATH = (
    LOCAL_ANAFI_BODY_VISUAL_USD_PATH.parent
    / "anafi_ai_body_empty_collision_bay_cutout.usd"
)
LOCAL_ANAFI_BATTERY_VISUAL_USD_PATH = (
    LOCAL_ANAFI_BODY_VISUAL_USD_PATH.parent / "anafi_ai_battery_visual.usd"
)
LOCAL_REALSENSE_VISUAL_USD_PATH = (
    PROJECT_ROOT
    / "assets"
    / "cameras"
    / "realsense_kaya_sample"
    / "usd"
    / "realsense_visual.usd"
)
LOCAL_REALSENSE_MOUNT_VISUAL_USD_PATH = (
    LOCAL_REALSENSE_VISUAL_USD_PATH.parent / "realsense_mount_visual.usd"
)
ANAFI_VISUAL_ROOT_PATH = "/World/AnafiAiBodyVisual"
ANAFI_COLLISION_ROOT_PATH = "/World/AnafiAiBodyCollision"
ANAFI_BODY_LOCAL_MIN = np.array([-0.14477, -0.24893, -0.02120])
ANAFI_BODY_LOCAL_MAX = np.array([0.13035, 0.24891, 0.10052])
ANAFI_BATTERY_VISUAL_LOCAL_MIN = np.array([-0.1770226, -0.0291517, -0.0049070])
ANAFI_BATTERY_VISUAL_LOCAL_MAX = np.array([-0.0114000, 0.0291517, 0.0514000])
ANAFI_BATTERY_VISUAL_LOCAL_CENTER = 0.5 * (
    ANAFI_BATTERY_VISUAL_LOCAL_MIN + ANAFI_BATTERY_VISUAL_LOCAL_MAX
)
ANAFI_BATTERY_VISUAL_SIZE = (
    ANAFI_BATTERY_VISUAL_LOCAL_MAX - ANAFI_BATTERY_VISUAL_LOCAL_MIN
)
ANAFI_WORKCELL_MIN_STATIC_CLEARANCE = 0.050
LEFT_FINGER_PATH = "/World/PhysicalGripper/LeftFinger"
RIGHT_FINGER_PATH = "/World/PhysicalGripper/RightFinger"
GRIPPER_STEM_PATH = f"{END_EFFECTOR_PRIM_PATH}/GripperCylindricalStem"
GRIPPER_MOUNT_PLATE_PATH = f"{END_EFFECTOR_PRIM_PATH}/GripperCylindricalMount"
EYE_IN_HAND_ROOT_PATH = f"{END_EFFECTOR_PRIM_PATH}/EyeInHandRgbd"
EYE_IN_HAND_CAMERA_PATH = f"{EYE_IN_HAND_ROOT_PATH}/Camera"
EYE_IN_HAND_FLANGE_ADAPTER_PATH = f"{EYE_IN_HAND_ROOT_PATH}/FlangeAdapter"
EYE_IN_HAND_MOUNT_PATH = f"{EYE_IN_HAND_ROOT_PATH}/RealSenseMount"
EYE_IN_HAND_MOUNT_ASSET_PATH = f"{EYE_IN_HAND_MOUNT_PATH}/Asset"
EYE_IN_HAND_VISUAL_PATH = f"{EYE_IN_HAND_ROOT_PATH}/RealSenseVisual"
EYE_IN_HAND_VISUAL_ASSET_PATH = f"{EYE_IN_HAND_VISUAL_PATH}/Asset"
EYE_IN_HAND_RESOLUTION = (640, 480)
EYE_IN_HAND_FREQUENCY_HZ = 30
EYE_IN_HAND_CLIPPING_RANGE_M = (0.03, 2.0)
EYE_IN_HAND_FOCAL_LENGTH_API = 1.8
EYE_IN_HAND_HORIZONTAL_APERTURE_API = 3.6
EYE_IN_HAND_COLLISION_ENVELOPE_ENABLED = False
# Fixed flange-to-camera extrinsic.  The camera is kept close to the wrist:
# this shortens the physical adapter and moves the complete visual assembly
# outside the UAV-platform footprint at the low new-battery grasp.
EYE_IN_HAND_TRANSLATION_FLANGE = np.array([-0.055, -0.055, 0.055])
# At the aligned horizontal grasp, the official battery centre is about 79 mm
# along flange -X from the TCP.  Pointing there centres the product rather than
# the gripper palm in the wrist image.
EYE_IN_HAND_LOOK_AT_FLANGE = np.array([-0.0794, 0.010, 0.1996])
# The converted local asset is 0.90 m wide and is displayed at 0.1 scale,
# matching the 90 mm Kaya sample installation.  Its black sensor face is the
# local -Z surface; this measured centre keeps the visible shell behind the
# renderer camera origin so it cannot occlude its own RGB/depth image.
EYE_IN_HAND_VISUAL_SCALE = 0.1
EYE_IN_HAND_VISUAL_FACE_CENTER_LOCAL = np.array(
    [0.00110538, -0.04393765, -0.27711350]
)
EYE_IN_HAND_VISUAL_FACE_BEHIND_OPTICAL_M = 0.006
# The Kaya URDF places its one-piece RealSense bracket 10.6 mm behind and
# 5.9 mm below the camera origin.  Keeping this measured relation makes the
# imported camera and bracket a coherent assembly rather than two hand-placed
# demonstration shapes.
EYE_IN_HAND_MOUNT_FROM_VISUAL_ORIGIN_M = np.array(
    [0.000139, -0.010580, -0.005865]
)
EYE_IN_HAND_MIN_PLATFORM_CLEARANCE_M = 0.005
VISIBLE_ASSEMBLY_MIN_PLATFORM_CLEARANCE_M = 0.003
RELEASED_OLD_BATTERY_MIN_VISIBLE_CLEARANCE_M = 0.0
# Step 23 begins with a read-only fixed-view feasibility probe.  Its optical
# centre remains outside the UAV body and service-platform envelopes, and it
# samples only while the robot is already moving the old pack to recycling.
FIXED_BAY_CAMERA_ROOT_PATH = "/World/FixedBayRgbd"
FIXED_BAY_CAMERA_PATH = f"{FIXED_BAY_CAMERA_ROOT_PATH}/Camera"
FIXED_BAY_CAMERA_RESOLUTION = (640, 480)
FIXED_BAY_CAMERA_CLIPPING_RANGE_M = (0.05, 2.0)
FIXED_BAY_CAMERA_HORIZONTAL_APERTURE_API = 3.6
FIXED_BAY_DETECTOR_DEPTH_RANGE_MM = (500, 750)
FIXED_BAY_DETECTOR_LUMINANCE_MAX = 80.0
FIXED_BAY_DETECTOR_MIN_COMPONENT_AREA_PX = 500
FIXED_BAY_CAMERA_BODY_SIZE_LOCAL_M = np.array([0.090, 0.030, 0.036])
FIXED_BAY_CAMERA_BODY_CENTER_FROM_OPTICAL_LOCAL_M = np.array(
    [0.0, 0.0, -0.018]
)
FIXED_BAY_CAMERA_BODY_PATH = f"{FIXED_BAY_CAMERA_ROOT_PATH}/PhysicalCameraBody"
FIXED_BAY_CAMERA_ARM_PATH = f"{FIXED_BAY_CAMERA_ROOT_PATH}/SupportArm"
FIXED_BAY_CAMERA_POST_PATH = f"{FIXED_BAY_CAMERA_ROOT_PATH}/SupportPost"
FIXED_BAY_CAMERA_FOOT_PATH = f"{FIXED_BAY_CAMERA_ROOT_PATH}/SupportFoot"
FIXED_BAY_PHYSICAL_COMPONENT_PATHS = (
    FIXED_BAY_CAMERA_BODY_PATH,
    FIXED_BAY_CAMERA_ARM_PATH,
    FIXED_BAY_CAMERA_POST_PATH,
    FIXED_BAY_CAMERA_FOOT_PATH,
)
FIXED_BAY_SUPPORT_POST_X_OFFSET_M = -0.080
FIXED_BAY_SUPPORT_POST_SIZE_M = np.array([0.030, 0.030, 0.300])
FIXED_BAY_SUPPORT_ARM_SIZE_M = np.array([0.060, 0.024, 0.024])
FIXED_BAY_SUPPORT_FOOT_SIZE_M = np.array([0.090, 0.100, 0.020])
FIXED_BAY_CAMERA_MIN_DYNAMIC_CLEARANCE_M = 0.010
FIXED_BAY_RUNTIME_EXPECTED_FRAMES = 24
FIXED_BAY_RUNTIME_SAMPLE_INTERVAL_STEPS = 2
# Step 23.1 nominal calibration: raw no-ground-truth entrance-rim centre minus
# the independently projected CAD mouth centre.  Runtime code reads only this
# frozen calibration constant, never the audit target.
FIXED_BAY_NOMINAL_PIXEL_BIAS_UV = np.array([-0.5, -9.0])
# Historical Step 22.4 pose retained for archived experiments only.  It is not
# present in the active controller sequence.
EMPTY_BAY_REAR_CAMERA_POSITION_WORLD = np.array([0.260, -0.250, 0.350])
# Step 23.9 route candidate.  Unlike the rejected Step 22.4/22.12 excursion,
# this optical centre stays beside the recycle-to-new-battery corridor.  Its
# corresponding flange target rises directly from the released old pack and
# then continues to the new pack without a return segment.
WRIST_EMPTY_BAY_ROUTE_CAMERA_POSITION_WORLD = np.array([0.220, -0.150, 0.420])
EYE_IN_HAND_AUDIT_STATES = {
    "approach_old": "old_battery_pregrasp_observation",
    "align_old": "old_battery_alignment",
    "align_new": "new_battery_alignment",
}
WRIST_OLD_APPROACH_STREAM_START_STEP = 20
WRIST_OLD_APPROACH_STREAM_INTERVAL_STEPS = 10
WRIST_OLD_APPROACH_STREAM_MAX_FRAMES = 24
WRIST_EMPTY_BAY_ROUTE_STATES = {
    "open_old": (10, 10, 8),
    "retreat_recycle": (20, 20, 12),
    "approach_new": (30, 30, 18),
}
WRIST_EMPTY_BAY_OBSERVATION_LABEL = "wrist_empty_bay_route_observation"
WRIST_EMPTY_BAY_RUNTIME_EXPECTED_FRAMES = 24
# The Step 24.2 subpixel depth contour removes the integer-pixel branch seen
# under sub-millimetre body translation.  Step 27.2 retains the strict ten-frame
# temporal/consensus gate and extends only the final convergence window by six
# physics frames.  This gives GUI RTX transients time to recover without adding
# an observation waypoint, a return segment, or any contact-phase correction.
WRIST_EMPTY_BAY_RUNTIME_START_STABLE_STEP = 5
WRIST_EMPTY_BAY_ROUTE_STABLE_STEPS = 29
WRIST_EMPTY_BAY_CONSENSUS_RESIDUAL_MAX_M = 0.0005
WRIST_OLD_GRASP_MAX_CORRECTION_COMPONENT_M = 0.0015
WRIST_OLD_GRASP_MAX_CORRECTION_NORM_M = 0.0020
WRIST_OLD_EMPTY_BAY_FUSION_MAX_DISAGREEMENT_M = 0.0005
GRIPPER_PALM_BODY_PATH = "/World/PhysicalGripper/PalmBody"
GRIPPER_FIXED_JOINT_PATH = "/World/PhysicalGripper/FlangeFixedJoint"
OLD_BATTERY_TRANSPORT_JOINT_PATH = (
    "/World/PhysicalGripper/OldBatteryTransportFixedJoint"
)
LEFT_SLIDE_PATH = "/World/PhysicalGripper/LeftSlide"
RIGHT_SLIDE_PATH = "/World/PhysicalGripper/RightSlide"
ROBOTIQ_VISUAL_ROOT_JOINT_PATH = f"{PHYSICAL_GRIPPER_ROOT_PATH}/root_joint"
ROBOTIQ_VISUAL_LEFT_PATHS = [
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/left_outer_knuckle",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/left_outer_finger",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/left_inner_finger",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/left_inner_finger_pad",
]
ROBOTIQ_VISUAL_RIGHT_PATHS = [
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/right_inner_knuckle",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/right_outer_knuckle",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/right_outer_finger",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/right_inner_finger",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/right_inner_finger_pad",
]
ROBOTIQ_VISUAL_LEFT_PAD_DEFAULT_Y = -0.0461807549
ROBOTIQ_VISUAL_RIGHT_PAD_DEFAULT_Y = 0.0461807549

# Keep the stable convex collider, but place its grasp faces on the original
# ANAFI battery shell.  Only the height stays inset; the visible model and the
# physical contact planes now agree in the horizontal grasp direction.
BATTERY_SIZE = np.array(
    [
        float(ANAFI_BATTERY_VISUAL_SIZE[0]),
        float(ANAFI_BATTERY_VISUAL_SIZE[1]),
        0.044,
    ]
)
BATTERY_MASS = 0.366
BATTERY_CENTER_Z = BATTERY_SIZE[2] / 2.0
# The pad centre is 163 mm behind the ANAFI asset origin.  At the seated pose
# this keeps the complete 20 mm pad on the factory battery's exposed rear zone
# and leaves about 5 mm to the hidden guide mouth (about 8 mm to the body lip).
BATTERY_GRASP_POINT_OFFSET = np.array([-0.0687887, 0.0, 0.0])
BATTERY_GRASP_POINT_Z_OFFSET = 0.0
INSERTION_AXIS = np.array([1.0, 0.0, 0.0])
REMOVAL_AXIS = -INSERTION_AXIS
NOMINAL_BATTERY_BAY_POSITION = np.array([0.500, -0.250, 0.320])
BAY_BODY_TRANSLATION_WORLD_M = (
    np.asarray(ARGS.bay_body_translation_error_mm, dtype=float) / 1000.0
)
ACTUAL_BATTERY_BAY_POSITION = (
    NOMINAL_BATTERY_BAY_POSITION + BAY_BODY_TRANSLATION_WORLD_M
)
NOMINAL_ANAFI_CARRIER_ROOT_POSITION = (
    NOMINAL_BATTERY_BAY_POSITION - ANAFI_BATTERY_VISUAL_LOCAL_CENTER
)
ACTUAL_ANAFI_CARRIER_ROOT_POSITION = (
    ACTUAL_BATTERY_BAY_POSITION - ANAFI_BATTERY_VISUAL_LOCAL_CENTER
)
NOMINAL_ANAFI_BODY_WORLD_MIN = (
    NOMINAL_ANAFI_CARRIER_ROOT_POSITION + ANAFI_BODY_LOCAL_MIN
)
ANAFI_BODY_WORLD_MIN = (
    ACTUAL_ANAFI_CARRIER_ROOT_POSITION + ANAFI_BODY_LOCAL_MIN
)
ANAFI_BODY_WORLD_MAX = (
    ACTUAL_ANAFI_CARRIER_ROOT_POSITION + ANAFI_BODY_LOCAL_MAX
)
PRE_ENTRY_STANDOFF = 0.160
FULL_EXTRACTION_STROKE = 0.210
PRE_ENTRY_BATTERY_POSITION = (
    NOMINAL_BATTERY_BAY_POSITION - INSERTION_AXIS * PRE_ENTRY_STANDOFF
)
EXTRACTED_BATTERY_POSITION = (
    NOMINAL_BATTERY_BAY_POSITION - INSERTION_AXIS * FULL_EXTRACTION_STROKE
)

# The original guide/clip remains visible in the official body CAD.  These
# inset named proxies provide deterministic force decomposition and a compliant
# front stop without inventing a second visible battery box.
BAY_BASE_CONTACT_STIFFNESS = 20_000.0
BAY_BASE_CONTACT_DAMPING = 250.0
BATTERY_BAY_CLEARANCE = 0.002
BATTERY_BAY_WALL_THICKNESS = 0.006
BATTERY_BAY_GUIDE_LENGTH = 0.132
BATTERY_BAY_GUIDE_CENTER_X = 0.5 * (
    ANAFI_BODY_WORLD_MIN[0]
    + ACTUAL_BATTERY_BAY_POSITION[0]
    + BATTERY_SIZE[0] / 2.0
)
BATTERY_BAY_GUIDE_ENTRY_X = ANAFI_BODY_WORLD_MIN[0]
NOMINAL_BATTERY_BAY_GUIDE_ENTRY_X = NOMINAL_ANAFI_BODY_WORLD_MIN[0]
BATTERY_BAY_STOP_INNER_X = (
    ACTUAL_BATTERY_BAY_POSITION[0]
    + BATTERY_SIZE[0] / 2.0
    + BATTERY_BAY_CLEARANCE
)
BATTERY_BAY_GUIDE_HEIGHT = BATTERY_BAY_GUIDE_LENGTH
BATTERY_BAY_CHAMFER_HEIGHT = 0.010
BATTERY_BAY_CHAMFER_OUTSET = 0.008
BATTERY_BAY_RAIL_HEIGHT = 0.004
BATTERY_BAY_RAIL_WIDTH = 0.004
BATTERY_BAY_LATCH_HEIGHT = 0.006
BATTERY_BAY_LATCH_WIDTH = 0.004
SERVICE_PLATFORM_TOP_Z = 0.250
SERVICE_PLATFORM_SIZE = np.array([0.38, 0.58, SERVICE_PLATFORM_TOP_Z])
SERVICE_PLATFORM_POSITION = np.array([0.59, -0.25, SERVICE_PLATFORM_TOP_Z / 2.0])
LATCH_ACTUATOR_PATH = "/World/BatteryLatchActuator"
LATCH_ACTUATOR_RETRACTED = np.array([0.438, -0.250, 0.278])
LATCH_ACTUATOR_PRESSED = LATCH_ACTUATOR_RETRACTED + np.array([0.0, 0.0, 0.010])

RECYCLE_TRAY_TOP_Z = 0.055
RECYCLE_TRAY_SIZE = np.array([0.19, 0.13, RECYCLE_TRAY_TOP_Z])
RECYCLE_RELEASE_CLEARANCE = 0.0010
RECYCLE_RELEASE_MAX_LINEAR_SPEED = 0.001
RECYCLE_RELEASE_STABLE_STEPS = 30
RECYCLE_RELEASE_WINDOW_STEPS = 30
RECYCLE_SUPPORTED_XY_SETTLE_TOLERANCE = 0.005
RECYCLE_DESCENT_XY_MAX_STEP = 0.00030
RECYCLE_POSITION = np.array([0.30, 0.16, BATTERY_CENTER_Z + RECYCLE_TRAY_TOP_Z])
NEW_BATTERY_STAND_TOP_Z = 0.055
NEW_BATTERY_STAND_SIZE = np.array([0.19, 0.13, NEW_BATTERY_STAND_TOP_Z])
NEW_BATTERY_POSITION = np.array([0.55, 0.16, BATTERY_CENTER_Z + NEW_BATTERY_STAND_TOP_Z])
PRE_INSERTION_CLEARANCE = 0.140
PRE_INSERTION_MIN_BOTTOM_CLEARANCE = 0.020
BAY_TOP_SAFE_BOTTOM_CLEARANCE = 0.020
ENTRY_HOVER_BOTTOM_CLEARANCE = PRE_ENTRY_STANDOFF
OLD_EXTRACTION_CLEAR_BOTTOM_CLEARANCE = 0.050
OLD_EXTRACTION_UP_STEP = 0.00035
BAY_GUIDE_TOP_Z = (
    ACTUAL_BATTERY_BAY_POSITION[2] + BATTERY_SIZE[2] / 2.0
)
BAY_CONTACT_PATHS = [
    "/World/BatteryBay/YMinusGuide",
    "/World/BatteryBay/YPlusGuide",
    "/World/BatteryBay/ZMinusGuide",
    "/World/BatteryBay/ZPlusGuide",
]
BAY_CONTACT_LABELS = [
    "y_minus_guide",
    "y_plus_guide",
    "z_minus_guide",
    "z_plus_guide",
]
CONTACT_COMPONENT_LABELS = [
    "base",
    "left_finger",
    "right_finger",
    *BAY_CONTACT_LABELS,
]
BAY_BASE_PATH = "/World/BatteryBay/InsertionStop"

# Distance from the Rizon flange to the ROBOTIQ 2F Adaptive proxy fingertip center.
FLANGE_TO_GRIP_POINT_OFFSET = 0.20
APPROACH_CLEARANCE = 0.12
NEW_BATTERY_TRANSIT_CENTER_Z = (
    PRE_ENTRY_BATTERY_POSITION[2] + APPROACH_CLEARANCE
)
EMPTY_BAY_SAFE_DEPART_FLANGE_POSITION = np.array([0.300, 0.080, 0.560])
OLD_RECYCLE_SAFE_CLEARANCE = 0.180
POSITION_TOLERANCE = 0.008
REQUIRED_STABLE_STEPS = 12
RENDER_REVIEW_STABLE_STEPS = 30
STATE_TIMEOUT_STEPS = 900
STATE_TIMEOUT_BY_STATE = {
    "release_latch": 600,
    "extract_old": 8000,
    "lift_old": 1800,
    "transfer_old": 3000,
    "descend_recycle": 1800,
    "clear_old_recycle_safe": 1800,
    "observe_empty_bay_route": 1500,
    "depart_empty_bay_safe": 1200,
    "lift_new": 1800,
    "transfer_new": 7000,
    "descend_bay": 1800,
    "force_insert_new": 6500,
}
VISUAL_SHADOW_EXPECTED_FRAMES = 24
VISUAL_SHADOW_STREAM_SAMPLE_INTERVAL_STEPS = 2
VISUAL_SHADOW_UNCERTAINTY_M = 0.0015
VISUAL_PREENTRY_MAX_CORRECTION_M = 0.003
NEW_BATTERY_TRANSIT_MAX_ANGLE_RAD = np.deg2rad(2.0)
NEW_BATTERY_TRANSIT_RECOVERY_MAX_ANGLE_RAD = np.deg2rad(3.0)
NEW_BATTERY_TRANSIT_RECOVERY_STEPS = 30
NEW_BATTERY_PREENTRY_INITIAL_MAX_ANGLE_RAD = np.deg2rad(1.0)
VISUAL_SHADOW_MODEL_PATH = (
    PROJECT_ROOT / "results/step_22_5_view_bias_calibration.json"
)
ROBOTIQ_VISUAL_APERTURE_DEADBAND_M = 0.00010
ROBOTIQ_VISUAL_APERTURE_MAX_STEP_M = 0.00080
# The lab gripper was measured at about 9 cm maximum opening, so the current
# model is treated as a Robotiq 2F-85.  The battery and fingertip geometry are
# still not final, so the collision pads remain parameterized.
GRIPPER_OPEN_APERTURE = 0.085
GRIPPER_FAST_APERTURE = 0.070
# Two millimetres of no-load overtravel models one millimetre of rubber-pad
# compression on each side.  Contact with the battery stops the real pads.
GRIPPER_CLOSED_APERTURE = float(ANAFI_BATTERY_VISUAL_SIZE[1] - 0.002)
FINGER_THICKNESS = 0.012
# The collision proxy represents the replaceable fingertip pads, not the full
# adaptive linkage.  Keeping this shorter than the 40 mm battery height lets the
# gripper hold the upper side faces while the battery bottom seats in the bay,
# which matches a realistic access-slot design and avoids impossible fingertip
# penetration into the battery box.
FINGER_LENGTH = 0.032
FINGER_WIDTH = 0.020
GRIPPER_PALM_LOCAL_Z = 0.165
GRIPPER_STEM_LOCAL_Z = 0.080
# The 28 mm visual mount plate starts exactly at the robot flange plane and
# overlaps the cylindrical stem by 6 mm.  Its previous centre at 22 mm left an
# 8 mm visible air gap between the arm flange and the gripper assembly.
GRIPPER_MOUNT_LOCAL_Z = 0.014
GRIPPER_MOUNT_HEIGHT = 0.028
GRIPPER_STEM_HEIGHT = 0.116
GRIPPER_SLIDE_LOCAL_Z = 0.035
GRIPPER_COMMAND_STEPS = 90
GRIPPER_ALIGN_STEPS = 30
ROBOTIQ_2F85_MIN_WIDTH = 0.0
ROBOTIQ_2F85_MAX_WIDTH = 0.085
ROBOTIQ_2F85_DEFAULT_SPEED = 0.020
ROBOTIQ_2F85_DEFAULT_FORCE = 235.0
ROBOTIQ_2F85_MAX_COMMAND_FORCE = 235.0
# Full rated force is needed only while the installed pack is released from
# the guide.  In free-space old-pack transport, a 0.5 mm width preload at
# 80 N command authority supplies ample friction margin over the 0.366 kg
# weight without keeping the proxy contact at its force limit.
ROBOTIQ_2F85_OLD_TRANSPORT_FORCE = 80.0
ROBOTIQ_2F85_OLD_TRANSPORT_WIDTH = BATTERY_SIZE[1] - 0.0005
ROBOTIQ_INTERFACE_WIDTH_TOLERANCE = 0.001
ROBOTIQ_PAD_DESIGN_COMPRESSION = 0.001
ROBOTIQ_PAD_CONTACT_AREA = FINGER_WIDTH * FINGER_LENGTH
BATTERY_SHELL_STATIC_FRICTION = 0.50
BATTERY_SHELL_DYNAMIC_FRICTION = 0.40
ROBOTIQ_PAD_STATIC_FRICTION = 0.80
ROBOTIQ_PAD_DYNAMIC_FRICTION = 0.65
ROBOTIQ_PAD_NOMINAL_FRICTION_COEFFICIENT = BATTERY_SHELL_STATIC_FRICTION
ROBOTIQ_GRASP_WIDTH_MARGIN = 0.010
GRASP_SLIP_MAX_SAFE = 0.006
BATTERY_SEATED_Z_TOLERANCE = 0.001
BATTERY_SEATED_XY_TOLERANCE = 0.001
BATTERY_SEATED_YAW_TOLERANCE = np.deg2rad(0.5)
BATTERY_CLOSED_LOOP_TOLERANCE = 0.0015
BATTERY_CLOSED_LOOP_STABLE_STEPS = 12
BATTERY_CLOSED_LOOP_MAX_STEP = 0.003
BATTERY_YAW_TOLERANCE = np.deg2rad(0.2)
OLD_RECYCLE_UPRIGHT_TOLERANCE = np.deg2rad(0.3)
BATTERY_YAW_MAX_STEP = np.deg2rad(1.0)
AXIAL_FORCE_TARGET = 5.0
AXIAL_FORCE_TOLERANCE = 2.0
AXIAL_FORCE_FILTER_ALPHA = 0.10
AXIAL_FORCE_STABLE_STEPS = 5
AXIAL_FORCE_MAX_SAFE = 30.0
AXIAL_FREE_SPACE_MAX_DOWN_STEP = 0.00010
AXIAL_CONTACT_MAX_DOWN_STEP = 0.000002
HORIZONTAL_INSERT_FREE_ADVANCE_STEP = 0.00020
HORIZONTAL_INSERT_LATERAL_MAX_STEP = 0.00050
HORIZONTAL_INSERT_NEAR_SEAT_DISTANCE = 0.004
HORIZONTAL_INSERT_NEAR_SEAT_ADVANCE_STEP = 0.00005
# The guide provides 2 mm nominal Y/Z clearance.  Step 27 keeps the geometric
# crossing gate at zero clearance and the sustained-force gate unchanged, but
# narrows the pre-contact warning band: the former 1.5 mm guard could freeze a
# fully contact-free insertion (1.36 mm measured clearance, 0 N lateral force)
# after a valid visual correction.  The 0.8/1.1 mm hysteresis still arrests
# axial progress well before a guide boundary while avoiding that false stop.
HORIZONTAL_INSERT_CLEARANCE_GUARD = 0.0008
# The wrist-corrected nominal path can recover from a sub-0.8 mm transient to
# a stable ~1.0 mm centred clearance.  Requiring 1.1 mm made that protective
# hold irreversible even after Y/Z centering had succeeded.  A 0.9 mm release
# retains positive hysteresis and remains far above the zero-crossing hard
# failure boundary.
HORIZONTAL_INSERT_CLEARANCE_RELEASE = 0.0009
HORIZONTAL_INSERT_CLEARANCE_RETREAT_THRESHOLD = 0.0005
HORIZONTAL_INSERT_CLEARANCE_RETREAT_STEP = 0.00002
HORIZONTAL_INSERT_CONTACT_ADVANCE_STEP = 0.000060
HORIZONTAL_INSERT_FIRST_CONTACT_THRESHOLD = 0.5
HORIZONTAL_INSERT_CONTACT_UNLOAD_THRESHOLD = 8.0
HORIZONTAL_INSERT_CONTACT_ONSET_UNLOAD_THRESHOLD = 1.0
HORIZONTAL_INSERT_CONTACT_UNLOAD_STEP = 0.00050
HORIZONTAL_INSERT_FIRST_CONTACT_TRANSITION_STEPS = 30
HORIZONTAL_INSERT_RECONTACT_FREE_STEPS = 12
HORIZONTAL_INSERT_FINAL_BRAKE_AXIAL_ERROR = -0.00100
HORIZONTAL_INSERT_FINAL_CRAWL_STEP = 0.000030
HORIZONTAL_INSERT_FINAL_CRAWL_SETTLE_STEPS = 12
HORIZONTAL_INSERT_CONTACT_QUALIFIED_PEAK_FORCE = 1.0
HORIZONTAL_INSERT_CONTACT_QUALIFIED_AXIAL_TOLERANCE = 0.001
HORIZONTAL_INSERT_CONTACT_QUALIFIED_STABLE_STEPS = 30
HORIZONTAL_INSERT_DLS_DAMPING = 0.02
HORIZONTAL_INSERT_DLS_MAX_JOINT_STEP = 0.0020
AXIAL_ADMITTANCE_MAX_UP_STEP = 0.00015
AXIAL_ADMITTANCE_MASS = 2.0
AXIAL_ADMITTANCE_DAMPING = 80.0
AXIAL_ADMITTANCE_STIFFNESS = 0.0
AXIAL_ADMITTANCE_DT = 1.0 / 60.0
AXIAL_ADMITTANCE_MAX_VELOCITY = 0.006
AXIAL_ADMITTANCE_MAX_STEP = 0.00012
AXIAL_ADMITTANCE_FORCE_DEADBAND = 0.15
# The compliant base starts with a continuous millinewton-scale response.  Use
# a 5 mN onset threshold so that the controller leaves the fixed-reference
# pre-contact crawl before the material is appreciably compressed.  This is
# only a phase-switch threshold; the 5 N target and 30 N hard limit are intact.
AXIAL_FIRST_CONTACT_THRESHOLD = 0.005
AXIAL_FIRST_CONTACT_TRANSITION_STEPS = 10
AXIAL_FIRST_CONTACT_UNLOAD_THRESHOLD = 8.0
AXIAL_CONTACT_ONSET_UNLOAD_THRESHOLD = 1.0
AXIAL_CONTACT_ONSET_FILTER_RELEASE = 1.0
AXIAL_FIRST_CONTACT_UP_STEP = 0.00015
AXIAL_FIRST_CONTACT_DESCENT_VELOCITY = -0.00020
AXIAL_PRECONTACT_BOTTOM_HEIGHT = 0.0025
AXIAL_PRECONTACT_VELOCITY_FILTER_ALPHA = 0.20
AXIAL_PRECONTACT_MAX_DESCENT_VELOCITY = -0.00030
AXIAL_PRECONTACT_DOWN_STEP = 0.000002
AXIAL_PRECONTACT_SETTLE_STEPS = 12
GRIPPER_BAY_CONTACT_MAX_SAFE = 1.0
ANAFI_CARRIER_CONTACT_MAX_SAFE = 1.0
OLD_EXTRACTION_MAX_CENTER_ERROR = 0.003
OLD_EXTRACTION_WALL_FORCE_MAX_SAFE = 5.0
OLD_EXTRACTION_SUPPORT_FORCE_MAX_SAFE = 20.0
OLD_EXTRACTION_PRECENTER_STABLE_STEPS = 20
OLD_EXTRACTION_PRECENTER_POSITION_TOLERANCE = 0.0008
OLD_EXTRACTION_PRECENTER_ANGLE_TOLERANCE = np.deg2rad(0.10)
OLD_EXTRACTION_PRECENTER_CLEARANCE = 0.00035
OLD_EXTRACTION_CENTERING_MAX_STEP = 0.00008
OLD_EXTRACTION_UPRIGHT_MAX_STEP = np.deg2rad(0.10)
OLD_EXTRACTION_CLEARANCE_GUARD = 0.00030
OLD_EXTRACTION_CLEARANCE_RELEASE = 0.00040
GUIDE_COLLISION_REST_OFFSET = 0.00050
GUIDE_COLLISION_CONTACT_OFFSET = 0.001
GUIDE_INITIAL_REST_OFFSET = 0.00005
OLD_EXTRACTION_TARGET_BOTTOM_CLEARANCE = 0.00080
OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP = 0.015
OLD_EXTRACTION_LOAD_TRANSFER_SUPPORT_FORCE = 7.0
OLD_EXTRACTION_LOAD_TRANSFER_LIFT = 0.0010
OLD_EXTRACTION_LOAD_TRANSFER_LIFT_STEP = 0.00008
OLD_EXTRACTION_SUPPORT_FORCE_RELEASE = 14.0
OLD_EXTRACTION_SUPPORT_FORCE_MOVE = 18.0
OLD_EXTRACTION_SUPPORT_UNLOAD_STEP = 0.00005
OLD_GRASP_MECHANICAL_Y_BIAS = -0.0030
OLD_GRASP_MECHANICAL_ROLL_BIAS = np.deg2rad(-0.45)
# Step 27 removes the earlier 2 mm TGS-overlap allowance.  The pack is designed
# to slide on the lower guide, so an explicit 10 micrometre numerical contact
# tolerance remains; this is three orders below the previous allowance and is
# not a visible geometric penetration.  Y wall clearance stays strictly gated.
GUIDE_SOLVER_PENETRATION_MAX_SAFE = 0.00001
# Measured deterministic XY displacement caused by opening the physical fingers.
# The pre-release target is biased in the opposite direction so that the battery
# settles at the bay center after contact forces disappear.
NEW_BATTERY_RELEASE_SHIFT = np.zeros(2)
INSERTION_ENTRY_BIAS = np.zeros(2)

# The flange local +Z points down in the world at this orientation.
TOOL_DOWN_ORIENTATION = euler_angles_to_quat(np.array([0.0, np.pi, 0.0]))


def tool_position_for_object(object_center: np.ndarray, clearance: float = 0.0) -> np.ndarray:
    """Return flange position with fingertips on the upper cassette grip zone."""
    result = object_center.copy() + BATTERY_GRASP_POINT_OFFSET
    result[2] += BATTERY_GRASP_POINT_Z_OFFSET + FLANGE_TO_GRIP_POINT_OFFSET + clearance
    return result


def xy_perturbation_mm(values: tuple[float, float]) -> np.ndarray:
    """Return a 3D position offset from a 2D millimeter perturbation."""
    return np.array([values[0], values[1], 0.0], dtype=float) * 0.001


def yaw_orientation(degrees: float) -> np.ndarray:
    """Return a world orientation quaternion with only a yaw perturbation."""
    return euler_angles_to_quat(np.array([0.0, 0.0, np.deg2rad(degrees)]))


def print_regression_configuration() -> None:
    print(
        "Regression configuration: "
        f"old_xy_mm={tuple(ARGS.old_battery_xy_mm)}, "
        f"new_xy_mm={tuple(ARGS.new_battery_xy_mm)}, "
        f"old_yaw_deg={ARGS.old_battery_yaw_deg:.3f}, "
        f"new_yaw_deg={ARGS.new_battery_yaw_deg:.3f}, "
        f"battery_mass={ARGS.battery_mass:.3f} kg, "
        f"friction_scale={ARGS.friction_scale:.3f}, "
        "bay_body_translation_error_mm="
        f"{tuple(ARGS.bay_body_translation_error_mm)}"
    )


def validate_static_workcell_layout() -> None:
    """Verify service stations remain outside the audited carrier envelope."""
    carrier_min_xy = ANAFI_BODY_WORLD_MIN[:2]
    carrier_max_xy = ANAFI_BODY_WORLD_MAX[:2]

    def rectangle_clearance(center_xy: np.ndarray, size_xy: np.ndarray) -> float:
        station_min = center_xy - size_xy / 2.0
        station_max = center_xy + size_xy / 2.0
        gap_x = max(
            float(carrier_min_xy[0] - station_max[0]),
            float(station_min[0] - carrier_max_xy[0]),
            0.0,
        )
        gap_y = max(
            float(carrier_min_xy[1] - station_max[1]),
            float(station_min[1] - carrier_max_xy[1]),
            0.0,
        )
        if gap_x == 0.0 and gap_y == 0.0:
            return 0.0
        return float(np.hypot(gap_x, gap_y))

    recycle_clearance = rectangle_clearance(
        RECYCLE_POSITION[:2], RECYCLE_TRAY_SIZE[:2]
    )
    new_stand_clearance = rectangle_clearance(
        NEW_BATTERY_POSITION[:2], NEW_BATTERY_STAND_SIZE[:2]
    )
    exposed_grip_x = (
        ACTUAL_BATTERY_BAY_POSITION[0]
        + BATTERY_GRASP_POINT_OFFSET[0]
    )
    body_grip_clearance = ANAFI_BODY_WORLD_MIN[0] - (
        exposed_grip_x + FINGER_WIDTH / 2.0
    )
    if body_grip_clearance < 0.005:
        raise RuntimeError(
            "ANAFI rear grip zone has less than 5 mm body clearance: "
            f"{body_grip_clearance * 1000.0:.2f} mm"
        )
    if min(recycle_clearance, new_stand_clearance) < ANAFI_WORKCELL_MIN_STATIC_CLEARANCE:
        raise RuntimeError(
            "A battery service station overlaps the ANAFI workcell envelope: "
            f"recycle={recycle_clearance * 1000.0:.1f} mm, "
            f"new={new_stand_clearance * 1000.0:.1f} mm"
        )
    print(
        "STATIC_LAYOUT_AUDIT: PASS "
        f"rear_grip_body_clearance_mm={body_grip_clearance * 1000.0:.2f} "
        f"recycle_carrier_clearance_mm={recycle_clearance * 1000.0:.1f} "
        f"new_stand_carrier_clearance_mm={new_stand_clearance * 1000.0:.1f} "
        f"carrier_xy_min={np.round(carrier_min_xy, 4)} "
        f"carrier_xy_max={np.round(carrier_max_xy, 4)}"
    )


def battery_model_summary() -> dict[str, float]:
    """Return the active battery/bay parameters used by the controller.

    Step 20 keeps the battery as a parameterized engineering-equivalent pack
    because the final UAV and battery pack are not fixed yet.  Centralizing
    these values makes the simulation assumptions explicit and gives a
    checklist for replacing the model with a real battery CAD/measurement set.
    """
    return {
        "battery_visual_length_m": float(ANAFI_BATTERY_VISUAL_SIZE[0]),
        "battery_visual_width_m": float(ANAFI_BATTERY_VISUAL_SIZE[1]),
        "battery_visual_height_m": float(ANAFI_BATTERY_VISUAL_SIZE[2]),
        "battery_proxy_length_m": float(BATTERY_SIZE[0]),
        "battery_proxy_width_m": float(BATTERY_SIZE[1]),
        "battery_proxy_height_m": float(BATTERY_SIZE[2]),
        "battery_mass_kg": float(ARGS.battery_mass),
        "battery_grasp_offset_x_m": float(BATTERY_GRASP_POINT_OFFSET[0]),
        "bay_clearance_m": float(BATTERY_BAY_CLEARANCE),
        "bay_guide_height_m": float(BATTERY_BAY_GUIDE_HEIGHT),
        "bay_chamfer_height_m": float(BATTERY_BAY_CHAMFER_HEIGHT),
        "bay_chamfer_outset_m": float(BATTERY_BAY_CHAMFER_OUTSET),
        "bay_rail_height_m": float(BATTERY_BAY_RAIL_HEIGHT),
        "bay_latch_height_m": float(BATTERY_BAY_LATCH_HEIGHT),
        "bay_base_contact_stiffness_n_m": float(BAY_BASE_CONTACT_STIFFNESS),
        "bay_base_contact_damping_ns_m": float(BAY_BASE_CONTACT_DAMPING),
        "preentry_bottom_clearance_m": float(ENTRY_HOVER_BOTTOM_CLEARANCE),
        "old_extraction_bottom_clearance_m": float(OLD_EXTRACTION_CLEAR_BOTTOM_CLEARANCE),
        "seat_lateral_tolerance_m": float(BATTERY_SEATED_XY_TOLERANCE),
        "seat_axial_tolerance_m": float(BATTERY_SEATED_Z_TOLERANCE),
        "seat_yaw_tolerance_rad": float(BATTERY_SEATED_YAW_TOLERANCE),
        "grasp_slip_limit_m": float(GRASP_SLIP_MAX_SAFE),
        "nominal_bay_x_m": float(NOMINAL_BATTERY_BAY_POSITION[0]),
        "nominal_bay_y_m": float(NOMINAL_BATTERY_BAY_POSITION[1]),
        "nominal_bay_z_m": float(NOMINAL_BATTERY_BAY_POSITION[2]),
        "actual_bay_x_m": float(ACTUAL_BATTERY_BAY_POSITION[0]),
        "actual_bay_y_m": float(ACTUAL_BATTERY_BAY_POSITION[1]),
        "actual_bay_z_m": float(ACTUAL_BATTERY_BAY_POSITION[2]),
    }


def quaternion_yaw(quaternion: np.ndarray) -> float:
    """Return world-frame yaw from a scalar-first quaternion."""
    w, x, y, z = quaternion
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def battery_bay_clearance_yz(position: np.ndarray, quaternion: np.ndarray) -> tuple[float, float, float]:
    """Return minimum YZ clearance from the pack to the horizontal guide."""
    rotation = quats_to_rot_matrices(quaternion)
    local_half = 0.5 * BATTERY_SIZE
    projected_half_y = float(np.abs(rotation[1, :]) @ local_half)
    projected_half_z = float(np.abs(rotation[2, :]) @ local_half)
    inner_y = local_half[1] + BATTERY_BAY_CLEARANCE
    inner_z = local_half[2] + BATTERY_BAY_CLEARANCE
    delta = (
        np.asarray(position[1:3])
        - ACTUAL_BATTERY_BAY_POSITION[1:3]
    )
    clearance_y = inner_y - abs(float(delta[0])) - projected_half_y
    clearance_z = inner_z - abs(float(delta[1])) - projected_half_z
    return min(clearance_y, clearance_z), clearance_y, clearance_z


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Multiply scalar-first quaternions."""
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ]
    )


def quaternion_conjugate(quaternion: np.ndarray) -> np.ndarray:
    """Return the conjugate of a scalar-first unit quaternion."""
    quaternion = np.asarray(quaternion, dtype=float)
    return np.array(
        [quaternion[0], -quaternion[1], -quaternion[2], -quaternion[3]],
        dtype=float,
    )


def step_24_robustness_perturbation() -> dict[str, object]:
    """Return the bounded Step 24.3 perturbation contract for this run."""

    mount_translation = np.asarray(
        ARGS.wrist_mount_translation_error_mm,
        dtype=float,
    )
    mount_rpy = np.asarray(ARGS.wrist_mount_rpy_error_deg, dtype=float)
    hand_eye_translation = np.asarray(
        ARGS.hand_eye_translation_error_mm,
        dtype=float,
    )
    hand_eye_rpy = np.asarray(ARGS.hand_eye_rpy_error_deg, dtype=float)
    bay_body_translation = np.asarray(
        ARGS.bay_body_translation_error_mm,
        dtype=float,
    )
    delay_ms = float(ARGS.wrist_observation_delay_ms)
    active = bool(
        np.any(mount_translation)
        or np.any(mount_rpy)
        or np.any(hand_eye_translation)
        or np.any(hand_eye_rpy)
        or np.any(bay_body_translation)
        or delay_ms != 0.0
    )
    return {
        "stage": 7,
        "step": "24.3",
        "experiment_sampling": {
            "seed": (
                None
                if ARGS.robustness_sample_seed < 0
                else int(ARGS.robustness_sample_seed)
            ),
            "perturbation_values_are_explicit_cli_inputs": True,
            "controller_randomness_injected": False,
        },
        "active": active,
        "physical_mount_translation_error_mm": mount_translation.tolist(),
        "physical_mount_rpy_error_deg": mount_rpy.tolist(),
        "reported_hand_eye_translation_error_mm": (
            hand_eye_translation.tolist()
        ),
        "reported_hand_eye_rpy_error_deg": hand_eye_rpy.tolist(),
        "wrist_observation_delay_ms": delay_ms,
        "actual_bay_body_translation_error_mm": (
            bay_body_translation.tolist()
        ),
        "nominal_battery_bay_position_world_m": (
            NOMINAL_BATTERY_BAY_POSITION.tolist()
        ),
        "actual_battery_bay_position_world_m": (
            ACTUAL_BATTERY_BAY_POSITION.tolist()
        ),
        "error_semantics": {
            "physical_mount": (
                "changes the rendered camera pose relative to the flange"
            ),
            "reported_hand_eye": (
                "changes only the pose stored in the target-free sensor "
                "packet and used by localization"
            ),
            "timestamp_delay": (
                "changes only the observation timestamp presented to the "
                "temporal failure-closed gate"
            ),
            "bay_body_translation": (
                "moves the rendered ANAFI body, hidden physical guides and "
                "initial old battery while the controller retains the frozen "
                "nominal bay datum; runtime inference receives no actual bay "
                "position"
            ),
        },
    }


def step_24_sensor_packet_perturbation() -> dict[str, object]:
    """Return only sensor-chain perturbations safe for inference packets."""

    mount_translation = np.asarray(
        ARGS.wrist_mount_translation_error_mm,
        dtype=float,
    )
    mount_rpy = np.asarray(ARGS.wrist_mount_rpy_error_deg, dtype=float)
    hand_eye_translation = np.asarray(
        ARGS.hand_eye_translation_error_mm,
        dtype=float,
    )
    hand_eye_rpy = np.asarray(ARGS.hand_eye_rpy_error_deg, dtype=float)
    delay_ms = float(ARGS.wrist_observation_delay_ms)
    return {
        "stage": 7,
        "step": "24.3",
        "experiment_sampling_seed": (
            None
            if ARGS.robustness_sample_seed < 0
            else int(ARGS.robustness_sample_seed)
        ),
        "active_sensor_chain_perturbation": bool(
            np.any(mount_translation)
            or np.any(mount_rpy)
            or np.any(hand_eye_translation)
            or np.any(hand_eye_rpy)
            or delay_ms != 0.0
        ),
        "physical_mount_translation_error_mm": (
            mount_translation.tolist()
        ),
        "physical_mount_rpy_error_deg": mount_rpy.tolist(),
        "reported_hand_eye_translation_error_mm": (
            hand_eye_translation.tolist()
        ),
        "reported_hand_eye_rpy_error_deg": hand_eye_rpy.tolist(),
        "wrist_observation_delay_ms": delay_ms,
        "environment_pose_truth_included": False,
    }


def step_24_local_error_quaternion(rpy_error_deg: tuple[float, ...]) -> np.ndarray:
    """Return a scalar-first local-frame perturbation quaternion."""

    quaternion = np.asarray(
        euler_angles_to_quat(
            np.deg2rad(np.asarray(rpy_error_deg, dtype=float))
        ),
        dtype=float,
    )
    return quaternion / np.linalg.norm(quaternion)


def step_24_reported_camera_pose(
    actual_world_position_m: np.ndarray,
    actual_world_orientation_wxyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply reported hand-eye error without changing rendered geometry."""

    actual_position = np.asarray(actual_world_position_m, dtype=float)
    actual_orientation = np.asarray(
        actual_world_orientation_wxyz,
        dtype=float,
    )
    actual_orientation /= np.linalg.norm(actual_orientation)
    actual_rotation = quats_to_rot_matrices(actual_orientation)
    translation_error_camera_m = (
        np.asarray(ARGS.hand_eye_translation_error_mm, dtype=float)
        / 1000.0
    )
    rotation_error = step_24_local_error_quaternion(
        ARGS.hand_eye_rpy_error_deg
    )
    reported_position = (
        actual_position + actual_rotation @ translation_error_camera_m
    )
    reported_orientation = quaternion_multiply(
        actual_orientation,
        rotation_error,
    )
    reported_orientation /= np.linalg.norm(reported_orientation)
    return reported_position, reported_orientation


def limited_orientation_step(
    current: np.ndarray,
    target: np.ndarray,
    max_angle: float,
) -> tuple[np.ndarray, float]:
    """Slerp at most ``max_angle`` toward a scalar-first target quaternion."""

    current_q = np.asarray(current, dtype=float)
    target_q = np.asarray(target, dtype=float)
    current_q /= np.linalg.norm(current_q)
    target_q /= np.linalg.norm(target_q)
    dot = float(np.dot(current_q, target_q))
    if dot < 0.0:
        target_q = -target_q
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    angle = 2.0 * float(np.arccos(dot))
    if angle <= max_angle or angle < 1e-9:
        return target_q, angle
    fraction = max_angle / angle
    omega = float(np.arccos(dot))
    sin_omega = float(np.sin(omega))
    if abs(sin_omega) < 1e-9:
        stepped = (1.0 - fraction) * current_q + fraction * target_q
    else:
        stepped = (
            np.sin((1.0 - fraction) * omega) / sin_omega * current_q
            + np.sin(fraction * omega) / sin_omega * target_q
        )
    stepped /= np.linalg.norm(stepped)
    return stepped, angle


def nominal_contact_arm(label: str) -> np.ndarray:
    """Return a nominal contact moment arm in the battery local frame.

    Isaac's aggregate contact-force matrix used here gives force components but
    not per-contact positions.  For step-19 diagnostics we therefore estimate an
    equivalent wrench from known bay/finger geometry and the battery center.
    This is a diagnostic approximation, not a replacement for a real 6-axis
    force/torque sensor.
    """
    half_x = BATTERY_SIZE[0] / 2.0
    half_y = BATTERY_SIZE[1] / 2.0
    half_z = BATTERY_SIZE[2] / 2.0
    if label == "base":
        return INSERTION_AXIS * half_x
    if label == "left_finger":
        return np.array([0.0, half_y, 0.0])
    if label == "right_finger":
        return np.array([0.0, -half_y, 0.0])
    if label == "x_minus":
        return np.array([-half_x, 0.0, 0.0])
    if label == "x_plus":
        return np.array([half_x, 0.0, 0.0])
    if label == "x_minus_chamfer":
        return np.array([-half_x, 0.0, half_z])
    if label == "x_plus_chamfer":
        return np.array([half_x, 0.0, half_z])
    if label.startswith("y_minus"):
        x_sign = -1.0 if "_left" in label else 1.0
        z = half_z if "chamfer" in label else 0.0
        if "_rail" in label:
            z = -half_z
        return np.array([x_sign * 0.5 * half_x, -half_y, z])
    if label.startswith("y_plus"):
        x_sign = -1.0 if "_left" in label else 1.0
        z = half_z if "chamfer" in label else 0.0
        if "_rail" in label:
            z = -half_z
        return np.array([x_sign * 0.5 * half_x, half_y, z])
    if label.startswith("z_minus"):
        return np.array([0.0, 0.0, -half_z])
    if label.startswith("z_plus"):
        return np.array([0.0, 0.0, half_z])
    if label == "latch_x_minus":
        return np.array([-half_x, 0.0, 0.5 * half_z])
    if label == "latch_x_plus":
        return np.array([half_x, 0.0, 0.5 * half_z])
    return np.zeros(3)


def limited_upright_correction(quaternion: np.ndarray, max_angle: float) -> tuple[np.ndarray, float]:
    """Return a bounded world-frame rotation that drives an object to identity orientation."""
    normalized = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    error = np.array([normalized[0], -normalized[1], -normalized[2], -normalized[3]])
    if error[0] < 0.0:
        error = -error
    angle = 2.0 * float(np.arccos(np.clip(error[0], -1.0, 1.0)))
    if angle < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]), 0.0
    axis_norm = float(np.linalg.norm(error[1:]))
    if axis_norm < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]), angle
    step = min(angle, max_angle)
    axis = error[1:] / axis_norm
    return np.concatenate(([np.cos(step / 2.0)], axis * np.sin(step / 2.0))), angle


def limited_level_correction(quaternion: np.ndarray, max_angle: float) -> tuple[np.ndarray, float]:
    """Return a bounded world rotation that levels roll/pitch while preserving yaw.

    A battery placed on the recycle marker only needs its local vertical axis
    aligned with world Z; unlike insertion, its yaw is unconstrained.
    """
    rotation = quats_to_rot_matrices(np.asarray(quaternion, dtype=float))
    local_z_world = rotation[:, 2]
    world_z = np.array([0.0, 0.0, 1.0])
    angle = float(np.arccos(np.clip(np.dot(local_z_world, world_z), -1.0, 1.0)))
    if angle < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]), 0.0
    axis = np.cross(local_z_world, world_z)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]), angle
    step = min(angle, max_angle)
    axis /= axis_norm
    return np.concatenate(([np.cos(step / 2.0)], axis * np.sin(step / 2.0))), angle


def add_demo_lighting() -> None:
    """Add bright neutral lighting focused on the gripper workspace."""
    stage = get_current_stage()
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(700.0)
    dome.CreateColorAttr(Gf.Vec3f(0.95, 0.97, 1.0))

    key = UsdLux.SphereLight.Define(stage, "/World/Lights/GripperKey")
    key.CreateIntensityAttr(35000.0)
    key.CreateRadiusAttr(0.25)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
    SingleXFormPrim("/World/Lights/GripperKey").set_world_pose(
        position=np.array([0.75, -0.15, 0.95])
    )

    fill = UsdLux.SphereLight.Define(stage, "/World/Lights/GripperFill")
    fill.CreateIntensityAttr(18000.0)
    fill.CreateRadiusAttr(0.20)
    fill.CreateColorAttr(Gf.Vec3f(0.85, 0.92, 1.0))
    SingleXFormPrim("/World/Lights/GripperFill").set_world_pose(
        position=np.array([0.15, 0.35, 0.60])
    )


def add_official_anafi_battery_visual(battery_path: str) -> None:
    """Attach Parrot's separated factory battery mesh to an unscaled rigid root."""
    if not LOCAL_ANAFI_BATTERY_VISUAL_USD_PATH.is_file():
        raise FileNotFoundError(
            f"ANAFI battery visual USD not found: {LOCAL_ANAFI_BATTERY_VISUAL_USD_PATH}"
        )
    visual_path = f"{battery_path}/OfficialAnafiBatteryVisual"
    asset_path = f"{visual_path}/Asset"
    stage = get_current_stage()
    wrapper = UsdGeom.Xform.Define(stage, visual_path)
    add_reference_to_stage(str(LOCAL_ANAFI_BATTERY_VISUAL_USD_PATH), asset_path)
    wrapper.AddTranslateOp().Set(
        Gf.Vec3d(
            *[
                float(value)
                for value in -ANAFI_BATTERY_VISUAL_LOCAL_CENTER
            ]
        )
    )
    visual_prim = wrapper.GetPrim()
    visual_prim.SetCustomDataByKey("source", "Parrot ANAFI Ai official STEP battery assembly")
    visual_prim.SetCustomDataByKey(
        "physicsAuthority", "invisible sibling inset cuboid"
    )


def add_physical_anafi_battery(
    world: World,
    *,
    battery_path: str,
    name: str,
    position: np.ndarray,
    orientation: np.ndarray,
    mass: float,
    physics_material: PhysicsMaterial,
) -> SingleRigidPrim:
    """Create one visible factory mesh over one invisible collision proxy.

    The earlier DynamicCuboid root was itself rendered while the official
    battery mesh was rendered as its child.  Their coincident X/Y faces caused
    depth fighting, and contact-solver micromotion of the proxy looked like a
    blurred or shaking battery.  An unscaled rigid Xform root now owns an
    invisible collider and a single official visual sibling.
    """
    stage = get_current_stage()
    UsdGeom.Xform.Define(stage, battery_path)
    FixedCuboid(
        prim_path=f"{battery_path}/PhysicsProxy",
        name=f"{name}_physics_proxy",
        translation=np.zeros(3),
        size=1.0,
        scale=BATTERY_SIZE,
        visible=False,
        physics_material=physics_material,
    )
    add_official_anafi_battery_visual(battery_path)
    return world.scene.add(
        SingleRigidPrim(
            prim_path=battery_path,
            name=name,
            position=position,
            orientation=orientation,
            mass=mass,
        )
    )


def add_anafi_ai_carrier() -> list[str]:
    """Load the official empty body and its simplified static collision mesh."""
    for path in (LOCAL_ANAFI_BODY_VISUAL_USD_PATH, LOCAL_ANAFI_BODY_COLLISION_USD_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"ANAFI body asset not found: {path}")

    add_reference_to_stage(str(LOCAL_ANAFI_BODY_VISUAL_USD_PATH), ANAFI_VISUAL_ROOT_PATH)
    add_reference_to_stage(str(LOCAL_ANAFI_BODY_COLLISION_USD_PATH), ANAFI_COLLISION_ROOT_PATH)
    SingleXFormPrim(ANAFI_VISUAL_ROOT_PATH).set_world_pose(
        position=ACTUAL_ANAFI_CARRIER_ROOT_POSITION
    )
    SingleXFormPrim(ANAFI_COLLISION_ROOT_PATH).set_world_pose(
        position=ACTUAL_ANAFI_CARRIER_ROOT_POSITION
    )

    stage = get_current_stage()
    collision_root = stage.GetPrimAtPath(ANAFI_COLLISION_ROOT_PATH)
    collision_paths: list[str] = []
    for prim in Usd.PrimRange(collision_root):
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr().Set(True)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("none")
            collision_paths.append(str(prim.GetPath()))
    if not collision_paths:
        raise RuntimeError("ANAFI collision asset contains no mesh")
    UsdGeom.Imageable(collision_root).MakeInvisible()
    print(
        "ANAFI Ai carrier configured: "
        f"official_empty_body={LOCAL_ANAFI_BODY_VISUAL_USD_PATH.name}, "
        f"static_collision_meshes={len(collision_paths)}, "
        f"actual_root={np.round(ACTUAL_ANAFI_CARRIER_ROOT_POSITION, 5)}, "
        f"nominal_root={np.round(NOMINAL_ANAFI_CARRIER_ROOT_POSITION, 5)}"
    )
    return collision_paths


def add_anafi_horizontal_guides(
    world: World, stop_contact_material: PhysicsMaterial
) -> list[str]:
    """Create hidden +X guide/stop proxies aligned with the official bay."""
    cx = BATTERY_BAY_GUIDE_CENTER_X
    cy = ACTUAL_BATTERY_BAY_POSITION[1]
    cz = ACTUAL_BATTERY_BAY_POSITION[2]
    wall = BATTERY_BAY_WALL_THICKNESS
    inner_y = BATTERY_SIZE[1] / 2.0 + BATTERY_BAY_CLEARANCE
    inner_z = BATTERY_SIZE[2] / 2.0 + BATTERY_BAY_CLEARANCE
    guide_length = BATTERY_BAY_GUIDE_LENGTH
    proxy_color = np.array([0.16, 0.22, 0.30])

    world.scene.add(
        FixedCuboid(
            prim_path=BAY_BASE_PATH,
            name="anafi_insertion_stop",
            position=np.array([BATTERY_BAY_STOP_INNER_X + wall / 2.0, cy, cz]),
            scale=np.array([wall, 2.0 * inner_y, 2.0 * inner_z]),
            color=proxy_color,
            physics_material=stop_contact_material,
        )
    )
    for label, sign in (("YMinusGuide", -1.0), ("YPlusGuide", 1.0)):
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/BatteryBay/{label}",
                name=f"anafi_{label.lower()}",
                position=np.array([cx, cy + sign * (inner_y + wall / 2.0), cz]),
                scale=np.array([guide_length, wall, 2.0 * inner_z + 2.0 * wall]),
                color=proxy_color,
            )
        )
    for label, sign in (("ZMinusGuide", -1.0), ("ZPlusGuide", 1.0)):
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/BatteryBay/{label}",
                name=f"anafi_{label.lower()}",
                position=np.array([cx, cy, cz + sign * (inner_z + wall / 2.0)]),
                scale=np.array([guide_length, 2.0 * inner_y, wall]),
                color=proxy_color,
            )
        )

    for collision_path in BAY_CONTACT_PATHS:
        collision_prim = get_current_stage().GetPrimAtPath(collision_path)
        collision_api = PhysxSchema.PhysxCollisionAPI.Apply(collision_prim)
        collision_api.CreateRestOffsetAttr().Set(
            GUIDE_INITIAL_REST_OFFSET
        )
        collision_api.CreateContactOffsetAttr().Set(
            GUIDE_COLLISION_CONTACT_OFFSET
        )

    world.scene.add(
        FixedCuboid(
            prim_path="/World/AnafiServicePlatform",
            name="anafi_service_platform",
            position=SERVICE_PLATFORM_POSITION,
            scale=SERVICE_PLATFORM_SIZE,
            color=np.array([0.12, 0.14, 0.17]),
        )
    )
    latch = UsdGeom.Cube.Define(get_current_stage(), LATCH_ACTUATOR_PATH)
    latch.CreateSizeAttr(1.0)
    latch.CreateDisplayColorAttr([Gf.Vec3f(0.92, 0.48, 0.08)])
    latch_xform = UsdGeom.XformCommonAPI(latch)
    latch_xform.SetTranslate(Gf.Vec3d(*[float(value) for value in LATCH_ACTUATOR_RETRACTED]))
    latch_xform.SetScale(Gf.Vec3f(0.016, 0.012, 0.010))
    latch.GetPrim().SetCustomDataByKey(
        "role", "hidden kinematic release-button actuator proxy"
    )
    # The official ANAFI asset does not expose the latch's internal mechanism.
    # This cube drives only the abstract release event; showing it as a
    # free-floating orange/yellow block is misleading in a formal review.
    # Keep the stateful interface in the stage but never render it.
    UsdGeom.Imageable(latch).MakeInvisible()

    carrier_collision_paths = add_anafi_ai_carrier()
    for collision_path in (BAY_BASE_PATH, *BAY_CONTACT_PATHS):
        set_prim_visible(collision_path, False)
    return ["/World/AnafiServicePlatform", *carrier_collision_paths]


def set_battery_bay_collisions(enabled: bool) -> None:
    root = get_current_stage().GetPrimAtPath("/World/BatteryBay")
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(enabled)


def set_battery_bay_guide_rest_offset(rest_offset: float) -> None:
    """Switch the hidden guide safety envelope at a task-state boundary."""
    for collision_path in BAY_CONTACT_PATHS:
        collision_prim = get_current_stage().GetPrimAtPath(collision_path)
        PhysxSchema.PhysxCollisionAPI.Apply(
            collision_prim
        ).GetRestOffsetAttr().Set(float(rest_offset))


def add_visual_cylinder(
    prim_path: str,
    local_translation: np.ndarray,
    radius: float,
    height: float,
    color: np.ndarray,
    local_orientation: np.ndarray | None = None,
) -> SingleXFormPrim:
    """Create a physics-free cylinder parented under the flange."""
    stage = get_current_stage()
    cylinder = UsdGeom.Cylinder.Define(stage, prim_path)
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateHeightAttr(height)
    cylinder.CreateAxisAttr(UsdGeom.Tokens.z)
    cylinder.CreateDisplayColorAttr([Gf.Vec3f(float(color[0]), float(color[1]), float(color[2]))])
    prim = SingleXFormPrim(prim_path)
    prim.set_local_pose(
        translation=local_translation,
        orientation=local_orientation if local_orientation is not None else np.array([1.0, 0.0, 0.0, 0.0]),
    )
    return prim


def add_visual_cylinder_between(
    prim_path: str,
    start: np.ndarray,
    end: np.ndarray,
    radius: float,
    color: np.ndarray,
) -> None:
    """Create a continuous, physics-free cylindrical adapter between two flange points."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length <= 1.0e-6:
        raise ValueError("Cylinder endpoints must be distinct")
    z_axis = axis / length
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, z_axis))) > 0.95:
        reference = np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(reference, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    orientation = rot_matrices_to_quats(
        np.column_stack((x_axis, y_axis, z_axis))
    )
    add_visual_cylinder(
        prim_path=prim_path,
        local_translation=0.5 * (start + end),
        radius=radius,
        height=length,
        color=color,
        local_orientation=orientation,
    )


def camera_ros_orientation_from_forward_up(
    forward: np.ndarray,
    up_hint: np.ndarray,
) -> np.ndarray:
    """Return a scalar-first quaternion for ROS camera axes (+Z forward, +Y up)."""
    forward = np.asarray(forward, dtype=float)
    forward /= np.linalg.norm(forward)
    up = np.asarray(up_hint, dtype=float)
    up -= float(np.dot(up, forward)) * forward
    up /= np.linalg.norm(up)
    right = np.cross(up, forward)
    right /= np.linalg.norm(right)
    rotation = np.column_stack((right, up, forward))
    return rot_matrices_to_quats(rotation)


def empty_bay_rear_observation_flange_pose() -> tuple[np.ndarray, np.ndarray]:
    """Convert the Step 22.4 desired camera view into a world flange pose."""

    local_forward = EYE_IN_HAND_LOOK_AT_FLANGE - EYE_IN_HAND_TRANSLATION_FLANGE
    local_camera_orientation = camera_ros_orientation_from_forward_up(
        forward=local_forward,
        up_hint=np.array([0.0, 0.0, -1.0]),
    )
    mouth_center = np.array(
        [
            NOMINAL_BATTERY_BAY_GUIDE_ENTRY_X,
            NOMINAL_BATTERY_BAY_POSITION[1],
            NOMINAL_BATTERY_BAY_POSITION[2],
        ]
    )
    camera_position = EMPTY_BAY_REAR_CAMERA_POSITION_WORLD + np.array(
        [0.0, ARGS.rear_camera_dy, ARGS.rear_camera_dz]
    )
    forward = mouth_center - camera_position
    yaw = np.deg2rad(ARGS.rear_camera_yaw_deg)
    pitch = np.deg2rad(ARGS.rear_camera_pitch_deg)
    rotation_z = np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotation_y = np.array(
        [
            [np.cos(pitch), 0.0, np.sin(pitch)],
            [0.0, 1.0, 0.0],
            [-np.sin(pitch), 0.0, np.cos(pitch)],
        ]
    )
    desired_camera_orientation = camera_ros_orientation_from_forward_up(
        forward=rotation_z @ rotation_y @ forward,
        up_hint=np.array([0.0, 0.0, 1.0]),
    )
    desired_camera_rotation = quats_to_rot_matrices(desired_camera_orientation)
    local_camera_rotation = quats_to_rot_matrices(local_camera_orientation)
    flange_rotation = desired_camera_rotation @ local_camera_rotation.T
    flange_position = (
        camera_position
        - flange_rotation @ EYE_IN_HAND_TRANSLATION_FLANGE
    )
    return flange_position, rot_matrices_to_quats(flange_rotation)


def empty_bay_route_observation_flange_pose() -> tuple[np.ndarray, np.ndarray]:
    """Return the Step 23.9 no-return route observation flange pose."""

    local_forward = EYE_IN_HAND_LOOK_AT_FLANGE - EYE_IN_HAND_TRANSLATION_FLANGE
    local_camera_orientation = camera_ros_orientation_from_forward_up(
        forward=local_forward,
        up_hint=np.array([0.0, 0.0, -1.0]),
    )
    mouth_center = np.array(
        [
            NOMINAL_BATTERY_BAY_GUIDE_ENTRY_X,
            NOMINAL_BATTERY_BAY_POSITION[1],
            NOMINAL_BATTERY_BAY_POSITION[2],
        ]
    )
    desired_camera_orientation = camera_ros_orientation_from_forward_up(
        forward=mouth_center - WRIST_EMPTY_BAY_ROUTE_CAMERA_POSITION_WORLD,
        up_hint=np.array([0.0, 0.0, 1.0]),
    )
    desired_camera_rotation = quats_to_rot_matrices(desired_camera_orientation)
    local_camera_rotation = quats_to_rot_matrices(local_camera_orientation)
    flange_rotation = desired_camera_rotation @ local_camera_rotation.T
    flange_position = (
        WRIST_EMPTY_BAY_ROUTE_CAMERA_POSITION_WORLD
        - flange_rotation @ EYE_IN_HAND_TRANSLATION_FLANGE
    )
    return flange_position, rot_matrices_to_quats(flange_rotation)


def add_realsense_visual_model(
    orientation_ros: np.ndarray,
    forward: np.ndarray,
) -> np.ndarray:
    """Attach the rounded RealSense mesh and visible sensor windows behind the optical centre."""
    if not LOCAL_REALSENSE_VISUAL_USD_PATH.is_file():
        raise FileNotFoundError(
            f"RealSense visual USD not found: {LOCAL_REALSENSE_VISUAL_USD_PATH}"
        )
    if not LOCAL_REALSENSE_MOUNT_VISUAL_USD_PATH.is_file():
        raise FileNotFoundError(
            f"RealSense mount visual USD not found: {LOCAL_REALSENSE_MOUNT_VISUAL_USD_PATH}"
        )

    forward = np.asarray(forward, dtype=float)
    forward /= np.linalg.norm(forward)
    camera_rotation = quats_to_rot_matrices(np.asarray(orientation_ros, dtype=float))
    right = camera_rotation[:, 0]
    up = camera_rotation[:, 1]

    # Asset local +X is its 90 mm long axis and local -Z is the black sensor
    # face.  Map them to camera right and forward while retaining a proper
    # right-handed transform.
    visual_rotation = np.column_stack((right, -up, -forward))
    visual_orientation = rot_matrices_to_quats(visual_rotation)
    scaled_face_offset = (
        visual_rotation
        @ (EYE_IN_HAND_VISUAL_FACE_CENTER_LOCAL * EYE_IN_HAND_VISUAL_SCALE)
    )
    face_center = (
        EYE_IN_HAND_TRANSLATION_FLANGE
        - forward * EYE_IN_HAND_VISUAL_FACE_BEHIND_OPTICAL_M
    )
    visual_translation = face_center - scaled_face_offset

    stage = get_current_stage()
    wrapper = UsdGeom.Xform.Define(stage, EYE_IN_HAND_VISUAL_PATH)
    add_reference_to_stage(
        str(LOCAL_REALSENSE_VISUAL_USD_PATH),
        EYE_IN_HAND_VISUAL_ASSET_PATH,
    )
    wrapper.AddTranslateOp().Set(
        Gf.Vec3d(*[float(value) for value in visual_translation])
    )
    wrapper.AddOrientOp().Set(
        Gf.Quatf(
            float(visual_orientation[0]),
            Gf.Vec3f(*[float(value) for value in visual_orientation[1:4]]),
        )
    )
    wrapper.AddScaleOp().Set(
        Gf.Vec3f(
            EYE_IN_HAND_VISUAL_SCALE,
            EYE_IN_HAND_VISUAL_SCALE,
            EYE_IN_HAND_VISUAL_SCALE,
        )
    )
    visual_prim = wrapper.GetPrim()
    visual_prim.SetCustomDataByKey(
        "source",
        "Isaac Sim Kaya sample RealSense mesh; local project copy and USD conversion",
    )
    visual_prim.SetCustomDataByKey(
        "role",
        "demonstration visual shell; independent renderer camera supplies RGB-D",
    )

    mount_translation = (
        visual_translation
        + visual_rotation @ EYE_IN_HAND_MOUNT_FROM_VISUAL_ORIGIN_M
    )
    mount_wrapper = UsdGeom.Xform.Define(stage, EYE_IN_HAND_MOUNT_PATH)
    add_reference_to_stage(
        str(LOCAL_REALSENSE_MOUNT_VISUAL_USD_PATH),
        EYE_IN_HAND_MOUNT_ASSET_PATH,
    )
    mount_wrapper.AddTranslateOp().Set(
        Gf.Vec3d(*[float(value) for value in mount_translation])
    )
    mount_wrapper.AddOrientOp().Set(
        Gf.Quatf(
            float(visual_orientation[0]),
            Gf.Vec3f(*[float(value) for value in visual_orientation[1:4]]),
        )
    )
    mount_wrapper.AddScaleOp().Set(
        Gf.Vec3f(
            EYE_IN_HAND_VISUAL_SCALE,
            EYE_IN_HAND_VISUAL_SCALE,
            EYE_IN_HAND_VISUAL_SCALE,
        )
    )
    mount_prim = mount_wrapper.GetPrim()
    mount_prim.SetCustomDataByKey(
        "source",
        "Isaac Sim Kaya sample nano_chassis_rs_mount; local project copy and USD conversion",
    )
    mount_prim.SetCustomDataByKey(
        "role",
        "one-piece RealSense support bracket attached through the flange adapter",
    )

    # The source mesh has a detailed rounded body and black sensor panel but no
    # visually distinct glass.  Shallow rings and glass disks make the RGB-D
    # layout legible in the demonstration without replacing the source body.
    for name, offset, glass_color in (
        ("LeftInfrared", -0.028, np.array([0.035, 0.075, 0.11])),
        ("Rgb", 0.0, np.array([0.055, 0.18, 0.30])),
        ("RightInfrared", 0.028, np.array([0.035, 0.075, 0.11])),
    ):
        sensor_center = face_center + right * offset
        add_visual_cylinder(
            f"{EYE_IN_HAND_ROOT_PATH}/{name}Ring",
            local_translation=sensor_center + forward * 0.0012,
            radius=0.0065,
            height=0.0016,
            color=np.array([0.025, 0.030, 0.038]),
            local_orientation=orientation_ros,
        )
        add_visual_cylinder(
            f"{EYE_IN_HAND_ROOT_PATH}/{name}Glass",
            local_translation=sensor_center + forward * 0.0022,
            radius=0.0048,
            height=0.0010,
            color=glass_color,
            local_orientation=orientation_ros,
        )
    return mount_translation


class EyeInHandRgbdRig:
    """Mounted RGB-D camera plus compact, reproducible calibration audit."""

    audit_filename = "step_21_eye_in_hand_rgbd_audit.json"

    def __init__(self, camera: Camera) -> None:
        self.camera = camera
        self.records: dict[str, dict[str, object]] = {}
        self.clearance_sample_count = 0
        self.minimum_platform_clearance_m = float("inf")
        self.minimum_clearance_event: dict[str, object] | None = None
        self.visible_assembly_clearance_sample_count = 0
        self.minimum_visible_assembly_platform_clearance_m = float("inf")
        self.minimum_visible_assembly_clearance_event: dict[str, object] | None = None
        self.released_old_battery_clearance_sample_count = 0
        self.minimum_released_old_battery_visible_clearance_m = float("inf")
        self.minimum_released_old_battery_clearance_event: dict[str, object] | None = None
        self.shadow_runtime_records: list[dict[str, object]] = []
        self.shadow_temporal_gate = TemporalShadowGate()
        self.shadow_bias_coefficients: np.ndarray | None = None
        self.wrist_empty_bay_runtime_records: list[
            dict[str, object]
        ] = []
        self.wrist_empty_bay_runtime_rejections: list[
            dict[str, object]
        ] = []
        self.wrist_empty_bay_temporal_gate = TemporalShadowGate()
        self.limited_learned_model: dict[str, object] | None = None
        self.step_28_8_quality_residual_model: dict[str, object] | None = None
        if ARGS.enable_step28_8_quality_residual_preentry:
            self.step_28_8_quality_residual_model = (
                load_step_28_8_quality_residual_model(
                    ARGS.step28_8_quality_residual_model_path
                )
            )
        if ARGS.enable_limited_learned_preentry_control:
            model_path = ARGS.limited_learned_model_path
            if not model_path.is_absolute():
                model_path = PROJECT_ROOT / model_path
            self.limited_learned_model = load_frozen_limited_model(model_path)
        self.visual_preentry_application: dict[str, object] = {
            "requested": bool(
                ARGS.enable_visual_preentry_correction
                or ARGS.enable_wrist_empty_bay_visual_preentry_correction
                or ARGS.enable_step28_safe_bay_datum_arbitration
            ),
            "eligible_tracking_frame_count": 0,
            "aggregation": "median_of_tracking_shadow_suggestions",
            "maximum_correction_norm_mm": (
                VISUAL_PREENTRY_MAX_CORRECTION_M * 1000.0
            ),
            "accepted": False,
            "reason": (
                "pending_runtime_stream"
                if (
                    ARGS.enable_visual_preentry_correction
                    or ARGS.enable_wrist_empty_bay_visual_preentry_correction
                    or ARGS.enable_step28_safe_bay_datum_arbitration
                )
                else "not_requested"
            ),
            "aggregated_correction_world_m": [0.0, 0.0, 0.0],
            "applied_to_contact_free_preentry_control": False,
            "applied_control_correction_world_m": [0.0, 0.0, 0.0],
            "disabled_before_force_insert": True,
            "frozen_world_reference_retained_during_force_insert": False,
        }
        if ARGS.visual_shadow_runtime_output is not None:
            model = json.loads(VISUAL_SHADOW_MODEL_PATH.read_text())
            self.shadow_bias_coefficients = np.asarray(
                model["bias_coefficients_uv"], dtype=float
            )

    @property
    def audit_requested(self) -> bool:
        return ARGS.camera_audit_dir is not None

    @property
    def shadow_runtime_requested(self) -> bool:
        return ARGS.visual_shadow_runtime_output is not None

    @property
    def wrist_empty_bay_runtime_requested(self) -> bool:
        return ARGS.wrist_empty_bay_runtime_output is not None

    def initialize(self) -> None:
        self.camera.initialize()
        # Aperture setters query the render product resolution, so optical
        # calibration is applied only after Camera.initialize() creates it.
        self.camera.set_projection_type("pinhole")
        self.camera.set_focal_length(EYE_IN_HAND_FOCAL_LENGTH_API)
        self.camera.set_horizontal_aperture(EYE_IN_HAND_HORIZONTAL_APERTURE_API)
        self.camera.set_vertical_aperture(
            EYE_IN_HAND_HORIZONTAL_APERTURE_API
            * EYE_IN_HAND_RESOLUTION[1]
            / EYE_IN_HAND_RESOLUTION[0]
        )
        self.camera.set_clipping_range(*EYE_IN_HAND_CLIPPING_RANGE_M)
        self.camera.set_lens_aperture(0.0)
        self.camera.set_focus_distance(0.30)
        self.camera.add_distance_to_image_plane_to_frame()
        local_position, local_orientation = self.camera.get_local_pose(camera_axes="ros")
        intrinsics = np.asarray(self.camera.get_intrinsics_matrix(), dtype=float)
        horizontal_fov_deg = np.rad2deg(
            2.0
            * np.arctan(
                EYE_IN_HAND_RESOLUTION[0] / (2.0 * float(intrinsics[0, 0]))
            )
        )
        print(
            "Eye-in-hand RGB-D configured: "
            f"resolution={EYE_IN_HAND_RESOLUTION[0]}x{EYE_IN_HAND_RESOLUTION[1]}, "
            f"frequency={EYE_IN_HAND_FREQUENCY_HZ} Hz, "
            f"clip={EYE_IN_HAND_CLIPPING_RANGE_M[0]:.2f}-"
            f"{EYE_IN_HAND_CLIPPING_RANGE_M[1]:.1f} m, "
            f"horizontal_fov={horizontal_fov_deg:.1f} deg, "
            f"flange_translation_mm={np.round(np.asarray(local_position) * 1000.0, 1)}, "
            f"flange_quaternion_ros={np.round(np.asarray(local_orientation), 5)}"
        )

    def capture(self, label: str, target_points: dict[str, np.ndarray]) -> dict[str, object]:
        if ARGS.camera_audit_dir is None:
            raise RuntimeError("Camera capture requested without --camera-audit-dir")
        output_dir = ARGS.camera_audit_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        rgba = np.asarray(self.camera.get_rgba())
        depth = np.asarray(self.camera.get_depth(), dtype=np.float32)
        expected_width, expected_height = EYE_IN_HAND_RESOLUTION
        if rgba.shape[:2] != (expected_height, expected_width):
            raise RuntimeError(f"Unexpected RGB frame shape: {rgba.shape}")
        if depth.shape[:2] != (expected_height, expected_width):
            raise RuntimeError(f"Unexpected depth frame shape: {depth.shape}")

        names = list(target_points)
        points = (
            np.asarray([target_points[name] for name in names], dtype=float)
            if names
            else np.empty((0, 3), dtype=float)
        )
        pixels = (
            np.asarray(
                self.camera.get_image_coords_from_world_points(points),
                dtype=float,
            )
            if names
            else np.empty((0, 2), dtype=float)
        )
        homogeneous = np.column_stack((points, np.ones(len(points))))
        view_ros = np.asarray(self.camera.get_view_matrix_ros(), dtype=float)
        camera_points = (view_ros @ homogeneous.T).T
        # Keep the sensor RGB frame free of projected ground-truth marks.
        # Step 22 uses the clean frame as the algorithm input; projected
        # targets are drawn only into a separate audit overlay.
        rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8).copy()
        audit_overlay = rgb.copy()
        projections: dict[str, dict[str, object]] = {}
        all_targets_visible = True
        margin = 24
        for name, pixel, camera_point in zip(names, pixels, camera_points):
            u, v = float(pixel[0]), float(pixel[1])
            in_front = bool(float(camera_point[2]) > EYE_IN_HAND_CLIPPING_RANGE_M[0])
            in_frame = bool(
                np.isfinite(u)
                and np.isfinite(v)
                and margin <= u < expected_width - margin
                and margin <= v < expected_height - margin
            )
            visible = in_front and in_frame
            all_targets_visible = all_targets_visible and visible
            sampled_depth = None
            if in_frame:
                ui, vi = int(round(u)), int(round(v))
                sampled = float(depth[vi, ui])
                if np.isfinite(sampled):
                    sampled_depth = sampled
                color = np.array([255, 55, 45], dtype=np.uint8)
                audit_overlay[max(0, vi - 3) : min(expected_height, vi + 4), ui] = color
                audit_overlay[vi, max(0, ui - 3) : min(expected_width, ui + 4)] = color
            projections[name] = {
                "world_position_m": np.round(points[names.index(name)], 7).tolist(),
                "pixel_uv": [round(u, 3), round(v, 3)],
                "camera_depth_m": round(float(camera_point[2]), 5),
                "sampled_depth_m": None if sampled_depth is None else round(sampled_depth, 5),
                "inside_image_margin": visible,
            }

        valid_depth = np.isfinite(depth) & (depth >= EYE_IN_HAND_CLIPPING_RANGE_M[0]) & (
            depth <= EYE_IN_HAND_CLIPPING_RANGE_M[1]
        )
        valid_depth_fraction = float(np.mean(valid_depth))
        rgb_std = float(np.std(rgb.astype(np.float32)))
        rgb_path = output_dir / f"{label}_rgb.png"
        audit_overlay_path = output_dir / f"{label}_audit_overlay.png"
        depth_path = output_dir / f"{label}_depth_mm.png"
        Image.fromarray(rgb, mode="RGB").save(rgb_path)
        Image.fromarray(audit_overlay, mode="RGB").save(audit_overlay_path)
        depth_mm = np.zeros(depth.shape, dtype=np.uint16)
        depth_mm[valid_depth] = np.clip(
            depth[valid_depth] * 1000.0, 1.0, np.iinfo(np.uint16).max
        ).astype(np.uint16)
        Image.fromarray(depth_mm, mode="I;16").save(depth_path)
        (
            actual_world_position,
            actual_world_orientation,
        ) = self.camera.get_world_pose(camera_axes="ros")
        (
            reported_world_position,
            reported_world_orientation,
        ) = step_24_reported_camera_pose(
            actual_world_position,
            actual_world_orientation,
        )
        sensor_frame_path = output_dir / f"{label}_sensor_frame.json"
        sensor_frame = {
            "schema": "eye_in_hand_rgbd_sensor_frame_v1",
            "label": label,
            "captured_unix_s": round(time.time(), 6),
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "rgb_sha256": hashlib.sha256(rgb_path.read_bytes()).hexdigest(),
            "depth_sha256": hashlib.sha256(depth_path.read_bytes()).hexdigest(),
            "image_size_wh": [expected_width, expected_height],
            "intrinsics_px": np.round(
                np.asarray(self.camera.get_intrinsics_matrix(), dtype=float), 7
            ).tolist(),
            "camera_world_position_m": np.round(
                np.asarray(reported_world_position), 7
            ).tolist(),
            "camera_world_quaternion_ros_wxyz": np.round(
                np.asarray(reported_world_orientation), 7
            ).tolist(),
            "pose_provenance": {
                "actual_rendered_camera_world_position_m": np.round(
                    np.asarray(actual_world_position),
                    7,
                ).tolist(),
                "actual_rendered_camera_world_quaternion_ros_wxyz": np.round(
                    np.asarray(actual_world_orientation),
                    7,
                ).tolist(),
                "reported_pose_used_by_localization": True,
                "step_24_sensor_chain_perturbation": (
                    step_24_sensor_packet_perturbation()
                ),
            },
            "valid_depth_fraction": round(valid_depth_fraction, 6),
            "truth_isolation": {
                "contains_projected_targets": False,
                "contains_runtime_object_pose": False,
                "intended_use": "vision_inference_input",
            },
        }
        sensor_frame_path.write_text(
            json.dumps(sensor_frame, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        record: dict[str, object] = {
            "label": label,
            "rgb_path": str(rgb_path),
            "audit_overlay_path": str(audit_overlay_path),
            "depth_path": str(depth_path),
            "sensor_frame_path": str(sensor_frame_path),
            "rgb_shape": list(rgba.shape),
            "depth_shape": list(depth.shape),
            "rgb_std": round(rgb_std, 4),
            "valid_depth_fraction": round(valid_depth_fraction, 6),
            "camera_world_position_m": np.round(
                np.asarray(actual_world_position),
                7,
            ).tolist(),
            "camera_world_quaternion_ros": np.round(
                np.asarray(actual_world_orientation),
                7,
            ).tolist(),
            "reported_camera_world_position_m": np.round(
                np.asarray(reported_world_position),
                7,
            ).tolist(),
            "reported_camera_world_quaternion_ros": np.round(
                np.asarray(reported_world_orientation),
                7,
            ).tolist(),
            "step_24_robustness_perturbation": (
                step_24_robustness_perturbation()
            ),
            "targets": projections,
            "passed": bool(all_targets_visible and valid_depth_fraction > 0.01 and rgb_std > 2.0),
        }
        self.records[label] = record
        self.write_audit()
        print(
            f"Camera audit {label}: passed={record['passed']}, "
            f"depth_valid={valid_depth_fraction * 100.0:.1f}%, targets="
            + ", ".join(
                f"{name}@({values['pixel_uv'][0]:.1f},{values['pixel_uv'][1]:.1f})"
                for name, values in projections.items()
            )
        )
        return record

    def capture_wrist_empty_bay_runtime_frame(
        self,
        *,
        simulation_time_s: float,
        controller_reference_world_m: np.ndarray,
    ) -> dict[str, object] | None:
        """Process one target-free route-observation RGB-D frame."""

        if not self.wrist_empty_bay_runtime_requested:
            raise RuntimeError("Wrist empty-bay runtime was not requested")
        sequence_id = len(self.wrist_empty_bay_runtime_records)
        attempt_id = (
            sequence_id + len(self.wrist_empty_bay_runtime_rejections)
        )
        label = f"wrist_empty_bay_runtime_{attempt_id:03d}"
        audit_record = self.capture(label, {})
        sensor_frame_path = Path(audit_record["sensor_frame_path"])
        try:
            result, overlay = localize_wrist_empty_bay(
                sensor_frame_path=sensor_frame_path,
                calibration_path=WRIST_EMPTY_BAY_ROUTE_CALIBRATION_PATH,
                controller_reference_world_m=np.asarray(
                    controller_reference_world_m,
                    dtype=float,
                ),
                uncertainty_m=VISUAL_SHADOW_UNCERTAINTY_M,
            )
        except RuntimeError as error:
            rejection = {
                "attempt_id": attempt_id,
                "simulation_time_s": round(simulation_time_s, 6),
                "sensor_frame_path": str(sensor_frame_path.resolve()),
                "rgb_path": audit_record["rgb_path"],
                "depth_path": audit_record["depth_path"],
                "ground_truth_accessed": False,
                "reason": str(error),
                "applied_to_control": False,
                "applied_control_correction_world_m": [0.0, 0.0, 0.0],
            }
            self.wrist_empty_bay_runtime_rejections.append(rejection)
            self.write_wrist_empty_bay_runtime()
            print(
                "Wrist empty-bay runtime "
                f"attempt={attempt_id:02d} rejected; retrying within "
                f"the existing route convergence window: {error}"
            )
            return None
        frame_dir = (
            ARGS.wrist_empty_bay_runtime_output.resolve().parent
            / "wrist_empty_bay_runtime_frames"
        )
        frame_dir.mkdir(parents=True, exist_ok=True)
        overlay_path = frame_dir / f"frame_{sequence_id:03d}_overlay.png"
        overlay.save(overlay_path)
        recommendation = result["recommendation"]
        observation_timestamp_s = (
            simulation_time_s
            - float(ARGS.wrist_observation_delay_ms) / 1000.0
        )
        temporal = self.wrist_empty_bay_temporal_gate.process(
            now_s=simulation_time_s,
            sequence_id=sequence_id,
            observation_timestamp_s=observation_timestamp_s,
            recommendation=recommendation,
        )
        record: dict[str, object] = {
            "sequence_id": sequence_id,
            "simulation_time_s": round(simulation_time_s, 6),
            "observation_timestamp_s": round(
                observation_timestamp_s,
                6,
            ),
            "injected_observation_delay_ms": float(
                ARGS.wrist_observation_delay_ms
            ),
            "sensor_frame_path": str(sensor_frame_path.resolve()),
            "rgb_path": audit_record["rgb_path"],
            "depth_path": audit_record["depth_path"],
            "overlay_path": str(overlay_path.resolve()),
            "rgb_sha256": result["rgb_sha256"],
            "depth_sha256": result["depth_sha256"],
            "ground_truth_accessed": False,
            "detector": result["detector"],
            "ray_plane_distance_scale_m": result[
                "ray_plane_distance_scale_m"
            ],
            "recommendation": recommendation,
            "temporal": temporal,
            "applied_to_control": False,
            "applied_control_correction_world_m": [0.0, 0.0, 0.0],
        }
        self.wrist_empty_bay_runtime_records.append(record)
        self.write_wrist_empty_bay_runtime()
        print(
            "Wrist empty-bay runtime "
            f"frame={sequence_id:02d} "
            f"spatial="
            f"{'accepted' if recommendation['accepted_for_future_contact_free_use'] else 'rejected'} "
            f"temporal={temporal['state']} "
            f"suggestion_yz_mm="
            f"{recommendation['suggested_correction_yz_mm']} "
            "applied_to_control=False"
        )
        return record

    def prepare_wrist_empty_bay_route_correction(self) -> np.ndarray:
        """Aggregate the route stream before the controller leaves the pose."""

        zero = np.zeros(3)
        if not (
            ARGS.enable_wrist_empty_bay_visual_preentry_correction
            or ARGS.enable_step28_safe_bay_datum_arbitration
        ):
            self.write_wrist_empty_bay_runtime()
            return zero
        tracking_records = [
            row
            for row in self.wrist_empty_bay_runtime_records
            if bool(
                row["temporal"]["would_forward_shadow_recommendation"]
            )
            and row["recommendation"][
                "accepted_for_future_contact_free_use"
            ]
        ]
        raw_suggestions = np.asarray(
            [
                row["recommendation"][
                    "suggested_correction_world_m"
                ]
                for row in tracking_records
            ],
            dtype=float,
        )
        if raw_suggestions.shape == (len(tracking_records), 3) and len(
            tracking_records
        ):
            preliminary_median = np.median(raw_suggestions, axis=0)
            consensus_residuals = np.linalg.norm(
                raw_suggestions[:, 1:]
                - preliminary_median[None, 1:],
                axis=1,
            )
            consensus_mask = (
                consensus_residuals
                <= WRIST_EMPTY_BAY_CONSENSUS_RESIDUAL_MAX_M
            )
            suggestions = raw_suggestions[consensus_mask]
        else:
            preliminary_median = np.zeros(3)
            consensus_residuals = np.empty(0)
            consensus_mask = np.zeros(len(tracking_records), dtype=bool)
            suggestions = np.empty((0, 3))
        decision = aggregate_visual_preentry_correction(
            suggestions,
            maximum_correction_norm_m=VISUAL_PREENTRY_MAX_CORRECTION_M,
        )
        accepted = bool(decision["accepted"])
        aggregated = np.asarray(
            decision["applied_control_correction_world_m"],
            dtype=float,
        )
        self.visual_preentry_application = {
            "requested": True,
            "source": "route_integrated_wrist_empty_bay",
            "eligible_tracking_frame_count": int(
                np.count_nonzero(consensus_mask)
            ),
            "raw_tracking_frame_count": len(tracking_records),
            "minimum_tracking_frame_count": decision[
                "minimum_tracking_frame_count"
            ],
            "aggregation": (
                "median_of_depth_contour_consensus_route_suggestions"
            ),
            "consensus_residual_max_mm": (
                WRIST_EMPTY_BAY_CONSENSUS_RESIDUAL_MAX_M * 1000.0
            ),
            "preliminary_median_correction_yz_mm": np.round(
                preliminary_median[1:] * 1000.0,
                4,
            ).tolist(),
            "per_tracking_frame_consensus_residual_mm": np.round(
                consensus_residuals * 1000.0,
                4,
            ).tolist(),
            "consensus_inlier_sequence_ids": [
                int(row["sequence_id"])
                for row, inlier in zip(
                    tracking_records,
                    consensus_mask,
                    strict=True,
                )
                if bool(inlier)
            ],
            "consensus_rejected_sequence_ids": [
                int(row["sequence_id"])
                for row, inlier in zip(
                    tracking_records,
                    consensus_mask,
                    strict=True,
                )
                if not bool(inlier)
            ],
            "maximum_correction_norm_mm": (
                VISUAL_PREENTRY_MAX_CORRECTION_M * 1000.0
            ),
            "accepted": accepted,
            "reason": decision["reason"],
            "candidate_correction_world_m": np.round(
                np.asarray(
                    decision["candidate_correction_world_m"],
                    dtype=float,
                ),
                7,
            ).tolist(),
            "aggregated_correction_world_m": np.round(
                aggregated,
                7,
            ).tolist(),
            "aggregated_correction_yz_mm": np.round(
                aggregated[1:] * 1000.0,
                4,
            ).tolist(),
            "aggregated_correction_norm_mm": round(
                float(np.linalg.norm(aggregated[1:])) * 1000.0,
                4,
            ),
            "applied_to_contact_free_preentry_control": accepted,
            "applied_control_correction_world_m": np.round(
                aggregated if accepted else zero,
                7,
            ).tolist(),
            "disabled_before_force_insert": True,
            "frozen_world_reference_retained_during_force_insert": accepted,
        }
        self.write_wrist_empty_bay_runtime()
        print(
            "Wrist empty-bay pre-entry aggregate: "
            f"accepted={accepted}, "
            f"tracking_frames={len(tracking_records)}, "
            f"consensus_frames={np.count_nonzero(consensus_mask)}, "
            f"correction_yz_mm="
            f"{self.visual_preentry_application['aggregated_correction_yz_mm']}, "
            f"reason={decision['reason']}"
        )
        return aggregated if accepted else zero

    def prepare_limited_learned_preentry_correction(
        self,
        analytical_correction_world_m: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Arbitrate one explicit-opt-in learned Y/Z pre-entry reference."""

        analytical = np.asarray(analytical_correction_world_m, dtype=float)
        if analytical.shape != (3,) or not np.all(np.isfinite(analytical)):
            raise ValueError("Malformed analytical correction before Step-26 arbitration")
        if self.limited_learned_model is None:
            raise RuntimeError("Step-26 learned model was not loaded")
        application = self.visual_preentry_application
        frame_inferences = infer_runtime_records(
            self.limited_learned_model,
            self.wrist_empty_bay_runtime_records,
        )
        arbitration = arbitrate_limited_preentry(
            analytical_accepted=bool(application["accepted"]),
            analytical_correction_yz_mm=analytical[1:] * 1000.0,
            consensus_inlier_sequence_ids=[
                int(value)
                for value in application["consensus_inlier_sequence_ids"]
            ],
            frame_inferences=frame_inferences,
            integration_enabled=True,
        )
        application["step_26_limited_learned_control"] = arbitration
        effective = np.asarray(
            arbitration["effective_preentry_correction_yz_mm"],
            dtype=float,
        )
        correction = np.array([0.0, effective[0], effective[1]]) / 1000.0
        self.write_wrist_empty_bay_runtime()
        print(
            "Step 26 limited learned pre-entry arbitration: "
            f"decision={arbitration['decision']}, "
            f"candidate_yz_mm={arbitration['candidate_learned_correction_yz_mm']}, "
            f"analytical_yz_mm={arbitration['analytical_correction_yz_mm']}, "
            f"effective_yz_mm={arbitration['effective_preentry_correction_yz_mm']}, "
            f"reason={arbitration['reason']}"
        )
        return correction, arbitration

    def wrist_empty_bay_runtime_summary(self) -> dict[str, object]:
        records = self.wrist_empty_bay_runtime_records
        simulation_timestamps = [
            float(row["simulation_time_s"]) for row in records
        ]
        strictly_increasing_timestamps = all(
            later > earlier
            for earlier, later in zip(
                simulation_timestamps,
                simulation_timestamps[1:],
            )
        )
        spatial_accepted_count = sum(
            bool(
                row["recommendation"][
                    "accepted_for_future_contact_free_use"
                ]
            )
            for row in records
        )
        return {
            "frame_count": len(records),
            "spatial_accepted_count": spatial_accepted_count,
            "spatial_rejected_count": len(records) - spatial_accepted_count,
            "spatial_rejected_frames_excluded_from_control": all(
                bool(
                    row["recommendation"][
                        "accepted_for_future_contact_free_use"
                    ]
                )
                or (
                    not bool(row["applied_to_control"])
                    and row["applied_control_correction_world_m"]
                    == [0.0, 0.0, 0.0]
                    and not bool(
                        row["temporal"][
                            "would_forward_shadow_recommendation"
                        ]
                    )
                )
                for row in records
            ),
            "temporal_accepted_count": sum(
                bool(row["temporal"]["temporally_accepted"])
                for row in records
            ),
            "tracking_frame_count": sum(
                row["temporal"]["state"] == "tracking_shadow"
                for row in records
            ),
            "final_temporal_state": (
                None
                if not records
                else records[-1]["temporal"]["state"]
            ),
            "all_per_frame_control_outputs_zero": all(
                not bool(row["applied_to_control"])
                and row["applied_control_correction_world_m"]
                == [0.0, 0.0, 0.0]
                and not bool(row["temporal"]["applied_to_control"])
                for row in records
            ),
            "unique_rgb_frame_count": len(
                {str(row["rgb_sha256"]) for row in records}
            ),
            # Freshness is a timing property, not a requirement for a static
            # scene to contain renderer noise.  Once the observation pose and
            # TAA history settle, several legitimately new sensor frames may
            # be pixel-identical; requiring 24 distinct hashes rewarded the
            # exact temporal shimmer this review is intended to eliminate.
            "strictly_increasing_simulation_timestamps": (
                strictly_increasing_timestamps
            ),
            "fresh_sensor_frame_count": (
                len(records) if strictly_increasing_timestamps else 0
            ),
            "ground_truth_accessed": False,
        }

    def write_wrist_empty_bay_runtime(self) -> Path | None:
        if not self.wrist_empty_bay_runtime_requested:
            return None
        output_path = ARGS.wrist_empty_bay_runtime_output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stage": 7,
            "step": "24.3",
            "schema": "step_24_3_wrist_empty_bay_runtime_v1",
            "method": (
                "route-integrated wrist RGB-D empty-bay observation with "
                "truth-isolated spatial inference, temporal failure-closed "
                "gates and one contact-free aggregate"
            ),
            "ground_truth_accessed": False,
            "calibration": str(
                WRIST_EMPTY_BAY_ROUTE_CALIBRATION_PATH.resolve()
            ),
            "step_24_robustness_perturbation": (
                step_24_robustness_perturbation()
            ),
            "step_24_3_datum_contract": {
                "controller_nominal_bay_position_world_m": (
                    NOMINAL_BATTERY_BAY_POSITION.tolist()
                ),
                "actual_rendered_bay_position_world_m": (
                    ACTUAL_BATTERY_BAY_POSITION.tolist()
                ),
                "actual_position_available_to_runtime_inference": False,
                "visual_correction_axes": ["Y", "Z"],
                "live_visual_disabled_before_contact": True,
                "accepted_world_reference_retained_during_contact": True,
                "subpixel_depth_contour_runtime_input_only": True,
                "environment_translation_used_by_localization": False,
                "old_guide_datum_may_use_installed_pack_visual_proxy": bool(
                    ARGS.enable_wrist_old_bay_datum_correction
                ),
            },
            "route_contract": {
                "sequence": (
                    "open_old -> clear_old_recycle_safe -> "
                    "observe_empty_bay_route -> depart_empty_bay_safe -> "
                    "approach_new"
                ),
                "ordinary_retreat_recycle_replaced": True,
                "released_pack_clearance_segment": (
                    "straight orientation-held vertical lift"
                ),
                "safe_departure_before_approach_new": True,
                "return_segment": False,
                "observation_hold_state": False,
                "observation_frames_taken_during_pose_convergence": True,
            },
            "experimental_preentry_reference_bias_yz_mm": list(
                ARGS.preentry_reference_bias_yz_mm
            ),
            "summary": self.wrist_empty_bay_runtime_summary(),
            "visual_preentry_application": self.visual_preentry_application,
            "rejected_capture_attempts": (
                self.wrist_empty_bay_runtime_rejections
            ),
            "frames": self.wrist_empty_bay_runtime_records,
            "boundary": (
                "The aggregate may modify only the frozen world-frame Y/Z "
                "bay reference. Live visual input stops before contact; "
                "force_insert_new retains the accepted reference while its "
                "Step 24.3 retains the resolution-consistent contact advance "
                "and preserves "
                "the Stage 6 force band and safety gates."
            ),
        }
        output_path.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return output_path

    def wrist_empty_bay_runtime_passed(self) -> bool:
        if not self.wrist_empty_bay_runtime_requested:
            return True
        summary = self.wrist_empty_bay_runtime_summary()
        correction_gate = (
            bool(self.visual_preentry_application["accepted"])
            and bool(
                self.visual_preentry_application[
                    "applied_to_contact_free_preentry_control"
                ]
            )
            if (
                ARGS.enable_wrist_empty_bay_visual_preentry_correction
                or ARGS.enable_step28_safe_bay_datum_arbitration
            )
            else not bool(
                self.visual_preentry_application[
                    "applied_to_contact_free_preentry_control"
                ]
            )
        )
        return bool(
            summary["frame_count"]
            == WRIST_EMPTY_BAY_RUNTIME_EXPECTED_FRAMES
            and summary["spatial_accepted_count"] >= 10
            and summary[
                "spatial_rejected_frames_excluded_from_control"
            ]
            and summary["temporal_accepted_count"] >= 10
            and summary["tracking_frame_count"] >= 10
            and summary["final_temporal_state"] == "tracking_shadow"
            and summary["all_per_frame_control_outputs_zero"]
            and summary["fresh_sensor_frame_count"]
            == WRIST_EMPTY_BAY_RUNTIME_EXPECTED_FRAMES
            and summary["strictly_increasing_simulation_timestamps"]
            and summary["unique_rgb_frame_count"] >= 1
            and correction_gate
        )

    def capture_shadow_runtime_frame(
        self,
        *,
        simulation_time_s: float,
    ) -> dict[str, object]:
        """Run spatial and temporal shadow gates on one live IsaacSim frame."""

        if ARGS.visual_shadow_runtime_output is None:
            raise RuntimeError("Runtime shadow capture was not requested")
        if self.shadow_bias_coefficients is None:
            raise RuntimeError("Runtime shadow bias model was not loaded")

        rgba = np.asarray(self.camera.get_rgba())
        depth = np.asarray(self.camera.get_depth(), dtype=np.float32)
        rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8).copy()
        valid_depth = (
            np.isfinite(depth)
            & (depth >= EYE_IN_HAND_CLIPPING_RANGE_M[0])
            & (depth <= EYE_IN_HAND_CLIPPING_RANGE_M[1])
        )
        depth_mm = np.zeros(depth.shape, dtype=np.uint16)
        depth_mm[valid_depth] = np.clip(
            depth[valid_depth] * 1000.0,
            1.0,
            np.iinfo(np.uint16).max,
        ).astype(np.uint16)

        sequence_id = len(self.shadow_runtime_records)
        frame_dir = (
            ARGS.visual_shadow_runtime_output.resolve().parent
            / "runtime_shadow_frames"
        )
        frame_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = frame_dir / f"frame_{sequence_id:03d}_rgb.png"
        depth_path = frame_dir / f"frame_{sequence_id:03d}_depth_mm.png"
        Image.fromarray(rgb, mode="RGB").save(rgb_path)
        Image.fromarray(depth_mm, mode="I;16").save(depth_path)

        spatial: dict[str, object] | None = None
        detection_error: str | None = None
        try:
            prediction, _, _ = detect_empty_bay_aperture(rgb, depth_mm)
            raw_center = np.asarray(
                prediction["entrance_rim_center_uv"], dtype=float
            )
            camera_offset = np.asarray(
                [ARGS.rear_camera_dy, ARGS.rear_camera_dz], dtype=float
            )
            estimated_bias = (
                np.asarray([1.0, *camera_offset.tolist()])
                @ self.shadow_bias_coefficients
            )
            corrected_center = raw_center - estimated_bias
            intrinsics = np.asarray(
                self.camera.get_intrinsics_matrix(), dtype=float
            )
            camera_position, camera_orientation = self.camera.get_world_pose(
                camera_axes="ros"
            )
            estimated_center, ray_scale = (
                intersect_pixel_ray_with_world_x_plane(
                    pixel_uv=corrected_center,
                    intrinsics_px=intrinsics,
                    camera_position_world_m=np.asarray(camera_position),
                    camera_quaternion_ros_wxyz=np.asarray(
                        camera_orientation
                    ),
                    plane_world_x_m=float(
                        NOMINAL_BATTERY_BAY_GUIDE_ENTRY_X
                    ),
                )
            )
            controller_reference = np.asarray(
                [
                    NOMINAL_BATTERY_BAY_GUIDE_ENTRY_X,
                    NOMINAL_BATTERY_BAY_POSITION[1],
                    NOMINAL_BATTERY_BAY_POSITION[2],
                ]
            )
            controller_reference[1:] += (
                np.asarray(
                    ARGS.preentry_reference_bias_yz_mm,
                    dtype=float,
                )
                / 1000.0
            )
            recommendation = build_shadow_correction(
                estimated_bay_center_world_m=estimated_center,
                controller_reference_world_m=controller_reference,
                corrected_center_uv=corrected_center,
                image_size_wh=EYE_IN_HAND_RESOLUTION,
                uncertainty_m=VISUAL_SHADOW_UNCERTAINTY_M,
                observation_valid=bool(
                    prediction["accepted"]
                    and float(np.mean(valid_depth)) > 0.01
                ),
            )
            spatial = {
                "raw_center_uv": raw_center.tolist(),
                "estimated_bias_uv": np.round(
                    estimated_bias, 4
                ).tolist(),
                "corrected_center_uv": np.round(
                    corrected_center, 4
                ).tolist(),
                "ray_plane_distance_scale_m": round(ray_scale, 7),
                "recommendation": recommendation,
            }
        except Exception as exc:
            recommendation = None
            detection_error = f"{type(exc).__name__}: {exc}"

        temporal = self.shadow_temporal_gate.process(
            now_s=simulation_time_s,
            sequence_id=sequence_id,
            observation_timestamp_s=simulation_time_s,
            recommendation=recommendation,
        )
        record: dict[str, object] = {
            "sequence_id": sequence_id,
            "simulation_time_s": round(simulation_time_s, 6),
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "rgb_std": round(float(np.std(rgb.astype(np.float32))), 4),
            "valid_depth_fraction": round(float(np.mean(valid_depth)), 6),
            "detection_error": detection_error,
            "spatial": spatial,
            "temporal": temporal,
        }
        self.shadow_runtime_records.append(record)
        self.write_shadow_runtime()
        print(
            "Runtime visual shadow "
            f"frame={sequence_id:02d} "
            f"spatial={'accepted' if spatial and spatial['recommendation']['accepted_for_future_contact_free_use'] else 'rejected'} "
            f"temporal={temporal['state']} "
            "applied_to_control=False"
        )
        return record

    def prepare_visual_preentry_correction(self) -> np.ndarray:
        """Aggregate accepted tracking suggestions for one contact-free move."""

        zero = np.zeros(3)
        if not ARGS.enable_visual_preentry_correction:
            self.write_shadow_runtime()
            return zero
        tracking_records = [
            row
            for row in self.shadow_runtime_records
            if bool(
                row["temporal"]["would_forward_shadow_recommendation"]
            )
            and row["spatial"]
            and row["spatial"]["recommendation"][
                "accepted_for_future_contact_free_use"
            ]
        ]
        suggestions = [
            row["spatial"]["recommendation"][
                "suggested_correction_world_m"
            ]
            for row in tracking_records
        ]
        decision = aggregate_visual_preentry_correction(
            suggestions,
            maximum_correction_norm_m=VISUAL_PREENTRY_MAX_CORRECTION_M,
        )
        accepted = bool(decision["accepted"])
        reason = str(decision["reason"])
        aggregated = np.asarray(
            decision["applied_control_correction_world_m"],
            dtype=float,
        )
        self.visual_preentry_application = {
            "requested": True,
            "eligible_tracking_frame_count": len(tracking_records),
            "minimum_tracking_frame_count": decision[
                "minimum_tracking_frame_count"
            ],
            "aggregation": "median_of_tracking_shadow_suggestions",
            "maximum_correction_norm_mm": (
                VISUAL_PREENTRY_MAX_CORRECTION_M * 1000.0
            ),
            "accepted": accepted,
            "reason": reason,
            "candidate_correction_world_m": np.round(
                np.asarray(
                    decision["candidate_correction_world_m"],
                    dtype=float,
                ),
                7,
            ).tolist(),
            "aggregated_correction_world_m": np.round(
                aggregated, 7
            ).tolist(),
            "aggregated_correction_yz_mm": np.round(
                aggregated[1:] * 1000.0, 4
            ).tolist(),
            "aggregated_correction_norm_mm": round(
                float(np.linalg.norm(aggregated[1:])) * 1000.0,
                4,
            ),
            "applied_to_contact_free_preentry_control": accepted,
            "applied_control_correction_world_m": np.round(
                aggregated if accepted else zero, 7
            ).tolist(),
            "disabled_before_force_insert": True,
        }
        self.write_shadow_runtime()
        print(
            "Visual pre-entry aggregate: "
            f"accepted={accepted}, tracking_frames={len(tracking_records)}, "
            f"correction_yz_mm="
            f"{self.visual_preentry_application.get('aggregated_correction_yz_mm')}, "
            f"reason={reason}"
        )
        return aggregated if accepted else zero

    def _shadow_stable_tail_start(self) -> int:
        """Return the first frame after which every spatial result is valid."""

        start = len(self.shadow_runtime_records)
        for index in range(len(self.shadow_runtime_records) - 1, -1, -1):
            row = self.shadow_runtime_records[index]
            accepted = bool(
                row["detection_error"] is None
                and row["spatial"]
                and row["spatial"]["recommendation"][
                    "accepted_for_future_contact_free_use"
                ]
            )
            if not accepted:
                break
            start = index
        return start

    def shadow_runtime_summary(self) -> dict[str, object]:
        stable_tail_start = self._shadow_stable_tail_start()
        stable_tail = self.shadow_runtime_records[stable_tail_start:]
        initial_frames = self.shadow_runtime_records[:stable_tail_start]
        spatial_accepted = sum(
            bool(
                row["spatial"]
                and row["spatial"]["recommendation"][
                    "accepted_for_future_contact_free_use"
                ]
            )
            for row in self.shadow_runtime_records
        )
        temporal_accepted = sum(
            bool(row["temporal"]["temporally_accepted"])
            for row in self.shadow_runtime_records
        )
        all_per_frame_control_zero = all(
            not bool(row["temporal"]["applied_to_control"])
            and row["temporal"]["applied_control_correction_world_m"]
            == [0.0, 0.0, 0.0]
            for row in self.shadow_runtime_records
        )
        aggregate_applied = bool(
            self.visual_preentry_application[
                "applied_to_contact_free_preentry_control"
            ]
        )
        reference_bias_applied = bool(
            np.linalg.norm(
                np.asarray(
                    ARGS.preentry_reference_bias_yz_mm,
                    dtype=float,
                )
            )
            > 0.0
        )
        return {
            "spatial_accepted_count": spatial_accepted,
            "temporal_accepted_count": temporal_accepted,
            "tracking_reached": any(
                row["temporal"]["state"] == "tracking_shadow"
                for row in self.shadow_runtime_records
            ),
            "final_temporal_state": (
                None
                if not self.shadow_runtime_records
                else self.shadow_runtime_records[-1]["temporal"]["state"]
            ),
            "all_detection_calls_succeeded": all(
                row["detection_error"] is None
                for row in self.shadow_runtime_records
            ),
            "warmup_rejected_count": stable_tail_start,
            "stable_tail_start_index": stable_tail_start,
            "stable_tail_frame_count": len(stable_tail),
            "stable_tail_all_detection_succeeded": all(
                row["detection_error"] is None for row in stable_tail
            ),
            "initial_rejections_safely_blocked": all(
                not bool(
                    row["temporal"][
                        "would_forward_shadow_recommendation"
                    ]
                )
                for row in initial_frames
            ),
            "unique_rgb_frame_count": len(
                {
                    str(row["rgb_sha256"])
                    for row in self.shadow_runtime_records
                }
            ),
            "all_per_frame_control_outputs_zero": (
                all_per_frame_control_zero
            ),
            "aggregate_visual_correction_applied": aggregate_applied,
            "all_control_outputs_zero": bool(
                all_per_frame_control_zero
                and not aggregate_applied
                and not reference_bias_applied
            ),
        }

    def write_shadow_runtime(self) -> Path | None:
        if ARGS.visual_shadow_runtime_output is None:
            return None
        output_path = ARGS.visual_shadow_runtime_output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary = self.shadow_runtime_summary()
        step_22_9 = bool(
            ARGS.enable_visual_preentry_correction
            or np.linalg.norm(
                np.asarray(
                    ARGS.preentry_reference_bias_yz_mm,
                    dtype=float,
                )
            )
            > 0.0
        )
        aggregate_applied = bool(
            self.visual_preentry_application[
                "applied_to_contact_free_preentry_control"
            ]
        )
        payload = {
            "stage": 7,
            "step": "22.9" if step_22_9 else "22.8",
            "method": (
                "live IsaacSim RGB-D spatial/temporal stream with bounded "
                "contact-free pre-entry correction"
                if step_22_9
                else "live IsaacSim RGB-D spatial and temporal shadow stream"
            ),
            "ground_truth_accessed": False,
            "controller_target_modified": bool(
                aggregate_applied
                or np.linalg.norm(
                    np.asarray(
                        ARGS.preentry_reference_bias_yz_mm,
                        dtype=float,
                    )
                )
                > 0.0
            ),
            "controller_target_modified_by_visual": aggregate_applied,
            "experimental_preentry_reference_bias_yz_mm": list(
                ARGS.preentry_reference_bias_yz_mm
            ),
            "sample_interval_physics_steps": (
                VISUAL_SHADOW_STREAM_SAMPLE_INTERVAL_STEPS
            ),
            "nominal_stream_frequency_hz": (
                60.0 / VISUAL_SHADOW_STREAM_SAMPLE_INTERVAL_STEPS
            ),
            "model_path": str(VISUAL_SHADOW_MODEL_PATH.resolve()),
            "frame_count": len(self.shadow_runtime_records),
            "summary": summary,
            "visual_preentry_application": (
                self.visual_preentry_application
            ),
            "frames": self.shadow_runtime_records,
            "boundary": (
                "This live stream is logged during the stationary empty-bay "
                "hold. RTX renderer warm-up frames remain in the record and "
                "must be safely blocked before the stable tail reaches "
                "tracking. A Step 22.9 aggregate, when explicitly enabled, "
                "may modify only the outside-mouth pre-entry Y/Z target and "
                "is disabled before force_insert_new."
            ),
        }
        output_path.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return output_path

    def shadow_runtime_passed(self) -> bool:
        if not self.shadow_runtime_requested:
            return True
        expected_frames = (
            VISUAL_SHADOW_EXPECTED_FRAMES
        )
        summary = self.shadow_runtime_summary()
        stable_tail_start = int(summary["stable_tail_start_index"])
        stable_tail = self.shadow_runtime_records[stable_tail_start:]
        return bool(
            len(self.shadow_runtime_records) == expected_frames
            and len(stable_tail) >= 10
            and all(
                row["detection_error"] is None
                and row["spatial"]
                and row["spatial"]["recommendation"][
                    "accepted_for_future_contact_free_use"
                ]
                for row in stable_tail
            )
            and int(summary["temporal_accepted_count"]) >= 10
            and summary["final_temporal_state"] == "tracking_shadow"
            and bool(summary["initial_rejections_safely_blocked"])
            and int(summary["unique_rgb_frame_count"]) == expected_frames
            and bool(summary["all_per_frame_control_outputs_zero"])
            and (
                bool(
                    self.visual_preentry_application[
                        "accepted"
                    ]
                )
                and bool(
                    self.visual_preentry_application[
                        "applied_to_contact_free_preentry_control"
                    ]
                )
                if ARGS.enable_visual_preentry_correction
                else not bool(
                    summary["aggregate_visual_correction_applied"]
                )
            )
        )

    @staticmethod
    def _signed_aabb_clearance(
        first_min: np.ndarray,
        first_max: np.ndarray,
        second_min: np.ndarray,
        second_max: np.ndarray,
    ) -> float:
        """Return positive separation or negative overlap depth for two AABBs."""
        gaps = np.maximum(
            np.maximum(second_min - first_max, first_min - second_max),
            0.0,
        )
        if np.any(gaps > 0.0):
            return float(np.linalg.norm(gaps))
        overlap = np.minimum(first_max, second_max) - np.maximum(first_min, second_min)
        return -float(np.min(overlap))

    def update_platform_clearance(self, controller_state: str) -> None:
        """Audit the complete visible camera assembly against all workcell platforms."""
        stage = get_current_stage()
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_],
            useExtentsHint=False,
        )
        components = {
            "realsense_body": EYE_IN_HAND_VISUAL_PATH,
            "realsense_mount": EYE_IN_HAND_MOUNT_PATH,
            "flange_adapter": EYE_IN_HAND_FLANGE_ADAPTER_PATH,
        }
        targets = {
            "uav_service_platform": (
                SERVICE_PLATFORM_POSITION - 0.5 * SERVICE_PLATFORM_SIZE,
                SERVICE_PLATFORM_POSITION + 0.5 * SERVICE_PLATFORM_SIZE,
            ),
            "recycle_tray": (
                np.array(
                    [RECYCLE_POSITION[0], RECYCLE_POSITION[1], 0.5 * RECYCLE_TRAY_TOP_Z]
                )
                - 0.5 * RECYCLE_TRAY_SIZE,
                np.array(
                    [RECYCLE_POSITION[0], RECYCLE_POSITION[1], 0.5 * RECYCLE_TRAY_TOP_Z]
                )
                + 0.5 * RECYCLE_TRAY_SIZE,
            ),
            "new_battery_stand": (
                np.array(
                    [
                        NEW_BATTERY_POSITION[0],
                        NEW_BATTERY_POSITION[1],
                        0.5 * NEW_BATTERY_STAND_TOP_Z,
                    ]
                )
                - 0.5 * NEW_BATTERY_STAND_SIZE,
                np.array(
                    [
                        NEW_BATTERY_POSITION[0],
                        NEW_BATTERY_POSITION[1],
                        0.5 * NEW_BATTERY_STAND_TOP_Z,
                    ]
                )
                + 0.5 * NEW_BATTERY_STAND_SIZE,
            ),
        }
        self.clearance_sample_count += 1
        for component_name, component_path in components.items():
            prim = stage.GetPrimAtPath(component_path)
            if not prim.IsValid():
                raise RuntimeError(f"Camera clearance component is missing: {component_path}")
            aligned_range = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            component_min = np.asarray(aligned_range.GetMin(), dtype=float)
            component_max = np.asarray(aligned_range.GetMax(), dtype=float)
            for target_name, (target_min, target_max) in targets.items():
                clearance = self._signed_aabb_clearance(
                    component_min,
                    component_max,
                    target_min,
                    target_max,
                )
                if clearance < self.minimum_platform_clearance_m:
                    self.minimum_platform_clearance_m = clearance
                    self.minimum_clearance_event = {
                        "controller_state": controller_state,
                        "component": component_name,
                        "target": target_name,
                        "signed_clearance_m": round(clearance, 7),
                        "component_world_aabb_min_m": np.round(component_min, 7).tolist(),
                        "component_world_aabb_max_m": np.round(component_max, 7).tolist(),
                    }
        # Audit every fourth physics step across the complete task, not only
        # during a named observation state.  A visually unacceptable link or
        # gripper overlap must fail even when the camera audit itself is off.
        if self.clearance_sample_count % 4 != 0:
            return
        robot_root = stage.GetPrimAtPath(ROBOT_PRIM_PATH)
        for prim in Usd.PrimRange(robot_root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            aligned_range = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            mesh_min = np.asarray(aligned_range.GetMin(), dtype=float)
            mesh_max = np.asarray(aligned_range.GetMax(), dtype=float)
            for target_name, (target_min, target_max) in targets.items():
                clearance = self._signed_aabb_clearance(
                    mesh_min,
                    mesh_max,
                    target_min,
                    target_max,
                )
                self.visible_assembly_clearance_sample_count += 1
                if clearance < self.minimum_visible_assembly_platform_clearance_m:
                    self.minimum_visible_assembly_platform_clearance_m = clearance
                    self.minimum_visible_assembly_clearance_event = {
                        "controller_state": controller_state,
                        "mesh": str(prim.GetPath()),
                        "target": target_name,
                        "signed_clearance_m": round(clearance, 7),
                        "mesh_world_aabb_min_m": np.round(mesh_min, 7).tolist(),
                        "mesh_world_aabb_max_m": np.round(mesh_max, 7).tolist(),
                    }

        post_release_states = {
            "clear_old_recycle_safe",
            "observe_empty_bay_route",
            "depart_empty_bay_safe",
            "approach_new",
            "descend_new",
            "align_new",
            "close_new",
            "lift_new",
            "transfer_new",
            "pre_entry_align_new",
            "force_insert_new",
            "open_new",
            "retreat_bay",
            "done",
        }
        if controller_state not in post_release_states:
            return
        old_visual = stage.GetPrimAtPath(OLD_BATTERY_VISUAL_PATH)
        if not old_visual.IsValid():
            raise RuntimeError(
                f"Released old-battery visual is missing: {OLD_BATTERY_VISUAL_PATH}"
            )
        old_range = cache.ComputeWorldBound(old_visual).ComputeAlignedRange()
        old_min = np.asarray(old_range.GetMin(), dtype=float)
        old_max = np.asarray(old_range.GetMax(), dtype=float)
        for prim in Usd.PrimRange(robot_root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            aligned_range = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            mesh_min = np.asarray(aligned_range.GetMin(), dtype=float)
            mesh_max = np.asarray(aligned_range.GetMax(), dtype=float)
            clearance = self._signed_aabb_clearance(
                mesh_min,
                mesh_max,
                old_min,
                old_max,
            )
            self.released_old_battery_clearance_sample_count += 1
            if clearance < self.minimum_released_old_battery_visible_clearance_m:
                self.minimum_released_old_battery_visible_clearance_m = clearance
                self.minimum_released_old_battery_clearance_event = {
                    "controller_state": controller_state,
                    "mesh": str(prim.GetPath()),
                    "target": OLD_BATTERY_VISUAL_PATH,
                    "signed_clearance_m": round(clearance, 7),
                    "mesh_world_aabb_min_m": np.round(mesh_min, 7).tolist(),
                    "mesh_world_aabb_max_m": np.round(mesh_max, 7).tolist(),
                    "old_battery_world_aabb_min_m": np.round(old_min, 7).tolist(),
                    "old_battery_world_aabb_max_m": np.round(old_max, 7).tolist(),
                }

    def platform_clearance_passed(self) -> bool:
        return bool(
            self.clearance_sample_count > 0
            and self.minimum_platform_clearance_m
            >= EYE_IN_HAND_MIN_PLATFORM_CLEARANCE_M
        )

    def visible_assembly_clearance_passed(self) -> bool:
        return bool(
            self.visible_assembly_clearance_sample_count > 0
            and self.minimum_visible_assembly_platform_clearance_m
            >= VISIBLE_ASSEMBLY_MIN_PLATFORM_CLEARANCE_M
        )

    def released_old_battery_clearance_passed(self) -> bool:
        return bool(
            self.released_old_battery_clearance_sample_count > 0
            and self.minimum_released_old_battery_visible_clearance_m
            >= RELEASED_OLD_BATTERY_MIN_VISIBLE_CLEARANCE_M
        )

    def write_audit(self) -> Path | None:
        if ARGS.camera_audit_dir is None:
            return None
        output_dir = ARGS.camera_audit_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        local_position, local_orientation = self.camera.get_local_pose(camera_axes="ros")
        intrinsics = np.asarray(self.camera.get_intrinsics_matrix(), dtype=float)
        expected_labels = list(EYE_IN_HAND_AUDIT_STATES.values())
        complete = all(label in self.records for label in expected_labels)
        image_passed = complete and all(
            bool(self.records[label]["passed"]) for label in expected_labels
        )
        clearance_passed = self.platform_clearance_passed()
        visible_assembly_clearance_passed = (
            self.visible_assembly_clearance_passed()
        )
        released_old_battery_clearance_passed = (
            self.released_old_battery_clearance_passed()
        )
        passed = (
            image_passed
            and clearance_passed
            and visible_assembly_clearance_passed
            and released_old_battery_clearance_passed
        )
        payload = {
            "stage": "7",
            "step": "22.13",
            "sensor": "flange-mounted pinhole RGB-D",
            "controller_pose_source": "simulation ground truth (unchanged stage-6 baseline)",
            "resolution": list(EYE_IN_HAND_RESOLUTION),
            "frequency_hz": EYE_IN_HAND_FREQUENCY_HZ,
            "clipping_range_m": list(EYE_IN_HAND_CLIPPING_RANGE_M),
            "intrinsics_px": np.round(intrinsics, 6).tolist(),
            "flange_to_camera_translation_m": np.round(np.asarray(local_position), 7).tolist(),
            "flange_to_camera_quaternion_ros": np.round(np.asarray(local_orientation), 7).tolist(),
            "expected_frames": expected_labels,
            "platform_clearance": {
                "method": "per-step conservative world-aligned bounds",
                "required_minimum_m": EYE_IN_HAND_MIN_PLATFORM_CLEARANCE_M,
                "sample_count": self.clearance_sample_count,
                "minimum_signed_clearance_m": (
                    None
                    if not np.isfinite(self.minimum_platform_clearance_m)
                    else round(self.minimum_platform_clearance_m, 7)
                ),
                "minimum_event": self.minimum_clearance_event,
                "passed": clearance_passed,
            },
            "visible_assembly_platform_clearance": {
                "method": (
                    "every-fourth-step conservative world-aligned bounds for "
                    "each visible robot/gripper mesh against the UAV service "
                    "platform, recycle tray and new-battery stand across the "
                    "complete task"
                ),
                "required_minimum_m": (
                    VISIBLE_ASSEMBLY_MIN_PLATFORM_CLEARANCE_M
                ),
                "sample_count": self.visible_assembly_clearance_sample_count,
                "minimum_signed_clearance_m": (
                    None
                    if not np.isfinite(
                        self.minimum_visible_assembly_platform_clearance_m
                    )
                    else round(
                        self.minimum_visible_assembly_platform_clearance_m,
                        7,
                    )
                ),
                "minimum_event": (
                    self.minimum_visible_assembly_clearance_event
                ),
                "passed": visible_assembly_clearance_passed,
            },
            "released_old_battery_visible_assembly_clearance": {
                "method": (
                    "every-fourth-step conservative world-aligned bounds for "
                    "each visible robot/gripper mesh after physical release"
                ),
                "required_minimum_m": (
                    RELEASED_OLD_BATTERY_MIN_VISIBLE_CLEARANCE_M
                ),
                "sample_count": (
                    self.released_old_battery_clearance_sample_count
                ),
                "minimum_signed_clearance_m": (
                    None
                    if not np.isfinite(
                        self.minimum_released_old_battery_visible_clearance_m
                    )
                    else round(
                        self.minimum_released_old_battery_visible_clearance_m,
                        7,
                    )
                ),
                "minimum_event": (
                    self.minimum_released_old_battery_clearance_event
                ),
                "passed": released_old_battery_clearance_passed,
            },
            "complete": complete,
            "passed": passed,
            "frames": self.records,
        }
        audit_path = output_dir / self.audit_filename
        audit_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return audit_path

    def audit_passed(self) -> bool:
        expected_labels = list(EYE_IN_HAND_AUDIT_STATES.values())
        return (
            self.platform_clearance_passed()
            and self.visible_assembly_clearance_passed()
            and self.released_old_battery_clearance_passed()
            and all(
            label in self.records and bool(self.records[label]["passed"])
            for label in expected_labels
            )
        )


def add_fixed_bay_static_cuboid(
    *,
    prim_path: str,
    position_world_m: np.ndarray,
    size_local_m: np.ndarray,
    color: np.ndarray,
    role: str,
    orientation_world_wxyz: np.ndarray | None = None,
) -> None:
    """Create one visible static collision component for the fixed RGB-D rig."""

    cube = UsdGeom.Cube.Define(get_current_stage(), prim_path)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr(
        [Gf.Vec3f(*[float(value) for value in color])]
    )
    xformable = UsdGeom.Xformable(cube)
    xformable.AddTranslateOp().Set(
        Gf.Vec3d(*[float(value) for value in position_world_m])
    )
    if orientation_world_wxyz is not None:
        quaternion = np.asarray(orientation_world_wxyz, dtype=float)
        xformable.AddOrientOp().Set(
            Gf.Quatf(
                float(quaternion[0]),
                Gf.Vec3f(
                    float(quaternion[1]),
                    float(quaternion[2]),
                    float(quaternion[3]),
                ),
            )
        )
    xformable.AddScaleOp().Set(
        Gf.Vec3f(*[float(value) for value in size_local_m])
    )
    prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr().Set(True)
    prim.SetCustomDataByKey("role", role)
    prim.SetCustomDataByKey("static_collision", True)


def add_fixed_bay_physical_rig(
    *,
    camera_position_world_m: np.ndarray,
    camera_orientation_ros_wxyz: np.ndarray,
) -> None:
    """Add the adopted fixed camera body and a ground-supported collision rig."""

    rotation = quats_to_rot_matrices(camera_orientation_ros_wxyz)
    body_center = (
        camera_position_world_m
        + rotation @ FIXED_BAY_CAMERA_BODY_CENTER_FROM_OPTICAL_LOCAL_M
    )
    post_x = (
        float(camera_position_world_m[0])
        + FIXED_BAY_SUPPORT_POST_X_OFFSET_M
    )
    arm_front_x = float(body_center[0]) - 0.5 * 0.036
    arm_center_x = 0.5 * (post_x + arm_front_x)
    arm_size = FIXED_BAY_SUPPORT_ARM_SIZE_M.copy()
    arm_size[0] = abs(arm_front_x - post_x) + 0.010
    post_height = float(camera_position_world_m[2]) - 0.010
    post_size = FIXED_BAY_SUPPORT_POST_SIZE_M.copy()
    post_size[2] = post_height

    add_fixed_bay_static_cuboid(
        prim_path=FIXED_BAY_CAMERA_BODY_PATH,
        position_world_m=body_center,
        size_local_m=FIXED_BAY_CAMERA_BODY_SIZE_LOCAL_M,
        color=np.array([0.08, 0.10, 0.12]),
        role="Step 23.3 fixed axial RGB-D camera body",
        orientation_world_wxyz=camera_orientation_ros_wxyz,
    )
    add_fixed_bay_static_cuboid(
        prim_path=FIXED_BAY_CAMERA_ARM_PATH,
        position_world_m=np.array(
            [
                arm_center_x,
                camera_position_world_m[1],
                camera_position_world_m[2],
            ]
        ),
        size_local_m=arm_size,
        color=np.array([0.16, 0.18, 0.22]),
        role="Step 23.3 fixed camera horizontal support arm",
    )
    add_fixed_bay_static_cuboid(
        prim_path=FIXED_BAY_CAMERA_POST_PATH,
        position_world_m=np.array(
            [
                post_x,
                camera_position_world_m[1],
                0.010 + 0.5 * post_height,
            ]
        ),
        size_local_m=post_size,
        color=np.array([0.16, 0.18, 0.22]),
        role="Step 23.3 fixed camera vertical support post",
    )
    add_fixed_bay_static_cuboid(
        prim_path=FIXED_BAY_CAMERA_FOOT_PATH,
        position_world_m=np.array(
            [post_x, camera_position_world_m[1], 0.010]
        ),
        size_local_m=FIXED_BAY_SUPPORT_FOOT_SIZE_M,
        color=np.array([0.10, 0.12, 0.15]),
        role="Step 23.3 fixed camera ground foot",
    )


class FixedBayRgbdProbe:
    """Step 23 physical fixed-view rig with no robot-motion dependency."""

    audit_filename = "step_23_3_fixed_bay_physical_audit.json"

    def __init__(self, camera: Camera) -> None:
        self.camera = camera
        self.record: dict[str, object] | None = None
        self.clearance_sample_count = 0
        self.minimum_dynamic_clearance_m = float("inf")
        self.minimum_dynamic_clearance_event: dict[str, object] | None = None
        self.body_aabb_min_m: np.ndarray | None = None
        self.body_aabb_max_m: np.ndarray | None = None
        self.physical_components: list[dict[str, object]] = []
        self.physical_geometry_passed = False
        self.runtime_records: list[dict[str, object]] = []
        self.temporal_gate = TemporalShadowGate()
        self.control_outcome: dict[str, object] | None = None
        self.visual_preentry_application: dict[str, object] = {
            "requested": bool(
                ARGS.enable_fixed_bay_visual_preentry_correction
            ),
            "eligible_tracking_frame_count": 0,
            "aggregation": "median_of_tracking_shadow_suggestions",
            "maximum_correction_norm_mm": (
                VISUAL_PREENTRY_MAX_CORRECTION_M * 1000.0
            ),
            "accepted": False,
            "reason": (
                "pending_runtime_stream"
                if ARGS.enable_fixed_bay_visual_preentry_correction
                else "not_requested"
            ),
            "aggregated_correction_world_m": [0.0, 0.0, 0.0],
            "applied_to_contact_free_preentry_control": False,
            "disabled_before_force_insert": True,
        }

    @property
    def requested(self) -> bool:
        return ARGS.fixed_bay_camera_audit_dir is not None

    @property
    def runtime_requested(self) -> bool:
        return ARGS.fixed_bay_runtime_output is not None

    def initialize(self) -> None:
        if not self.requested:
            return
        self.camera.initialize()
        self.camera.set_projection_type("pinhole")
        self.camera.set_focal_length(ARGS.fixed_bay_camera_focal_length)
        self.camera.set_horizontal_aperture(
            FIXED_BAY_CAMERA_HORIZONTAL_APERTURE_API
        )
        self.camera.set_vertical_aperture(
            FIXED_BAY_CAMERA_HORIZONTAL_APERTURE_API
            * FIXED_BAY_CAMERA_RESOLUTION[1]
            / FIXED_BAY_CAMERA_RESOLUTION[0]
        )
        self.camera.set_clipping_range(*FIXED_BAY_CAMERA_CLIPPING_RANGE_M)
        self.camera.set_lens_aperture(0.0)
        self.camera.set_focus_distance(0.50)
        self.camera.add_distance_to_image_plane_to_frame()
        position, orientation = self.camera.get_world_pose(camera_axes="ros")
        rotation = quats_to_rot_matrices(np.asarray(orientation, dtype=float))
        body_center = (
            np.asarray(position, dtype=float)
            + rotation
            @ FIXED_BAY_CAMERA_BODY_CENTER_FROM_OPTICAL_LOCAL_M
        )
        body_half_extent = (
            np.abs(rotation)
            @ (0.5 * FIXED_BAY_CAMERA_BODY_SIZE_LOCAL_M)
        )
        self.body_aabb_min_m = body_center - body_half_extent
        self.body_aabb_max_m = body_center + body_half_extent
        stage = get_current_stage()
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_],
            useExtentsHint=False,
        )
        self.physical_components = []
        for path in FIXED_BAY_PHYSICAL_COMPONENT_PATHS:
            prim = stage.GetPrimAtPath(path)
            collision_enabled = bool(
                prim.IsValid()
                and prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim)
                .GetCollisionEnabledAttr()
                .Get()
            )
            static = bool(
                prim.IsValid()
                and not prim.HasAPI(UsdPhysics.RigidBodyAPI)
            )
            if prim.IsValid():
                aligned_range = (
                    cache.ComputeWorldBound(prim).ComputeAlignedRange()
                )
                aabb_min = np.asarray(aligned_range.GetMin(), dtype=float)
                aabb_max = np.asarray(aligned_range.GetMax(), dtype=float)
            else:
                aabb_min = np.full(3, np.nan)
                aabb_max = np.full(3, np.nan)
            self.physical_components.append(
                {
                    "path": path,
                    "collision_enabled": collision_enabled,
                    "static": static,
                    "world_aabb_min_m": np.round(aabb_min, 7).tolist(),
                    "world_aabb_max_m": np.round(aabb_max, 7).tolist(),
                }
            )
        self.physical_geometry_passed = bool(
            len(self.physical_components)
            == len(FIXED_BAY_PHYSICAL_COMPONENT_PATHS)
            and all(
                row["collision_enabled"] and row["static"]
                for row in self.physical_components
            )
        )
        intrinsics = np.asarray(self.camera.get_intrinsics_matrix(), dtype=float)
        horizontal_fov_deg = np.rad2deg(
            2.0
            * np.arctan(
                FIXED_BAY_CAMERA_RESOLUTION[0]
                / (2.0 * float(intrinsics[0, 0]))
            )
        )
        print(
            "Step 23 fixed bay RGB-D probe configured: "
            f"position={np.round(np.asarray(position), 4)}, "
            f"quaternion_ros={np.round(np.asarray(orientation), 5)}, "
            f"horizontal_fov={horizontal_fov_deg:.1f} deg, "
            "conservative_body_aabb_mm="
            f"{np.round(self.body_aabb_min_m * 1000.0, 1)}.."
            f"{np.round(self.body_aabb_max_m * 1000.0, 1)}"
            f", physical_components={len(self.physical_components)}, "
            f"physical_geometry_passed={self.physical_geometry_passed}"
        )

    @staticmethod
    def _signed_aabb_clearance(
        first_min: np.ndarray,
        first_max: np.ndarray,
        second_min: np.ndarray,
        second_max: np.ndarray,
    ) -> float:
        gaps = np.maximum(
            np.maximum(second_min - first_max, first_min - second_max),
            0.0,
        )
        if np.any(gaps > 0.0):
            return float(np.linalg.norm(gaps))
        overlap = (
            np.minimum(first_max, second_max)
            - np.maximum(first_min, second_min)
        )
        return -float(np.min(overlap))

    def update_dynamic_clearance(self, controller_state: str) -> None:
        """Sweep every physical rig component against moving task meshes."""

        if not self.requested:
            return
        if self.body_aabb_min_m is None or self.body_aabb_max_m is None:
            raise RuntimeError("Fixed bay-camera body envelope is uninitialized")
        self.clearance_sample_count += 1
        if self.clearance_sample_count % 4 != 0:
            return
        stage = get_current_stage()
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_],
            useExtentsHint=False,
        )
        candidates: list[tuple[str, Usd.Prim]] = []
        robot_root = stage.GetPrimAtPath(ROBOT_PRIM_PATH)
        for prim in Usd.PrimRange(robot_root):
            if prim.IsA(UsdGeom.Mesh):
                imageable = UsdGeom.Imageable(prim)
                if (
                    imageable.ComputeVisibility()
                    != UsdGeom.Tokens.invisible
                ):
                    candidates.append((str(prim.GetPath()), prim))
        for path in ("/World/OldBattery", "/World/NewBattery"):
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                candidates.append((path, prim))
        for moving_path, prim in candidates:
            aligned_range = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            moving_min = np.asarray(aligned_range.GetMin(), dtype=float)
            moving_max = np.asarray(aligned_range.GetMax(), dtype=float)
            for component in self.physical_components:
                component_min = np.asarray(
                    component["world_aabb_min_m"],
                    dtype=float,
                )
                component_max = np.asarray(
                    component["world_aabb_max_m"],
                    dtype=float,
                )
                clearance = self._signed_aabb_clearance(
                    component_min,
                    component_max,
                    moving_min,
                    moving_max,
                )
                if clearance < self.minimum_dynamic_clearance_m:
                    self.minimum_dynamic_clearance_m = clearance
                    self.minimum_dynamic_clearance_event = {
                        "controller_state": controller_state,
                        "fixed_component": component["path"],
                        "moving_prim": moving_path,
                        "signed_clearance_m": round(clearance, 7),
                        "moving_aabb_min_m": np.round(
                            moving_min,
                            7,
                        ).tolist(),
                        "moving_aabb_max_m": np.round(
                            moving_max,
                            7,
                        ).tolist(),
                    }

    def dynamic_clearance_passed(self) -> bool:
        return bool(
            self.physical_geometry_passed
            and self.clearance_sample_count > 0
            and self.minimum_dynamic_clearance_m
            >= FIXED_BAY_CAMERA_MIN_DYNAMIC_CLEARANCE_M
        )

    @staticmethod
    def _mouth_targets() -> dict[str, np.ndarray]:
        mouth_center = np.array(
            [
                BATTERY_BAY_GUIDE_ENTRY_X,
                ACTUAL_BATTERY_BAY_POSITION[1],
                ACTUAL_BATTERY_BAY_POSITION[2],
            ]
        )
        half_y = BATTERY_SIZE[1] / 2.0 + BATTERY_BAY_CLEARANCE
        half_z = BATTERY_SIZE[2] / 2.0 + BATTERY_BAY_CLEARANCE
        return {
            "bay_mouth_center": mouth_center,
            "bay_mouth_y_minus_z_minus": mouth_center
            + np.array([0.0, -half_y, -half_z]),
            "bay_mouth_y_minus_z_plus": mouth_center
            + np.array([0.0, -half_y, half_z]),
            "bay_mouth_y_plus_z_minus": mouth_center
            + np.array([0.0, half_y, -half_z]),
            "bay_mouth_y_plus_z_plus": mouth_center
            + np.array([0.0, half_y, half_z]),
        }

    def capture(self, *, controller_state: str) -> dict[str, object]:
        if not self.requested:
            raise RuntimeError("Step 23 fixed bay-camera probe was not requested")
        output_dir = ARGS.fixed_bay_camera_audit_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        rgba = np.asarray(self.camera.get_rgba())
        depth = np.asarray(self.camera.get_depth(), dtype=np.float32)
        rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8).copy()
        expected_width, expected_height = FIXED_BAY_CAMERA_RESOLUTION
        if rgb.shape[:2] != (expected_height, expected_width):
            raise RuntimeError(f"Unexpected fixed-camera RGB shape: {rgb.shape}")
        if depth.shape != (expected_height, expected_width):
            raise RuntimeError(f"Unexpected fixed-camera depth shape: {depth.shape}")

        valid_depth = (
            np.isfinite(depth)
            & (depth >= FIXED_BAY_CAMERA_CLIPPING_RANGE_M[0])
            & (depth <= FIXED_BAY_CAMERA_CLIPPING_RANGE_M[1])
        )
        depth_mm = np.zeros(depth.shape, dtype=np.uint16)
        depth_mm[valid_depth] = np.clip(
            depth[valid_depth] * 1000.0,
            1.0,
            np.iinfo(np.uint16).max,
        ).astype(np.uint16)

        targets = self._mouth_targets()
        names = list(targets)
        points = np.asarray([targets[name] for name in names], dtype=float)
        pixels = np.asarray(
            self.camera.get_image_coords_from_world_points(points),
            dtype=float,
        )
        homogeneous = np.column_stack((points, np.ones(len(points))))
        view_ros = np.asarray(self.camera.get_view_matrix_ros(), dtype=float)
        camera_points = (view_ros @ homogeneous.T).T
        projections: dict[str, dict[str, object]] = {}
        audit_overlay = rgb.copy()
        margin = 24
        all_targets_in_frame = True
        for name, point, pixel, camera_point in zip(
            names,
            points,
            pixels,
            camera_points,
        ):
            u, v = float(pixel[0]), float(pixel[1])
            in_frame = bool(
                np.isfinite(u)
                and np.isfinite(v)
                and margin <= u < expected_width - margin
                and margin <= v < expected_height - margin
                and float(camera_point[2])
                > FIXED_BAY_CAMERA_CLIPPING_RANGE_M[0]
            )
            all_targets_in_frame = all_targets_in_frame and in_frame
            sampled_depth_m = None
            if in_frame:
                ui = int(np.clip(round(u), 0, expected_width - 1))
                vi = int(np.clip(round(v), 0, expected_height - 1))
                sampled = float(depth[vi, ui])
                if np.isfinite(sampled):
                    sampled_depth_m = sampled
                color = np.array([255, 55, 45], dtype=np.uint8)
                audit_overlay[max(0, vi - 3) : min(expected_height, vi + 4), ui] = color
                audit_overlay[vi, max(0, ui - 3) : min(expected_width, ui + 4)] = color
            projections[name] = {
                "world_position_m": np.round(point, 7).tolist(),
                "pixel_uv": [round(u, 3), round(v, 3)],
                "entrance_plane_depth_m": round(float(camera_point[2]), 6),
                "sampled_depth_m": (
                    None
                    if sampled_depth_m is None
                    else round(sampled_depth_m, 6)
                ),
                "inside_image_margin": in_frame,
            }

        center_projection = projections["bay_mouth_center"]
        center_sampled_depth = center_projection["sampled_depth_m"]
        center_plane_depth = center_projection["entrance_plane_depth_m"]
        center_ray_passes_mouth = bool(
            center_sampled_depth is not None
            and float(center_sampled_depth)
            >= float(center_plane_depth) + 0.020
        )

        prediction_summary: dict[str, object] | None = None
        detection_error: str | None = None
        try:
            prediction, _, _ = detect_empty_bay_aperture(
                rgb,
                depth_mm,
                luminance_max=FIXED_BAY_DETECTOR_LUMINANCE_MAX,
                depth_range_mm=FIXED_BAY_DETECTOR_DEPTH_RANGE_MM,
                minimum_component_area_px=(
                    FIXED_BAY_DETECTOR_MIN_COMPONENT_AREA_PX
                ),
            )
            bbox = [int(value) for value in prediction["bbox_xyxy"]]
            center = [
                float(value)
                for value in prediction["entrance_rim_center_uv"]
            ]
            prediction_summary = {
                "accepted": bool(prediction["accepted"]),
                "area_px": int(prediction["area_px"]),
                "bbox_xyxy": bbox,
                "entrance_rim_center_uv": np.round(center, 3).tolist(),
                "median_depth_m": round(
                    float(prediction["median_depth_m"]),
                    6,
                ),
            }
            x0, y0, x1, y1 = bbox
            overlay_color = np.array([40, 220, 80], dtype=np.uint8)
            audit_overlay[max(0, y0) : min(expected_height, y0 + 2), max(0, x0) : min(expected_width, x1 + 1)] = overlay_color
            audit_overlay[max(0, y1 - 1) : min(expected_height, y1 + 1), max(0, x0) : min(expected_width, x1 + 1)] = overlay_color
            audit_overlay[max(0, y0) : min(expected_height, y1 + 1), max(0, x0) : min(expected_width, x0 + 2)] = overlay_color
            audit_overlay[max(0, y0) : min(expected_height, y1 + 1), max(0, x1 - 1) : min(expected_width, x1 + 1)] = overlay_color
        except Exception as exc:
            detection_error = f"{type(exc).__name__}: {exc}"

        rgb_path = output_dir / "fixed_bay_probe_rgb.png"
        depth_path = output_dir / "fixed_bay_probe_depth_mm.png"
        overlay_path = output_dir / "fixed_bay_probe_audit_overlay.png"
        Image.fromarray(rgb, mode="RGB").save(rgb_path)
        Image.fromarray(depth_mm, mode="I;16").save(depth_path)
        Image.fromarray(audit_overlay, mode="RGB").save(overlay_path)
        position, orientation = self.camera.get_world_pose(camera_axes="ros")
        intrinsics = np.asarray(self.camera.get_intrinsics_matrix(), dtype=float)
        record: dict[str, object] = {
            "stage": 7,
            "step": "23.3",
            "method": (
                "physical fixed RGB-D rig during existing recycle motion"
            ),
            "controller_state": controller_state,
            "robot_motion_state_added": False,
            "camera_world_position_m": np.round(position, 7).tolist(),
            "camera_world_quaternion_ros": np.round(orientation, 7).tolist(),
            "physical_camera_body": {
                "size_local_m": np.round(
                    FIXED_BAY_CAMERA_BODY_SIZE_LOCAL_M,
                    7,
                ).tolist(),
                "body_center_from_optical_local_m": np.round(
                    FIXED_BAY_CAMERA_BODY_CENTER_FROM_OPTICAL_LOCAL_M,
                    7,
                ).tolist(),
                "world_aabb_min_m": np.round(
                    self.body_aabb_min_m,
                    7,
                ).tolist(),
                "world_aabb_max_m": np.round(
                    self.body_aabb_max_m,
                    7,
                ).tolist(),
            },
            "intrinsics_px": np.round(intrinsics, 6).tolist(),
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "audit_overlay_path": str(overlay_path),
            "rgb_std": round(float(np.std(rgb.astype(np.float32))), 4),
            "valid_depth_fraction": round(float(np.mean(valid_depth)), 6),
            "targets": projections,
            "center_ray_passes_mouth": center_ray_passes_mouth,
            "minimum_required_depth_behind_entrance_m": 0.020,
            "detection": prediction_summary,
            "detector_parameters": {
                "luminance_max": FIXED_BAY_DETECTOR_LUMINANCE_MAX,
                "depth_range_mm": list(
                    FIXED_BAY_DETECTOR_DEPTH_RANGE_MM
                ),
                "minimum_component_area_px": (
                    FIXED_BAY_DETECTOR_MIN_COMPONENT_AREA_PX
                ),
            },
            "physical_support": {
                "component_count": len(self.physical_components),
                "components": self.physical_components,
                "all_components_static_with_collision": (
                    self.physical_geometry_passed
                ),
            },
            "detection_error": detection_error,
            "passed": bool(
                all_targets_in_frame
                and center_ray_passes_mouth
                and prediction_summary is not None
                and prediction_summary["accepted"]
                and self.physical_geometry_passed
            ),
        }
        self.record = record
        self.write_audit()
        print(
            "Step 23 fixed bay-camera probe: "
            f"passed={record['passed']}, "
            f"center_clear={center_ray_passes_mouth}, "
            f"detection={prediction_summary}, "
            f"error={detection_error}"
        )
        return record

    def prepare_visual_preentry_correction(self) -> np.ndarray:
        """Aggregate fixed-camera tracking suggestions for one bounded move."""

        zero = np.zeros(3)
        if not ARGS.enable_fixed_bay_visual_preentry_correction:
            self.write_runtime()
            return zero
        tracking_records = [
            row
            for row in self.runtime_records
            if bool(
                row["temporal"]["would_forward_shadow_recommendation"]
            )
            and row["spatial"]
            and row["spatial"]["recommendation"][
                "accepted_for_future_contact_free_use"
            ]
        ]
        suggestions = [
            row["spatial"]["recommendation"][
                "suggested_correction_world_m"
            ]
            for row in tracking_records
        ]
        decision = aggregate_visual_preentry_correction(
            suggestions,
            maximum_correction_norm_m=VISUAL_PREENTRY_MAX_CORRECTION_M,
        )
        accepted = bool(decision["accepted"])
        aggregated = np.asarray(
            decision["applied_control_correction_world_m"],
            dtype=float,
        )
        self.visual_preentry_application = {
            "requested": True,
            "eligible_tracking_frame_count": len(tracking_records),
            "minimum_tracking_frame_count": decision[
                "minimum_tracking_frame_count"
            ],
            "aggregation": "median_of_tracking_shadow_suggestions",
            "maximum_correction_norm_mm": (
                VISUAL_PREENTRY_MAX_CORRECTION_M * 1000.0
            ),
            "accepted": accepted,
            "reason": str(decision["reason"]),
            "candidate_correction_world_m": np.round(
                np.asarray(
                    decision["candidate_correction_world_m"],
                    dtype=float,
                ),
                7,
            ).tolist(),
            "aggregated_correction_world_m": np.round(
                aggregated,
                7,
            ).tolist(),
            "aggregated_correction_yz_mm": np.round(
                aggregated[1:] * 1000.0,
                4,
            ).tolist(),
            "aggregated_correction_norm_mm": round(
                float(np.linalg.norm(aggregated[1:])) * 1000.0,
                4,
            ),
            "applied_to_contact_free_preentry_control": accepted,
            "applied_control_correction_world_m": np.round(
                aggregated if accepted else zero,
                7,
            ).tolist(),
            "disabled_before_force_insert": True,
        }
        self.write_runtime()
        print(
            "Step 23 fixed-camera pre-entry aggregate: "
            f"accepted={accepted}, tracking_frames={len(tracking_records)}, "
            "correction_yz_mm="
            f"{self.visual_preentry_application['aggregated_correction_yz_mm']}, "
            f"reason={decision['reason']}"
        )
        return aggregated if accepted else zero

    def capture_runtime_frame(
        self,
        *,
        simulation_time_s: float,
        controller_state: str,
    ) -> dict[str, object]:
        """Process one live fixed-camera frame without ground-truth access."""

        if not self.runtime_requested:
            raise RuntimeError("Step 23 fixed-camera runtime was not requested")
        rgba = np.asarray(self.camera.get_rgba())
        depth = np.asarray(self.camera.get_depth(), dtype=np.float32)
        rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8).copy()
        valid_depth = (
            np.isfinite(depth)
            & (depth >= FIXED_BAY_CAMERA_CLIPPING_RANGE_M[0])
            & (depth <= FIXED_BAY_CAMERA_CLIPPING_RANGE_M[1])
        )
        depth_mm = np.zeros(depth.shape, dtype=np.uint16)
        depth_mm[valid_depth] = np.clip(
            depth[valid_depth] * 1000.0,
            1.0,
            np.iinfo(np.uint16).max,
        ).astype(np.uint16)
        sequence_id = len(self.runtime_records)
        frame_dir = (
            ARGS.fixed_bay_runtime_output.resolve().parent
            / "fixed_bay_runtime_frames"
        )
        frame_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = frame_dir / f"frame_{sequence_id:03d}_rgb.png"
        depth_path = frame_dir / f"frame_{sequence_id:03d}_depth_mm.png"
        Image.fromarray(rgb, mode="RGB").save(rgb_path)
        Image.fromarray(depth_mm, mode="I;16").save(depth_path)

        spatial: dict[str, object] | None = None
        detection_error: str | None = None
        recommendation: dict[str, object] | None = None
        try:
            prediction, _, _ = detect_empty_bay_aperture(
                rgb,
                depth_mm,
                luminance_max=FIXED_BAY_DETECTOR_LUMINANCE_MAX,
                depth_range_mm=FIXED_BAY_DETECTOR_DEPTH_RANGE_MM,
                minimum_component_area_px=(
                    FIXED_BAY_DETECTOR_MIN_COMPONENT_AREA_PX
                ),
            )
            raw_center = np.asarray(
                prediction["entrance_rim_center_uv"],
                dtype=float,
            )
            corrected_center = (
                raw_center - FIXED_BAY_NOMINAL_PIXEL_BIAS_UV
            )
            intrinsics = np.asarray(
                self.camera.get_intrinsics_matrix(),
                dtype=float,
            )
            camera_position, camera_orientation = (
                self.camera.get_world_pose(camera_axes="ros")
            )
            estimated_center, ray_scale = (
                intersect_pixel_ray_with_world_x_plane(
                    pixel_uv=corrected_center,
                    intrinsics_px=intrinsics,
                    camera_position_world_m=np.asarray(camera_position),
                    camera_quaternion_ros_wxyz=np.asarray(
                        camera_orientation
                    ),
                    plane_world_x_m=float(
                        NOMINAL_BATTERY_BAY_GUIDE_ENTRY_X
                    ),
                )
            )
            controller_reference = np.asarray(
                [
                    NOMINAL_BATTERY_BAY_GUIDE_ENTRY_X,
                    NOMINAL_BATTERY_BAY_POSITION[1],
                    NOMINAL_BATTERY_BAY_POSITION[2],
                ],
                dtype=float,
            )
            controller_reference[1:] += (
                np.asarray(
                    ARGS.preentry_reference_bias_yz_mm,
                    dtype=float,
                )
                / 1000.0
            )
            recommendation = build_shadow_correction(
                estimated_bay_center_world_m=estimated_center,
                controller_reference_world_m=controller_reference,
                corrected_center_uv=corrected_center,
                image_size_wh=FIXED_BAY_CAMERA_RESOLUTION,
                uncertainty_m=VISUAL_SHADOW_UNCERTAINTY_M,
                observation_valid=bool(
                    prediction["accepted"]
                    and float(np.mean(valid_depth)) > 0.01
                ),
            )
            spatial = {
                "raw_center_uv": np.round(raw_center, 4).tolist(),
                "frozen_pixel_bias_uv": np.round(
                    FIXED_BAY_NOMINAL_PIXEL_BIAS_UV,
                    4,
                ).tolist(),
                "corrected_center_uv": np.round(
                    corrected_center,
                    4,
                ).tolist(),
                "estimated_bay_center_world_m": np.round(
                    estimated_center,
                    7,
                ).tolist(),
                "ray_plane_distance_scale_m": round(ray_scale, 7),
                "recommendation": recommendation,
            }
        except Exception as exc:
            detection_error = f"{type(exc).__name__}: {exc}"

        temporal = self.temporal_gate.process(
            now_s=simulation_time_s,
            sequence_id=sequence_id,
            observation_timestamp_s=simulation_time_s,
            recommendation=recommendation,
        )
        record: dict[str, object] = {
            "sequence_id": sequence_id,
            "simulation_time_s": round(simulation_time_s, 6),
            "controller_state": controller_state,
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "rgb_std": round(float(np.std(rgb.astype(np.float32))), 4),
            "valid_depth_fraction": round(
                float(np.mean(valid_depth)),
                6,
            ),
            "detection_error": detection_error,
            "spatial": spatial,
            "temporal": temporal,
            "applied_to_control": False,
        }
        self.runtime_records.append(record)
        self.write_runtime()
        print(
            "Step 23 fixed-camera shadow "
            f"frame={sequence_id:02d}, "
            "spatial="
            f"{'accepted' if spatial and spatial['recommendation']['accepted_for_future_contact_free_use'] else 'rejected'}, "
            f"temporal={temporal['state']}, applied_to_control=False"
        )
        return record

    def runtime_summary(self) -> dict[str, object]:
        spatial_accepted_count = sum(
            bool(
                row["spatial"]
                and row["spatial"]["recommendation"][
                    "accepted_for_future_contact_free_use"
                ]
            )
            for row in self.runtime_records
        )
        temporal_accepted_count = sum(
            bool(row["temporal"]["temporally_accepted"])
            for row in self.runtime_records
        )
        suggestions = [
            np.asarray(
                row["spatial"]["recommendation"][
                    "suggested_correction_world_m"
                ],
                dtype=float,
            )
            for row in self.runtime_records
            if row["spatial"]
            and row["spatial"]["recommendation"][
                "accepted_for_future_contact_free_use"
            ]
        ]
        maximum_jump_m = 0.0
        for first, second in zip(suggestions, suggestions[1:]):
            maximum_jump_m = max(
                maximum_jump_m,
                float(np.linalg.norm(second - first)),
            )
        return {
            "frame_count": len(self.runtime_records),
            "spatial_accepted_count": spatial_accepted_count,
            "temporal_accepted_count": temporal_accepted_count,
            "tracking_frame_count": sum(
                row["temporal"]["state"] == "tracking_shadow"
                for row in self.runtime_records
            ),
            "final_temporal_state": (
                None
                if not self.runtime_records
                else self.runtime_records[-1]["temporal"]["state"]
            ),
            "all_detection_calls_succeeded": all(
                row["detection_error"] is None
                for row in self.runtime_records
            ),
            "all_per_frame_control_outputs_zero": all(
                not bool(row["applied_to_control"])
                and not bool(row["temporal"]["applied_to_control"])
                for row in self.runtime_records
            ),
            "unique_rgb_frame_count": len(
                {
                    str(row["rgb_sha256"])
                    for row in self.runtime_records
                }
            ),
            "maximum_suggestion_jump_mm": round(
                maximum_jump_m * 1000.0,
                6,
            ),
        }

    def record_control_outcome(self, controller: object) -> None:
        """Store post-run pre-entry evidence without exposing it to inference."""

        new_position, new_orientation = controller.new_battery.get_world_pose()
        seating = controller.battery_seating_status(
            new_position,
            new_orientation,
        )
        self.control_outcome = {
            "full_task_result": (
                "SUCCESS"
                if controller.done and not controller.failed
                else "FAILED"
            ),
            "reference_bias_yz_mm": np.round(
                np.asarray(
                    controller.preentry_reference_bias_world_m[1:],
                    dtype=float,
                )
                * 1000.0,
                4,
            ).tolist(),
            "visual_correction_yz_mm": np.round(
                np.asarray(
                    controller.visual_preentry_correction_world_m[1:],
                    dtype=float,
                )
                * 1000.0,
                4,
            ).tolist(),
            "true_preentry_yz_error_mm": round(
                float(controller.visual_preentry_true_yz_error_m) * 1000.0,
                4,
            ),
            "controller_target_error_mm": round(
                float(controller.visual_preentry_target_error_m) * 1000.0,
                4,
            ),
            "outside_mouth_gap_mm": round(
                float(controller.visual_preentry_outside_mouth_gap_m)
                * 1000.0,
                4,
            ),
            "correction_configured": bool(
                controller.visual_preentry_correction_configured
            ),
            "preentry_executed": bool(
                controller.visual_preentry_executed
            ),
            "visual_disabled_before_force_insert": True,
            "new_battery_lateral_error_mm": round(
                float(seating["lateral_error_m"]) * 1000.0,
                4,
            ),
            "new_battery_axial_error_mm": round(
                float(seating["axial_error_m"]) * 1000.0,
                4,
            ),
            "new_battery_seated": bool(seating["seated"]),
            "maximum_axial_force_n": round(
                float(controller.max_axial_bay_force),
                4,
            ),
            "maximum_insertion_lateral_force_n": round(
                float(controller.max_lateral_bay_force),
                4,
            ),
            "maximum_gripper_bay_force_n": round(
                float(controller.max_gripper_bay_force),
                4,
            ),
            "maximum_noninterface_uav_contact_force_n": round(
                max(
                    float(controller.max_battery_carrier_force),
                    float(controller.max_gripper_carrier_force),
                    float(controller.max_robot_carrier_force),
                ),
                4,
            ),
            "visual_observation_added_robot_motion": False,
        }
        self.write_runtime()

    def runtime_passed(self) -> bool:
        if not self.runtime_requested:
            return True
        summary = self.runtime_summary()
        return bool(
            len(self.runtime_records)
            == FIXED_BAY_RUNTIME_EXPECTED_FRAMES
            and int(summary["spatial_accepted_count"])
            == FIXED_BAY_RUNTIME_EXPECTED_FRAMES
            and int(summary["temporal_accepted_count"]) >= 20
            and int(summary["tracking_frame_count"]) >= 20
            and summary["final_temporal_state"] == "tracking_shadow"
            and bool(summary["all_detection_calls_succeeded"])
            and bool(summary["all_per_frame_control_outputs_zero"])
            and float(summary["maximum_suggestion_jump_mm"]) <= 1.5
            and (
                bool(self.visual_preentry_application["accepted"])
                and bool(
                    self.visual_preentry_application[
                        "applied_to_contact_free_preentry_control"
                    ]
                )
                if ARGS.enable_fixed_bay_visual_preentry_correction
                else not bool(
                    self.visual_preentry_application[
                        "applied_to_contact_free_preentry_control"
                    ]
                )
            )
        )

    def write_runtime(self) -> Path | None:
        if not self.runtime_requested:
            return None
        output_path = ARGS.fixed_bay_runtime_output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        reference_bias_active = bool(
            np.linalg.norm(
                np.asarray(
                    ARGS.preentry_reference_bias_yz_mm,
                    dtype=float,
                )
            )
            > 0.0
        )
        step_23_4 = bool(
            ARGS.enable_fixed_bay_visual_preentry_correction
            or reference_bias_active
        )
        payload = {
            "stage": 7,
            "step": "23.4" if step_23_4 else "23.3",
            "method": (
                "world-fixed axial RGB-D stream during existing open_old "
                "motion with spatial/temporal failure-closed gates and "
                "bounded contact-free pre-entry correction"
                if ARGS.enable_fixed_bay_visual_preentry_correction
                else (
                    "paired control run with a bounded pre-entry reference "
                    "bias and no visual correction"
                    if reference_bias_active
                    else "world-fixed axial RGB-D stream during existing "
                    "open_old motion with a physical collision rig"
                )
            ),
            "ground_truth_accessed": False,
            "controller_target_modified": bool(
                ARGS.enable_fixed_bay_visual_preentry_correction
                or reference_bias_active
            ),
            "controller_target_modified_by_visual": bool(
                self.visual_preentry_application[
                    "applied_to_contact_free_preentry_control"
                ]
            ),
            "robot_motion_state_added": False,
            "camera_world_position_m": list(
                ARGS.fixed_bay_camera_position
            ),
            "focal_length_api": ARGS.fixed_bay_camera_focal_length,
            "frozen_nominal_pixel_bias_uv": np.round(
                FIXED_BAY_NOMINAL_PIXEL_BIAS_UV,
                4,
            ).tolist(),
            "detector_parameters": {
                "luminance_max": FIXED_BAY_DETECTOR_LUMINANCE_MAX,
                "depth_range_mm": list(
                    FIXED_BAY_DETECTOR_DEPTH_RANGE_MM
                ),
                "minimum_component_area_px": (
                    FIXED_BAY_DETECTOR_MIN_COMPONENT_AREA_PX
                ),
            },
            "summary": self.runtime_summary(),
            "physical_support": {
                "components": self.physical_components,
                "all_components_static_with_collision": (
                    self.physical_geometry_passed
                ),
            },
            "experimental_preentry_reference_bias_yz_mm": list(
                ARGS.preentry_reference_bias_yz_mm
            ),
            "visual_preentry_application": (
                self.visual_preentry_application
            ),
            "control_outcome": self.control_outcome,
            "frames": self.runtime_records,
            "passed": self.runtime_passed(),
            "boundary": (
                "The fixed rig is visible, static and collidable. Any visual "
                "correction is bounded to the outside-mouth Y/Z pre-entry "
                "target and is disabled before force_insert_new."
            ),
        }
        output_path.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return output_path

    def passed(self) -> bool:
        return bool(
            self.record is not None
            and bool(self.record["passed"])
            and self.dynamic_clearance_passed()
            and self.runtime_passed()
        )

    def write_audit(self) -> Path | None:
        if not self.requested or self.record is None:
            return None
        output_dir = ARGS.fixed_bay_camera_audit_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = dict(self.record)
        payload["dynamic_clearance"] = {
            "method": (
                "every-fourth-step conservative AABB sweep of every physical "
                "fixed-rig component against every visible robot mesh and "
                "both battery bodies"
            ),
            "required_minimum_m": (
                FIXED_BAY_CAMERA_MIN_DYNAMIC_CLEARANCE_M
            ),
            "sample_count": self.clearance_sample_count // 4,
            "minimum_signed_clearance_m": (
                None
                if not np.isfinite(self.minimum_dynamic_clearance_m)
                else round(self.minimum_dynamic_clearance_m, 7)
            ),
            "minimum_event": self.minimum_dynamic_clearance_event,
            "passed": self.dynamic_clearance_passed(),
        }
        payload["passed"] = self.passed()
        audit_path = output_dir / self.audit_filename
        audit_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return audit_path


def add_fixed_bay_rgbd_probe() -> FixedBayRgbdProbe | None:
    """Create the world-fixed Step 23 physical RGB-D rig when requested."""

    if ARGS.fixed_bay_camera_audit_dir is None:
        return None
    position = np.asarray(ARGS.fixed_bay_camera_position, dtype=float)
    mouth_center = np.array(
        [
            NOMINAL_BATTERY_BAY_GUIDE_ENTRY_X,
            NOMINAL_BATTERY_BAY_POSITION[1],
            NOMINAL_BATTERY_BAY_POSITION[2],
        ]
    )
    orientation = camera_ros_orientation_from_forward_up(
        forward=mouth_center - position,
        up_hint=np.array([0.0, 0.0, 1.0]),
    )
    root = UsdGeom.Xform.Define(
        get_current_stage(),
        FIXED_BAY_CAMERA_ROOT_PATH,
    ).GetPrim()
    root.SetCustomDataByKey(
        "role",
        "Step 23.3 physical fixed RGB-D rig with static collision support",
    )
    root.SetCustomDataByKey("robot_motion_state_added", False)
    root.SetCustomDataByKey("physical_support_collision_enabled", True)
    camera = Camera(
        prim_path=FIXED_BAY_CAMERA_PATH,
        name="fixed_bay_rgbd_probe",
        frequency=EYE_IN_HAND_FREQUENCY_HZ,
        resolution=FIXED_BAY_CAMERA_RESOLUTION,
    )
    camera.set_world_pose(
        position=position,
        orientation=orientation,
        camera_axes="ros",
    )
    add_fixed_bay_physical_rig(
        camera_position_world_m=position,
        camera_orientation_ros_wxyz=orientation,
    )
    return FixedBayRgbdProbe(camera)


def add_eye_in_hand_rgbd_camera() -> EyeInHandRgbdRig:
    """Attach the step-21 sensor with a continuous flange-side bracket."""
    stage = get_current_stage()
    forward = EYE_IN_HAND_LOOK_AT_FLANGE - EYE_IN_HAND_TRANSLATION_FLANGE
    orientation_ros = camera_ros_orientation_from_forward_up(
        forward=forward,
        up_hint=np.array([0.0, 0.0, -1.0]),
    )
    actual_camera_translation = (
        EYE_IN_HAND_TRANSLATION_FLANGE
        + np.asarray(
            ARGS.wrist_mount_translation_error_mm,
            dtype=float,
        )
        / 1000.0
    )
    actual_camera_orientation = quaternion_multiply(
        orientation_ros,
        step_24_local_error_quaternion(
            ARGS.wrist_mount_rpy_error_deg
        ),
    )
    actual_camera_orientation /= np.linalg.norm(
        actual_camera_orientation
    )
    root = UsdGeom.Xform.Define(stage, EYE_IN_HAND_ROOT_PATH).GetPrim()
    root.SetCustomDataByKey("role", "stage-7 step-21 eye-in-hand RGB-D sensor rig")
    root.SetCustomDataByKey("extrinsic_parent", END_EFFECTOR_PRIM_PATH)
    root.SetCustomDataByKey("resolution", f"{EYE_IN_HAND_RESOLUTION[0]}x{EYE_IN_HAND_RESOLUTION[1]}")
    root.SetCustomDataByKey("frequency_hz", EYE_IN_HAND_FREQUENCY_HZ)
    root.SetCustomDataByKey("collision_envelope_enabled", EYE_IN_HAND_COLLISION_ENVELOPE_ENABLED)
    root.SetCustomDataByKey(
        "mass_model",
        "not calibrated; enable collision only after the final camera is selected",
    )
    root.SetCustomDataByKey(
        "step_24_physical_mount_translation_error_mm",
        json.dumps(list(ARGS.wrist_mount_translation_error_mm)),
    )
    root.SetCustomDataByKey(
        "step_24_physical_mount_rpy_error_deg",
        json.dumps(list(ARGS.wrist_mount_rpy_error_deg)),
    )
    # Keep the source camera-to-mount relationship, then join that real
    # one-piece bracket to the existing circular flange plate with a continuous
    # machined-looking adapter.  All parts remain visual until the final sensor
    # mass and collision geometry are measured.
    mount_translation = add_realsense_visual_model(
        orientation_ros=orientation_ros,
        forward=forward,
    )
    add_visual_cylinder_between(
        EYE_IN_HAND_FLANGE_ADAPTER_PATH,
        start=np.array([-0.012, -0.039, 0.031]),
        end=mount_translation,
        radius=0.009,
        color=np.array([0.10, 0.12, 0.15]),
    )
    camera = Camera(
        prim_path=EYE_IN_HAND_CAMERA_PATH,
        name="eye_in_hand_rgbd_camera",
        frequency=EYE_IN_HAND_FREQUENCY_HZ,
        resolution=EYE_IN_HAND_RESOLUTION,
    )
    camera.set_local_pose(
        translation=actual_camera_translation,
        orientation=actual_camera_orientation,
        camera_axes="ros",
    )
    return EyeInHandRgbdRig(camera)


def set_prim_visible(prim_path: str, visible: bool) -> None:
    prim = get_current_stage().GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    imageable = UsdGeom.Imageable(prim)
    imageable.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)


def add_robotiq_visual_model() -> None:
    """Attach the imported Robotiq 2F-85 USD as a physics-free visual shell."""
    if not LOCAL_ROBOTIQ_2F85_USD_PATH.exists():
        carb.log_warn(f"Robotiq 2F-85 visual USD not found: {LOCAL_ROBOTIQ_2F85_USD_PATH}")
        return
    add_reference_to_stage(str(LOCAL_ROBOTIQ_2F85_USD_PATH), PHYSICAL_GRIPPER_ROOT_PATH)
    SingleXFormPrim(PHYSICAL_GRIPPER_ROOT_PATH).set_local_pose(
        translation=np.array([0.0, 0.0, 0.075]),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
    )
    root = get_current_stage().GetPrimAtPath(PHYSICAL_GRIPPER_ROOT_PATH)
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)


class Robotiq2F85CommandInterface:
    """Minimal command surface shared by simulation and future hardware backends."""

    backend_name = "abstract"

    def command_open(self, speed: float = ROBOTIQ_2F85_DEFAULT_SPEED, force: float = ROBOTIQ_2F85_DEFAULT_FORCE) -> None:
        raise NotImplementedError

    def command_close(self, speed: float = ROBOTIQ_2F85_DEFAULT_SPEED, force: float = ROBOTIQ_2F85_DEFAULT_FORCE) -> None:
        raise NotImplementedError

    def move_to_width(
        self,
        width: float,
        *,
        speed: float = ROBOTIQ_2F85_DEFAULT_SPEED,
        force: float = ROBOTIQ_2F85_DEFAULT_FORCE,
        command_name: str = "move_to_width",
    ) -> None:
        raise NotImplementedError

    def interface_status(self) -> dict[str, float | int | str | bool]:
        raise NotImplementedError


class RealRobotiq2F85Interface(Robotiq2F85CommandInterface):
    """Placeholder for the future real Robotiq driver backend.

    The project currently has no confirmed fieldbus, port, ROS stack or Modbus
    setup.  Keeping this explicit prevents the simulation proxy from being
    mistaken for a completed hardware interface.
    """

    backend_name = "real_placeholder_not_connected"

    def __init__(self) -> None:
        raise RuntimeError("Real Robotiq 2F-85 hardware interface is not configured in this simulation project")


class PhysicalRobotiq2F85Gripper(Robotiq2F85CommandInterface):
    """Robotiq 2F-85 contact model driven by force-limited prismatic pads.

    The public command methods intentionally mirror the real Robotiq command
    vocabulary: open, close, move-to-width, speed and force.  In this Isaac Sim
    stage they drive simplified collision pads co-located with the imported
    visible fingertips.  The pads use an explicit rubber/plastic friction pair
    and split the total commanded clamp force between the two jaws.
    """

    backend_name = "isaacsim_force_limited_friction_contact"

    def __init__(
        self,
        left_finger: DynamicCuboid,
        right_finger: DynamicCuboid,
        stem: SingleXFormPrim,
        palm: SingleXFormPrim,
        left_drive: UsdPhysics.DriveAPI,
        right_drive: UsdPhysics.DriveAPI,
    ) -> None:
        self.left_finger = left_finger
        self.right_finger = right_finger
        self.stem = stem
        self.palm = palm
        self.left_drive = left_drive
        self.right_drive = right_drive
        self.aperture = GRIPPER_OPEN_APERTURE
        self.measured_aperture = GRIPPER_OPEN_APERTURE
        self.visual_aperture = GRIPPER_OPEN_APERTURE
        self.target_aperture = GRIPPER_OPEN_APERTURE
        self.commanded_speed = ROBOTIQ_2F85_DEFAULT_SPEED
        self.commanded_force = ROBOTIQ_2F85_DEFAULT_FORCE
        self.active_command = "open"
        self.command_count = 0
        self.max_commanded_force = 0.0
        self.max_commanded_speed = 0.0
        self.max_aperture_step = 0.0
        self.max_estimated_pad_pressure = 0.0
        self.collisions_enabled = False
        self.max_mount_error = 0.0
        self.max_mount_error_state = "not_observed"
        self.max_base_mount_error = 0.0
        self.visual_link_default_translations = self._capture_visual_link_translations()
        self.sync_visual_to_aperture(self.visual_aperture)

    def open_step(self, max_delta: float | None = None) -> None:
        self.command_open()
        self._advance_aperture_toward_target(
            max_delta
            if max_delta is not None
            else (GRIPPER_OPEN_APERTURE - GRIPPER_CLOSED_APERTURE)
            / (GRIPPER_COMMAND_STEPS / 2)
        )

    def close_step(self) -> None:
        self.command_close()
        if self.aperture > GRIPPER_FAST_APERTURE:
            delta = (GRIPPER_OPEN_APERTURE - GRIPPER_FAST_APERTURE) / 30.0
        else:
            delta = (GRIPPER_FAST_APERTURE - GRIPPER_CLOSED_APERTURE) / 60.0
        self._advance_aperture_toward_target(delta)

    def command_open(
        self,
        speed: float = ROBOTIQ_2F85_DEFAULT_SPEED,
        force: float = ROBOTIQ_2F85_DEFAULT_FORCE,
    ) -> None:
        """Command the proxy through the same width/speed/force fields used by hardware."""
        self.move_to_width(GRIPPER_OPEN_APERTURE, speed=speed, force=force, command_name="open")

    def command_close(
        self,
        speed: float = ROBOTIQ_2F85_DEFAULT_SPEED,
        force: float = ROBOTIQ_2F85_DEFAULT_FORCE,
    ) -> None:
        """Close to the task-specific battery holding width, not to hard zero."""
        self.move_to_width(GRIPPER_CLOSED_APERTURE, speed=speed, force=force, command_name="close")

    def move_to_width(
        self,
        width: float,
        *,
        speed: float = ROBOTIQ_2F85_DEFAULT_SPEED,
        force: float = ROBOTIQ_2F85_DEFAULT_FORCE,
        command_name: str = "move_to_width",
    ) -> None:
        """Set a Robotiq-style width target for the collision proxy.

        Width is clamped to the 2F-85 range.  The total Robotiq force command is
        split between the two opposed USD pad drives.
        """
        target = float(np.clip(width, ROBOTIQ_2F85_MIN_WIDTH, ROBOTIQ_2F85_MAX_WIDTH))
        speed = max(0.0, float(speed))
        force = float(np.clip(force, 0.0, ROBOTIQ_2F85_MAX_COMMAND_FORCE))
        command_changed = (
            command_name != self.active_command
            or abs(target - self.target_aperture) > ROBOTIQ_INTERFACE_WIDTH_TOLERANCE
            or abs(speed - self.commanded_speed) > 1e-6
            or abs(force - self.commanded_force) > 1e-6
        )
        if command_changed:
            self.command_count += 1
        self.active_command = command_name
        self.target_aperture = target
        self.commanded_speed = speed
        self.commanded_force = force
        per_pad_force_limit = 0.5 * force
        pad_stiffness = per_pad_force_limit / ROBOTIQ_PAD_DESIGN_COMPRESSION
        self.left_drive.GetStiffnessAttr().Set(pad_stiffness)
        self.right_drive.GetStiffnessAttr().Set(pad_stiffness)
        self.left_drive.GetMaxForceAttr().Set(per_pad_force_limit)
        self.right_drive.GetMaxForceAttr().Set(per_pad_force_limit)
        self.max_commanded_force = max(self.max_commanded_force, force)
        self.max_commanded_speed = max(self.max_commanded_speed, speed)

    def _advance_aperture_toward_target(self, max_delta: float) -> None:
        error = self.target_aperture - self.aperture
        previous_aperture = self.aperture
        if abs(error) <= max_delta:
            self.aperture = self.target_aperture
        else:
            self.aperture += float(np.sign(error) * max_delta)
        self.max_aperture_step = max(self.max_aperture_step, abs(self.aperture - previous_aperture))
        self._write_drive_targets()

    def _write_drive_targets(self) -> None:
        center_offset = self.aperture / 2.0 + FINGER_THICKNESS / 2.0
        self.left_drive.GetTargetPositionAttr().Set(center_offset)
        self.right_drive.GetTargetPositionAttr().Set(-center_offset)

    def _capture_visual_link_translations(self) -> dict[str, Gf.Vec3d]:
        translations: dict[str, Gf.Vec3d] = {}
        stage = get_current_stage()
        for path in [*ROBOTIQ_VISUAL_LEFT_PATHS, *ROBOTIQ_VISUAL_RIGHT_PATHS]:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    value = op.Get()
                    translations[path] = Gf.Vec3d(float(value[0]), float(value[1]), float(value[2]))
                    break
        return translations

    def sync_visual_to_aperture(self, measured_aperture: float) -> None:
        """Put visible fingertips on the measured collision-pad contact planes."""
        stage = get_current_stage()
        center_offset = measured_aperture / 2.0 + FINGER_THICKNESS / 2.0
        left_delta = -center_offset - ROBOTIQ_VISUAL_LEFT_PAD_DEFAULT_Y
        right_delta = center_offset - ROBOTIQ_VISUAL_RIGHT_PAD_DEFAULT_Y
        for paths, delta in ((ROBOTIQ_VISUAL_LEFT_PATHS, left_delta), (ROBOTIQ_VISUAL_RIGHT_PATHS, right_delta)):
            for path in paths:
                default_translation = self.visual_link_default_translations.get(path)
                if default_translation is None:
                    continue
                prim = stage.GetPrimAtPath(path)
                if not prim.IsValid():
                    continue
                for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                    if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                        op.Set(Gf.Vec3d(default_translation[0], default_translation[1] + delta, default_translation[2]))
                        break

    def is_width_reached(self) -> bool:
        target_reached = abs(self.measured_aperture - self.target_aperture) <= ROBOTIQ_INTERFACE_WIDTH_TOLERANCE
        battery_contacted = (
            self.active_command == "close"
            and self.measured_aperture
            <= ANAFI_BATTERY_VISUAL_SIZE[1] + ROBOTIQ_INTERFACE_WIDTH_TOLERANCE
        )
        return bool(target_reached or battery_contacted)

    def is_holding_width(self) -> bool:
        return self.measured_aperture <= ANAFI_BATTERY_VISUAL_SIZE[1] + ROBOTIQ_INTERFACE_WIDTH_TOLERANCE

    def is_grasping_battery(self, battery: DynamicCuboid) -> bool:
        battery_position, _ = battery.get_world_pose()
        tool_center, _, _ = self.get_tool_center()
        expected_tool_center = battery_position + BATTERY_GRASP_POINT_OFFSET
        center_error = float(np.linalg.norm(expected_tool_center - tool_center))
        width_ready = self.measured_aperture <= BATTERY_SIZE[1] + ROBOTIQ_INTERFACE_WIDTH_TOLERANCE
        return bool(self.collisions_enabled and width_ready and center_error <= 0.020)

    def estimate_pad_pressure(self, pad_reaction_force: float) -> float:
        pressure = float(pad_reaction_force / max(2.0 * ROBOTIQ_PAD_CONTACT_AREA, 1e-9))
        self.max_estimated_pad_pressure = max(self.max_estimated_pad_pressure, pressure)
        return pressure

    def tcp_offset_from_flange(self) -> np.ndarray:
        return np.array([0.0, 0.0, FLANGE_TO_GRIP_POINT_OFFSET])

    def mounting_summary(self) -> dict[str, float]:
        return {
            "flange_to_tcp_z_m": FLANGE_TO_GRIP_POINT_OFFSET,
            "palm_local_z_m": GRIPPER_PALM_LOCAL_Z,
            "stem_local_z_m": GRIPPER_STEM_LOCAL_Z,
            "mount_local_z_m": GRIPPER_MOUNT_LOCAL_Z,
            "pad_width_m": FINGER_WIDTH,
            "pad_thickness_m": FINGER_THICKNESS,
            "pad_length_m": FINGER_LENGTH,
            "pad_contact_area_m2": ROBOTIQ_PAD_CONTACT_AREA,
            "nominal_pad_mu": ROBOTIQ_PAD_NOMINAL_FRICTION_COEFFICIENT,
        }

    def interface_status(self) -> dict[str, float | int | str | bool]:
        return {
            "backend": self.backend_name,
            "command": self.active_command,
            "target_width_m": self.target_aperture,
            "actual_width_m": self.measured_aperture,
            "visual_width_m": self.visual_aperture,
            "speed_m_s": self.commanded_speed,
            "force_n": self.commanded_force,
            "max_force_n": self.max_commanded_force,
            "max_speed_m_s": self.max_commanded_speed,
            "max_width_step_m": self.max_aperture_step,
            "max_pad_pressure_pa": self.max_estimated_pad_pressure,
            "width_reached": self.is_width_reached(),
            "holding_width": self.is_holding_width(),
            "command_count": self.command_count,
        }

    def set_collisions_enabled(self, enabled: bool) -> None:
        for finger_path in (LEFT_FINGER_PATH, RIGHT_FINGER_PATH):
            root = get_current_stage().GetPrimAtPath(finger_path)
            for prim in Usd.PrimRange(root):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(enabled)
        self.collisions_enabled = enabled

    @staticmethod
    def get_tool_center() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        rotation = quats_to_rot_matrices(flange_orientation)
        tool_center = flange_position + rotation @ np.array([0.0, 0.0, FLANGE_TO_GRIP_POINT_OFFSET])
        return tool_center, flange_orientation, rotation

    def sync_to_flange(self, controller_state: str | None = None) -> None:
        tool_center, _, rotation = self.get_tool_center()
        flange_position, _ = get_world_pose(END_EFFECTOR_PRIM_PATH)
        expected_palm = flange_position + rotation @ np.array([0.0, 0.0, GRIPPER_PALM_LOCAL_Z])
        palm_position, _ = self.palm.get_world_pose()
        self.max_base_mount_error = max(
            self.max_base_mount_error, float(np.linalg.norm(palm_position - expected_palm))
        )
        left_position, _ = self.left_finger.get_world_pose()
        right_position, _ = self.right_finger.get_world_pose()
        self.measured_aperture = max(
            0.0, float(np.linalg.norm(left_position - right_position) - FINGER_THICKNESS)
        )
        visual_target_aperture = self.measured_aperture
        if (
            self.active_command == "close"
            and controller_state not in {"close_old", "close_new"}
        ):
            # After physical contact is established, keep the accepted visual
            # jaw width fixed.  The hidden force-driven pads remain fully live,
            # but their sub-millimetre solver motion must not shimmer through
            # the non-physical Robotiq display mesh while carrying a pack.
            visual_target_aperture = self.visual_aperture
        if (
            self.active_command == "open"
            and abs(self.aperture - self.target_aperture)
            <= ROBOTIQ_INTERFACE_WIDTH_TOLERANCE
        ):
            # Once an unloaded open command is complete, render the exact
            # commanded width.  The hidden force-driven pads can retain
            # sub-millimetre solver motion while the robot moves quickly; that
            # motion must not shimmer through the physics-free visual shell.
            visual_target_aperture = self.target_aperture
        visual_error = visual_target_aperture - self.visual_aperture
        visual_aperture_changed = False
        if abs(visual_error) > ROBOTIQ_VISUAL_APERTURE_DEADBAND_M:
            self.visual_aperture += float(
                np.clip(
                    visual_error,
                    -ROBOTIQ_VISUAL_APERTURE_MAX_STEP_M,
                    ROBOTIQ_VISUAL_APERTURE_MAX_STEP_M,
                )
            )
            visual_aperture_changed = True
        # Re-authoring identical Xform attributes every physics frame
        # invalidates the renderer's transform history even though the jaws
        # have not moved.  That is especially visible as shimmer on the thin
        # inner-finger edges during the empty-bay observation.  The physical
        # pads remain live; update only when the display aperture really
        # changes.
        if visual_aperture_changed:
            self.sync_visual_to_aperture(self.visual_aperture)
        mount_error = float(
            np.linalg.norm((left_position + right_position) / 2.0 - tool_center)
        )
        if mount_error > self.max_mount_error:
            self.max_mount_error = mount_error
            self.max_mount_error_state = controller_state or "settling_or_keep_open"

    def print_fingertip_diagnostics(self, label: str, battery: DynamicCuboid) -> None:
        battery_position, _ = battery.get_world_pose()
        left_position, _ = self.left_finger.get_world_pose()
        right_position, _ = self.right_finger.get_world_pose()
        separation = float(np.linalg.norm(left_position - right_position))
        inner_aperture = max(0.0, separation - FINGER_THICKNESS)
        print(
            f"  {label}: left={np.round(left_position, 4)}, "
            f"right={np.round(right_position, 4)}, battery={np.round(battery_position, 4)}, "
            f"tip separation={separation * 1000.0:.1f} mm, "
            f"inner aperture={inner_aperture * 1000.0:.1f} mm"
        )


class BatterySwapController:
    """Deterministic old-battery removal and new-battery insertion state machine."""

    def __init__(
        self,
        robot: Robot,
        gripper: PhysicalRobotiq2F85Gripper,
        old_battery: DynamicCuboid,
        new_battery: DynamicCuboid,
        old_bay_contact_view: RigidContactView,
        bay_contact_view: RigidContactView,
        gripper_bay_contact_view: RigidContactView,
        battery_carrier_contact_view: RigidContactView,
        gripper_carrier_contact_view: RigidContactView,
        robot_carrier_contact_view: RigidContactView,
        gripper_workcell_contact_view: RigidContactView,
        robot_workcell_contact_view: RigidContactView,
    ) -> None:
        self.robot = robot
        self.gripper = gripper
        self.old_battery = old_battery
        self.new_battery = new_battery
        self.old_bay_contact_view = old_bay_contact_view
        self.bay_contact_view = bay_contact_view
        self.gripper_bay_contact_view = gripper_bay_contact_view
        self.battery_carrier_contact_view = battery_carrier_contact_view
        self.gripper_carrier_contact_view = gripper_carrier_contact_view
        self.robot_carrier_contact_view = robot_carrier_contact_view
        self.gripper_workcell_contact_view = gripper_workcell_contact_view
        self.robot_workcell_contact_view = robot_workcell_contact_view
        self.max_old_extraction_lateral_force = 0.0
        self.max_old_extraction_wall_force = 0.0
        self.max_old_extraction_support_force = 0.0
        self.old_extraction_precenter_stable_steps = 0
        self.old_release_support_overload_steps = 0
        self.old_extraction_clearance_guard_active = False
        self.filtered_old_support_force = 0.0
        self.max_lateral_bay_force = 0.0
        self.max_axial_bay_force = 0.0
        self.max_gripper_bay_force = 0.0
        self.max_battery_carrier_force = 0.0
        self.max_gripper_carrier_force = 0.0
        self.max_robot_carrier_force = 0.0
        self.max_gripper_workcell_force = 0.0
        self.max_robot_workcell_force = 0.0
        self.max_component_force_norm = {label: 0.0 for label in CONTACT_COMPONENT_LABELS}
        self.max_component_lateral_force = {label: 0.0 for label in CONTACT_COMPONENT_LABELS}
        self.max_equivalent_environment_force = 0.0
        self.max_equivalent_environment_torque = 0.0
        self.max_estimated_tool_pad_force = 0.0
        self.max_estimated_tool_pad_torque = 0.0
        self.max_estimated_pad_pressure = 0.0
        self.max_grasp_slip = 0.0
        self.max_old_grasp_slip = 0.0
        self.max_new_grasp_slip = 0.0
        self.max_supported_recycle_axial_unload = 0.0
        self.recycle_support_unload_seen = False
        self.grasp_slip_reference: np.ndarray | None = None
        self.gripper_bay_contact_steps = 0
        self.carrier_contact_steps = {
            "battery": 0,
            "gripper": 0,
            "robot": 0,
        }
        self.workcell_contact_steps = {
            "gripper": 0,
            "robot": 0,
        }
        self.min_old_extraction_clearance = float("inf")
        self.min_old_extraction_clearance_y = float("inf")
        self.min_old_extraction_clearance_z = float("inf")
        self.old_extraction_load_transfer_executed = False
        self.min_new_insertion_clearance = float("inf")
        self.lateral_contact_steps = 0
        self.horizontal_insert_clearance_guard_active = False
        self.horizontal_insert_local_dls_steps = 0
        self.last_horizontal_insert_battery_x: float | None = None
        self.current_horizontal_insert_battery_vx = 0.0
        self.horizontal_precontact_target_x: float | None = None
        self.horizontal_precontact_stable_steps = 0
        self.filtered_axial_force = 0.0
        self.axial_trace_rows: list[dict[str, float | int | bool]] = []
        self.contact_breakdown_rows: list[dict[str, float | int | bool]] = []
        self.ik_stability_rows: list[dict[str, float | int | bool | str]] = []
        self.ik_stability_last_flange_x: float | None = None
        self.ik_stability_last_battery_x: float | None = None
        self.ik_stability_last_step: int | None = None
        self.last_insert_battery_z: float | None = None
        self.current_insert_battery_vz = 0.0
        self.axial_precontact_target_z: float | None = None
        self.axial_precontact_stable_steps = 0
        self.recycle_hold_position: np.ndarray | None = None
        self.recycle_hold_orientation: np.ndarray | None = None
        self.recycle_descent_reference_position: np.ndarray | None = None
        self.last_recycle_battery_position: np.ndarray | None = None
        self.recycle_position_history: list[np.ndarray] = []
        self.axial_first_contact_seen = False
        self.axial_first_contact_steps = 0
        self.horizontal_insert_contact_free_steps = 0
        self.contact_qualified_seat_steps = 0
        self.insertion_completion_mode = "not_completed"
        self.axial_admittance_position = 0.0
        self.axial_admittance_velocity = 0.0
        self.max_axial_admittance_velocity = 0.0
        self.max_axial_admittance_step = 0.0
        self.max_axial_force_error = 0.0
        self.axial_admittance_energy = 0.0
        self.preentry_reference_bias_world_m = np.asarray(
            [
                0.0,
                ARGS.preentry_reference_bias_yz_mm[0] / 1000.0,
                ARGS.preentry_reference_bias_yz_mm[1] / 1000.0,
            ],
            dtype=float,
        )
        self.visual_preentry_correction_world_m = np.zeros(3)
        self.new_bay_reference_position = (
            NOMINAL_BATTERY_BAY_POSITION.copy()
        )
        # Keep the guide-frame grasp pose independent from vertical datum
        # error.  Step 27 adds a fixed, offline-calibrated Y compensation for
        # the asymmetric physical jaw closure; the full visual Y/Z estimate is
        # still used as the constrained extraction centreline.
        self.old_grasp_reference_position = (
            NOMINAL_BATTERY_BAY_POSITION.copy()
        )
        self.old_extraction_reference_position = (
            NOMINAL_BATTERY_BAY_POSITION.copy()
        )
        self.old_extraction_reference_position[2] -= (
            BATTERY_BAY_CLEARANCE
            - OLD_EXTRACTION_TARGET_BOTTOM_CLEARANCE
        )
        self.visual_preentry_correction_configured = False
        self.visual_preentry_executed = False
        self.visual_preentry_true_yz_error_m = 0.0
        self.visual_preentry_target_error_m = 0.0
        self.visual_preentry_outside_mouth_gap_m = 0.0
        self.max_new_battery_transit_angle_rad = 0.0
        self.old_grasp_visual_correction_world_m = np.zeros(3)
        self.old_grasp_visual_estimate_world_m = np.zeros(3)
        self.old_grasp_visual_gate_configured = False
        self.old_grasp_visual_gate_executed = False
        self.old_grasp_visual_target_error_m = float("nan")
        self.old_transport_lock_engaged = False
        self.old_transport_lock_engage_position: np.ndarray | None = None
        solver_config = load_supported_lula_kinematics_solver_config(LULA_ROBOT_NAME)
        if solver_config is None:
            raise RuntimeError(f"Isaac Sim has no Lula kinematics configuration for {LULA_ROBOT_NAME}")

        lula_solver = LulaKinematicsSolver(**solver_config)
        self.ik = ArticulationKinematicsSolver(robot, lula_solver, END_EFFECTOR_FRAME)
        self.controller = robot.get_articulation_controller()

        (
            empty_bay_route_flange_position,
            empty_bay_route_flange_orientation,
        ) = empty_bay_route_observation_flange_pose()
        self.targets = {
            "approach_old": tool_position_for_object(
                NOMINAL_BATTERY_BAY_POSITION,
                APPROACH_CLEARANCE,
            ),
            "descend_old": tool_position_for_object(
                NOMINAL_BATTERY_BAY_POSITION
            ),
            "lift_old": tool_position_for_object(EXTRACTED_BATTERY_POSITION, APPROACH_CLEARANCE),
            "transfer_old": tool_position_for_object(RECYCLE_POSITION, APPROACH_CLEARANCE),
            "descend_recycle": tool_position_for_object(RECYCLE_POSITION, 0.002),
            "retreat_recycle": tool_position_for_object(RECYCLE_POSITION, APPROACH_CLEARANCE),
            "clear_old_recycle_safe": tool_position_for_object(
                RECYCLE_POSITION,
                OLD_RECYCLE_SAFE_CLEARANCE,
            ),
            "observe_empty_bay_route": empty_bay_route_flange_position,
            "depart_empty_bay_safe": EMPTY_BAY_SAFE_DEPART_FLANGE_POSITION,
            "approach_new": tool_position_for_object(NEW_BATTERY_POSITION, APPROACH_CLEARANCE),
            "descend_new": tool_position_for_object(NEW_BATTERY_POSITION),
            # Finish the necessary vertical lift at the same height used by
            # the transfer.  This prevents the old diagonal joint-space sweep
            # from carrying a low battery/arm through the ANAFI envelope.
            "lift_new": tool_position_for_object(
                NEW_BATTERY_POSITION,
                NEW_BATTERY_TRANSIT_CENTER_Z - NEW_BATTERY_POSITION[2],
            ),
            "transfer_new": tool_position_for_object(PRE_ENTRY_BATTERY_POSITION, APPROACH_CLEARANCE),
            "descend_bay": tool_position_for_object(PRE_ENTRY_BATTERY_POSITION),
            "retreat_bay": tool_position_for_object(PRE_ENTRY_BATTERY_POSITION, APPROACH_CLEARANCE),
        }
        self.target_orientations: dict[str, np.ndarray] = {
            "descend_old": quaternion_multiply(
                np.array(
                    [
                        np.cos(OLD_GRASP_MECHANICAL_ROLL_BIAS / 2.0),
                        np.sin(OLD_GRASP_MECHANICAL_ROLL_BIAS / 2.0),
                        0.0,
                        0.0,
                    ]
                ),
                TOOL_DOWN_ORIENTATION,
            ),
            "observe_empty_bay_route": empty_bay_route_flange_orientation,
            "depart_empty_bay_safe": TOOL_DOWN_ORIENTATION,
        }
        self.MOTION_STATES = set(self.targets)
        self.sequence = [
            "approach_old",
            "descend_old",
            "align_old",
            "close_old",
            "release_latch",
            "extract_old",
            "lift_old",
            "transfer_old",
            "correct_old_recycle",
            "descend_recycle",
            "open_old",
            *(
                ["clear_old_recycle_safe", "observe_empty_bay_route"]
                if ARGS.enable_wrist_empty_bay_route_observation
                else ["retreat_recycle"]
            ),
            *(
                ["depart_empty_bay_safe"]
                if ARGS.enable_wrist_empty_bay_route_observation
                else []
            ),
            "approach_new",
            "descend_new",
            "align_new",
            "close_new",
            "lift_new",
            "transfer_new",
            "pre_entry_align_new",
            "force_insert_new",
            "open_new",
            "retreat_bay",
            "done",
        ]
        self.index = 0
        self.steps_in_state = 0
        self.stable_steps = 0
        self.ik_failures = 0
        self.failed = False
        self.failure_reason = ""
        self.grasp_offset = np.zeros(3)
        self.grasp_flange_orientation: np.ndarray | None = None
        self.render_hold_state: str | None = None
        self.render_hold_frames = 0
        self.render_hold_flange_anchor: np.ndarray | None = None
        self.render_hold_battery_anchor: np.ndarray | None = None
        self.render_hold_joint_anchor: np.ndarray | None = None
        self.render_hold_visual_aperture_anchor: float | None = None
        self.render_hold_last_flange: np.ndarray | None = None
        self.render_hold_last_battery: np.ndarray | None = None
        self.render_hold_last_joints: np.ndarray | None = None
        self.render_hold_max_flange_delta = 0.0
        self.render_hold_max_battery_delta = 0.0
        self.render_hold_max_joint_delta = 0.0
        self.render_hold_max_visual_aperture_delta = 0.0
        self.render_hold_world_paused = False
        print(f"STATE -> {self.state}")

    def _active_battery(self) -> DynamicCuboid:
        return self.old_battery if self.state.endswith("old") or self.state in {
            "release_latch", "extract_old", "lift_old", "transfer_old", "descend_recycle", "correct_old_recycle", "open_old"
        } else self.new_battery

    def _pick_position(self) -> np.ndarray:
        if "old" in self.state:
            return self.old_grasp_reference_position
        return NEW_BATTERY_POSITION

    @property
    def state(self) -> str:
        return self.sequence[self.index]

    @property
    def done(self) -> bool:
        return self.state == "done"

    def set_visual_preentry_correction(
        self,
        correction_world_m: np.ndarray,
    ) -> np.ndarray:
        """Configure one bounded correction before new-pack pre-entry."""

        correction = np.asarray(correction_world_m, dtype=float)
        if correction.shape != (3,) or not np.all(np.isfinite(correction)):
            raise ValueError("Visual pre-entry correction must be finite XYZ")
        if abs(float(correction[0])) > 1e-12:
            raise ValueError("Visual pre-entry correction cannot change X")
        if (
            float(np.linalg.norm(correction[1:]))
            > VISUAL_PREENTRY_MAX_CORRECTION_M
        ):
            raise ValueError("Visual pre-entry correction exceeds 3 mm")
        if self.state not in {
            "lift_old",
            "retreat_recycle",
            "observe_empty_bay_route",
        }:
            raise RuntimeError(
                "Visual pre-entry correction was configured outside the "
                "approved wrist-extraction or fixed-bay recycle boundary"
            )
        applied_correction = correction.copy()
        if (
            ARGS.enable_wrist_old_bay_datum_correction
            and not ARGS.enable_step28_safe_bay_datum_arbitration
            and np.linalg.norm(self.old_grasp_visual_correction_world_m[1:])
            > 0.0
        ):
            disagreement = float(
                np.linalg.norm(
                    correction[1:]
                    - self.old_grasp_visual_correction_world_m[1:]
                )
            )
            if disagreement > WRIST_OLD_EMPTY_BAY_FUSION_MAX_DISAGREEMENT_M:
                print(
                    "  Step 24.3 bay-observation fusion rejected: "
                    f"disagreement={disagreement * 1000.0:.3f} mm; "
                    "the post-removal empty-bay observation remains the "
                    "authoritative new-pack pre-entry datum"
                )
            else:
                applied_correction[1:] = 0.5 * (
                    correction[1:]
                    + self.old_grasp_visual_correction_world_m[1:]
                )
                print(
                    "  Step 24.3 independent bay observations fused: "
                    "old_pack_yz_mm="
                    f"{np.round(self.old_grasp_visual_correction_world_m[1:] * 1000.0, 4)}, "
                    "empty_bay_yz_mm="
                    f"{np.round(correction[1:] * 1000.0, 4)}, "
                    "applied_yz_mm="
                    f"{np.round(applied_correction[1:] * 1000.0, 4)}, "
                    f"disagreement={disagreement * 1000.0:.4f} mm"
                )
        self.visual_preentry_correction_world_m = (
            applied_correction.copy()
        )
        self.new_bay_reference_position = (
            NOMINAL_BATTERY_BAY_POSITION + applied_correction
        )
        self.visual_preentry_correction_configured = True
        return applied_correction

    def arbitrate_step28_safe_bay_datum(
        self,
        empty_bay_correction_world_m: np.ndarray,
        late_view_preentry_y_m: float | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Use empty-bay RGB-D as a gate while retaining the stable old-pack Y datum."""

        empty = np.asarray(empty_bay_correction_world_m, dtype=float)
        old = np.asarray(self.old_grasp_visual_correction_world_m, dtype=float)
        if empty.shape != (3,) or old.shape != (3,):
            raise ValueError("Malformed Step-28 bay-datum arbitration input")
        if not np.all(np.isfinite(empty)) or not np.all(np.isfinite(old)):
            raise ValueError("Non-finite Step-28 bay-datum arbitration input")
        authority_y = float(old[1])
        if late_view_preentry_y_m is not None:
            authority_y = float(late_view_preentry_y_m)
            if not np.isfinite(authority_y):
                raise ValueError("Non-finite Step-28.6 late-view Y authority")
            if abs(authority_y) > WRIST_OLD_GRASP_MAX_CORRECTION_COMPONENT_M:
                raise ValueError("Step-28.6 late-view Y authority exceeds 1.5 mm")
        y_disagreement = abs(float(empty[1] - authority_y))
        empty_z_magnitude = abs(float(empty[2]))
        maximum_y_disagreement = 0.00125
        maximum_empty_z_magnitude = 0.00150
        accepted = bool(
            self.old_grasp_visual_gate_configured
            and y_disagreement <= maximum_y_disagreement
            and empty_z_magnitude <= maximum_empty_z_magnitude
        )
        effective = np.zeros(3)
        if accepted:
            effective[1] = authority_y
        record = {
            "schema": "step_28_safe_bay_datum_arbitration_v1",
            "accepted": accepted,
            "reason": (
                "empty_bay_consistent_with_old_pack_y_datum"
                if accepted
                else "independent_bay_observations_disagree"
            ),
            "empty_bay_candidate_yz_mm": np.round(
                empty[1:] * 1000.0, 4
            ).tolist(),
            "old_pack_bay_datum_yz_mm": np.round(
                old[1:] * 1000.0, 4
            ).tolist(),
            "preentry_y_authority_source": (
                "step28_6_fixed_nonnegative_late_view_fusion"
                if late_view_preentry_y_m is not None
                else "step28_4_old_pack_bay_datum"
            ),
            "empty_old_y_disagreement_mm": round(
                y_disagreement * 1000.0, 4
            ),
            "maximum_empty_old_y_disagreement_mm": 1.25,
            "empty_bay_z_magnitude_mm": round(
                empty_z_magnitude * 1000.0, 4
            ),
            "maximum_empty_bay_z_magnitude_mm": 1.50,
            "effective_preentry_correction_yz_mm": np.round(
                effective[1:] * 1000.0, 4
            ).tolist(),
            "empty_bay_direct_control_authority": False,
            "old_pack_y_control_authority": accepted,
            "step28_6_late_view_preentry_y_mm": (
                round(authority_y * 1000.0, 4)
                if late_view_preentry_y_m is not None
                else None
            ),
            "visual_z_control_authority": False,
            "disabled_before_force_insert": True,
        }
        return effective, record

    def authorize_old_grasp_from_visual_estimate(
        self,
        estimate_world_m: np.ndarray,
    ) -> None:
        """Authorize the guide-frame grasp from one bounded visual estimate."""

        estimate = np.asarray(estimate_world_m, dtype=float)
        if estimate.shape != (3,) or not np.all(np.isfinite(estimate)):
            raise ValueError("Old-grasp visual estimate must be finite XYZ")
        if abs(float(estimate[2])) > 1e-12:
            raise ValueError("Old-grasp visual estimate cannot change Z")
        if np.any(
            np.abs(estimate[:2])
            > WRIST_OLD_GRASP_MAX_CORRECTION_COMPONENT_M
        ):
            raise ValueError(
                "Old-grasp visual estimate exceeds the 1.5 mm per-axis "
                "guide-frame authorization bound"
            )
        if (
            float(np.linalg.norm(estimate[:2]))
            > WRIST_OLD_GRASP_MAX_CORRECTION_NORM_M
        ):
            raise ValueError(
                "Old-grasp visual estimate exceeds the 2.0 mm guide-frame "
                "authorization norm bound"
            )
        if self.state != "descend_old":
            raise RuntimeError(
                "Old-grasp visual gate was configured outside the "
                "approved approach_old/descend_old boundary"
            )
        if self.old_grasp_visual_gate_configured:
            raise RuntimeError(
                "Old-grasp visual gate may be configured only once"
            )
        self.old_grasp_visual_estimate_world_m = estimate.copy()
        self.old_grasp_visual_gate_configured = True
        print(
            "  wrist old-grasp visual gate authorized guide-frame grasp: "
            f"estimated_XY={np.round(estimate[:2] * 1000.0, 4)} mm, "
            "applied_correction_XY=[0. 0.] mm, "
            "added waypoint/hold/return=False"
        )

    def set_old_bay_datum_from_visual_estimate(
        self,
        correction_world_m: np.ndarray,
    ) -> None:
        """Set the guided-extraction centreline once from wrist RGB-D Y/Z."""

        correction = np.asarray(correction_world_m, dtype=float)
        if correction.shape != (3,) or not np.all(np.isfinite(correction)):
            raise ValueError("Old bay-datum correction must be finite XYZ")
        if abs(float(correction[0])) > 1e-12:
            raise ValueError("Old bay-datum correction cannot change X")
        if np.any(
            np.abs(correction[1:])
            > WRIST_OLD_GRASP_MAX_CORRECTION_COMPONENT_M
        ):
            raise ValueError(
                "Old bay-datum correction exceeds the 1.5 mm per-axis bound"
            )
        if (
            float(np.linalg.norm(correction[1:]))
            > WRIST_OLD_GRASP_MAX_CORRECTION_NORM_M
        ):
            raise ValueError(
                "Old bay-datum correction exceeds the 2.0 mm norm bound"
            )
        if self.state != "descend_old":
            raise RuntimeError(
                "Old bay-datum correction was configured outside the "
                "approved approach_old/descend_old boundary"
            )
        if self.old_grasp_visual_gate_configured:
            raise RuntimeError(
                "Old-grasp visual gate may be configured only once"
            )
        self.old_grasp_visual_estimate_world_m = correction.copy()
        self.old_grasp_visual_correction_world_m = correction.copy()
        grasp_correction = np.zeros(3)
        grasp_correction[1] = (
            float(correction[1]) + OLD_GRASP_MECHANICAL_Y_BIAS
        )
        self.old_grasp_reference_position = (
            NOMINAL_BATTERY_BAY_POSITION + grasp_correction
        )
        self.old_extraction_reference_position = (
            NOMINAL_BATTERY_BAY_POSITION + correction
        )
        self.old_extraction_reference_position[2] -= (
            BATTERY_BAY_CLEARANCE
            - OLD_EXTRACTION_TARGET_BOTTOM_CLEARANCE
        )
        self.targets["descend_old"] = tool_position_for_object(
            self.old_grasp_reference_position
        )
        self.old_grasp_visual_gate_configured = True
        print(
            "  wrist old-bay extraction centreline updated from constrained-pack "
            f"visual proxy: correction_YZ="
            f"{np.round(correction[1:] * 1000.0, 4)} mm, "
            "bounded_grasp_Y_mm="
            f"{grasp_correction[1] * 1000.0:.4f}, "
            f"mechanical_Y_bias_mm={OLD_GRASP_MECHANICAL_Y_BIAS * 1000.0:.4f}, "
            f"mechanical_roll_bias_deg={np.rad2deg(OLD_GRASP_MECHANICAL_ROLL_BIAS):.3f}, "
            "grasp_Z_changed=False, extraction_bottom_clearance_mm="
            f"{OLD_EXTRACTION_TARGET_BOTTOM_CLEARANCE * 1000.0:.3f}, "
            "added waypoint/hold/return=False"
        )

    def _advance(self) -> None:
        if self.render_hold_state == self.state and self.render_hold_frames > 0:
            print(
                "  stationary render hold verified: "
                f"state={self.state}, frames={self.render_hold_frames}, "
                f"flange_span={self.render_hold_max_flange_delta * 1000.0:.4f} mm, "
                f"battery_span={self.render_hold_max_battery_delta * 1000.0:.4f} mm, "
                f"joint_span={self.render_hold_max_joint_delta * 1000.0:.4f} mrad, "
                "visual_aperture_span="
                f"{self.render_hold_max_visual_aperture_delta * 1000.0:.4f} mm"
            )
        if self.render_hold_world_paused:
            world = World.instance()
            if world is None:
                raise RuntimeError("World singleton disappeared during render hold")
            world.play()
            self.render_hold_world_paused = False
        self.render_hold_state = None
        self.render_hold_frames = 0
        self.render_hold_flange_anchor = None
        self.render_hold_battery_anchor = None
        self.render_hold_joint_anchor = None
        self.render_hold_visual_aperture_anchor = None
        self.render_hold_last_flange = None
        self.render_hold_last_battery = None
        self.render_hold_last_joints = None
        self.render_hold_max_flange_delta = 0.0
        self.render_hold_max_battery_delta = 0.0
        self.render_hold_max_joint_delta = 0.0
        self.render_hold_max_visual_aperture_delta = 0.0
        self.index += 1
        self.steps_in_state = 0
        self.stable_steps = 0
        if self.state in {
            "lift_new",
            "transfer_new",
            "pre_entry_align_new",
            "force_insert_new",
        }:
            print(
                "  Step 24.3 new-pack branch joint seed="
                f"{np.round(self.robot.get_joint_positions(), 6)} "
                f"at state={self.state}"
            )
        if self.state == "approach_new":
            self.bay_contact_view.initialize()
            print("  new-battery contact view initialized for constrained insertion")
        if self.state == "extract_old":
            self.lateral_contact_steps = 0
            self.old_extraction_clearance_guard_active = False
        if self.state == "release_latch":
            self.old_extraction_precenter_stable_steps = 0
            self.old_release_support_overload_steps = 0
            self.filtered_old_support_force = 0.0
        if self.state == "lift_old":
            set_battery_bay_guide_rest_offset(0.0)
        if self.state == "descend_recycle":
            self.recycle_hold_position = None
            self.recycle_hold_orientation = None
            self.recycle_descent_reference_position = None
            self.last_recycle_battery_position = None
            self.recycle_position_history = []
        if self.state == "force_insert_new":
            if (
                ARGS.enable_visual_preentry_correction
                or ARGS.enable_wrist_empty_bay_visual_preentry_correction
                or ARGS.enable_step28_safe_bay_datum_arbitration
                or ARGS.enable_limited_learned_preentry_control
                or np.linalg.norm(
                    self.preentry_reference_bias_world_m[1:]
                )
                > 0.0
            ):
                print(
                    "  live visual/learned input disabled before contact; "
                    "force_insert_new keeps the frozen world-frame bay "
                    "reference; Step 24.3 retains the contact advance and "
                    "preserves the "
                    "Stage 6 force band and safety gates"
                )
            self.filtered_axial_force = 0.0
            self.lateral_contact_steps = 0
            self.horizontal_insert_clearance_guard_active = False
            self.horizontal_insert_local_dls_steps = 0
            self.last_horizontal_insert_battery_x = None
            self.current_horizontal_insert_battery_vx = 0.0
            self.horizontal_precontact_target_x = None
            self.horizontal_precontact_stable_steps = 0
            self.last_insert_battery_z = None
            self.current_insert_battery_vz = 0.0
            self.axial_precontact_target_z = None
            self.axial_precontact_stable_steps = 0
            self.axial_first_contact_seen = False
            self.axial_first_contact_steps = 0
            self.horizontal_insert_contact_free_steps = 0
            self.contact_qualified_seat_steps = 0
            self.insertion_completion_mode = "not_completed"
            self.axial_admittance_position = 0.0
            self.axial_admittance_velocity = 0.0
            self.ik_stability_last_flange_x = None
            self.ik_stability_last_battery_x = None
            self.ik_stability_last_step = None
        print(f"STATE -> {self.state}")

    def _fail(self, reason: str) -> None:
        self.failed = True
        self.failure_reason = reason
        carb.log_error(reason)

    def _battery_tool_offset(self, battery: DynamicCuboid) -> np.ndarray:
        battery_position, _ = battery.get_world_pose()
        left_position, left_orientation = self.gripper.left_finger.get_world_pose()
        right_position, _ = self.gripper.right_finger.get_world_pose()
        pad_center = 0.5 * (left_position + right_position)
        pad_rotation = quats_to_rot_matrices(left_orientation)
        # Slip is relative motion inside the physical contact pair.  Refer it
        # to the measured pad midpoint/frame, not the ideal flange TCP: the
        # prismatic proxy can deflect or lag as a whole without the battery
        # moving relative to either pad.
        return pad_rotation.T @ (battery_position - pad_center)

    def _reset_grasp_slip_reference(self, battery: DynamicCuboid) -> None:
        self.grasp_slip_reference = self._battery_tool_offset(battery)

    def _engage_old_transport_lock(self) -> None:
        """Rigidly close the verified old-pack grasp after guide extraction.

        The physical pads and their friction contacts remain authoritative for
        approach, closing and the complete guide-supported extraction.  Once
        the pack is fully clear, a real closed gripper is effectively a rigid
        transport fixture at this task scale.  Welding the already measured
        relative pose prevents the simplified prismatic-pad solver from
        oscillating the two pads and pack together relative to the flange.
        """
        if self.old_transport_lock_engaged:
            return
        if not self.gripper.is_grasping_battery(self.old_battery):
            self._fail(
                "Old-battery transport lock was requested without a verified "
                "physical friction grasp"
            )
            return
        stage = get_current_stage()
        flange_position, flange_orientation = get_world_pose(
            END_EFFECTOR_PRIM_PATH
        )
        battery_position, battery_orientation = (
            self.old_battery.get_world_pose()
        )
        flange_rotation = quats_to_rot_matrices(flange_orientation)
        local_position = flange_rotation.T @ (
            battery_position - flange_position
        )
        local_orientation = quaternion_multiply(
            quaternion_conjugate(flange_orientation),
            battery_orientation,
        )
        local_orientation /= np.linalg.norm(local_orientation)
        joint = UsdPhysics.FixedJoint.Define(
            stage, OLD_BATTERY_TRANSPORT_JOINT_PATH
        )
        joint.GetBody0Rel().SetTargets([Sdf.Path(END_EFFECTOR_PRIM_PATH)])
        joint.GetBody1Rel().SetTargets([Sdf.Path("/World/OldBattery")])
        joint.GetLocalPos0Attr().Set(
            Gf.Vec3f(*[float(value) for value in local_position])
        )
        joint.GetLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.GetLocalRot0Attr().Set(
            Gf.Quatf(
                float(local_orientation[0]),
                Gf.Vec3f(
                    float(local_orientation[1]),
                    float(local_orientation[2]),
                    float(local_orientation[3]),
                ),
            )
        )
        joint.GetLocalRot1Attr().Set(Gf.Quatf(1.0))
        joint.GetExcludeFromArticulationAttr().Set(True)
        joint.GetPrim().SetCustomDataByKey(
            "role",
            "post-extraction verified closed-grasp free-space transport lock",
        )
        self.old_transport_lock_engaged = True
        self.old_transport_lock_engage_position = battery_position.copy()
        print(
            "  verified closed-grasp transport lock engaged after guide "
            "clearance; measured flange-to-pack translation="
            f"{np.round(local_position * 1000.0, 3)} mm"
        )

    def _release_old_transport_lock(self) -> None:
        """Release the old-pack transport weld only after tray support."""
        if not self.old_transport_lock_engaged:
            return
        stage = get_current_stage()
        if stage.GetPrimAtPath(OLD_BATTERY_TRANSPORT_JOINT_PATH).IsValid():
            stage.RemovePrim(OLD_BATTERY_TRANSPORT_JOINT_PATH)
        self.old_transport_lock_engaged = False
        self.old_battery.set_linear_velocity(np.zeros(3))
        self.old_battery.set_angular_velocity(np.zeros(3))
        print(
            "  closed-grasp transport lock released on recycle support; "
            "physical finger opening resumes"
        )

    def _print_friction_contact(self, battery: DynamicCuboid) -> None:
        """Report the two real pad reactions at grasp closure."""
        view = self.old_bay_contact_view if battery is self.old_battery else self.bay_contact_view
        forces = np.asarray(
            view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        left_position, _ = self.gripper.left_finger.get_world_pose()
        right_position, _ = self.gripper.right_finger.get_world_pose()
        pad_axis = right_position - left_position
        pad_axis /= max(float(np.linalg.norm(pad_axis)), 1e-9)
        left_normal = abs(float(np.dot(forces[1], pad_axis)))
        right_normal = abs(float(np.dot(forces[2], pad_axis)))
        compression = max(
            0.0,
            float(ANAFI_BATTERY_VISUAL_SIZE[1] - self.gripper.measured_aperture),
        )
        print(
            "  real friction contact: "
            f"normal_left/right={left_normal:.2f}/{right_normal:.2f} N, "
            f"measured_inner_width={self.gripper.measured_aperture * 1000.0:.2f} mm, "
            f"total_pad_compression={compression * 1000.0:.2f} mm"
        )

    def _update_grasp_slip(self, battery: DynamicCuboid) -> None:
        if self.grasp_slip_reference is None:
            return
        slip_delta = self._battery_tool_offset(battery) - self.grasp_slip_reference
        battery_position, _ = battery.get_world_pose()
        battery_bottom = float(battery_position[2] - BATTERY_CENTER_Z)
        supported_recycle_unload = bool(
            battery is self.old_battery
            and self.state == "descend_recycle"
            and battery_bottom
            <= RECYCLE_TRAY_TOP_Z + RECYCLE_RELEASE_CLEARANCE + 0.0005
        )
        safety_slip_delta = slip_delta.copy()
        if supported_recycle_unload:
            # Once the old pack reaches the recycle support, relative Z motion
            # is the intended transfer of vertical load from the fingertips to
            # the tray.  Continue enforcing the original 6 mm limit in XY, and
            # record the supported axial unloading separately instead of
            # classifying it as an airborne grasp loss.
            safety_slip_delta[2] = 0.0
            self.max_supported_recycle_axial_unload = max(
                self.max_supported_recycle_axial_unload, abs(float(slip_delta[2]))
            )
            if not self.recycle_support_unload_seen:
                print(
                    "  recycle support engaged; axial pad-relative motion is now "
                    "reported as supported unloading while XY slip remains protected"
                )
                self.recycle_support_unload_seen = True
        slip = float(np.linalg.norm(safety_slip_delta))
        self.max_grasp_slip = max(self.max_grasp_slip, slip)
        if battery is self.old_battery:
            self.max_old_grasp_slip = max(self.max_old_grasp_slip, slip)
        if battery is self.new_battery:
            self.max_new_grasp_slip = max(self.max_new_grasp_slip, slip)
        if slip > GRASP_SLIP_MAX_SAFE:
            left_position, _ = self.gripper.left_finger.get_world_pose()
            right_position, _ = self.gripper.right_finger.get_world_pose()
            self._fail(
                f"Battery slipped in gripper by {slip * 1000.0:.2f} mm; "
                f"safety delta={np.round(safety_slip_delta * 1000.0, 2)} mm; "
                f"raw pad-frame delta={np.round(slip_delta * 1000.0, 2)} mm; "
                f"battery_bottom={battery_bottom * 1000.0:.2f} mm; "
                f"pad_center_z={0.5 * (left_position[2] + right_position[2]) * 1000.0:.2f} mm"
            )

    @staticmethod
    def battery_seating_status(position: np.ndarray, orientation: np.ndarray) -> dict[str, float | bool]:
        # The compliant stop is 2 mm beyond the nominal visual centre and the
        # released horizontal pack rests on the lower guide by the same 2 mm.
        # Evaluate the physically supported seated pose, not the free-space
        # centreline used to define the carrier transform.
        supported_seat_position = ACTUAL_BATTERY_BAY_POSITION.copy()
        supported_seat_position[0] += BATTERY_BAY_CLEARANCE
        supported_seat_position[2] -= BATTERY_BAY_CLEARANCE
        axial_error = abs(float(np.dot(position - supported_seat_position, INSERTION_AXIS)))
        lateral_delta = position - supported_seat_position
        lateral_delta = lateral_delta - np.dot(lateral_delta, INSERTION_AXIS) * INSERTION_AXIS
        lateral_error = float(np.linalg.norm(lateral_delta))
        yaw_error = abs(float(quaternion_yaw(orientation)))
        bottom_height = float(position[2] - BATTERY_CENTER_Z)
        seated = (
            lateral_error <= BATTERY_SEATED_XY_TOLERANCE
            and axial_error <= BATTERY_SEATED_Z_TOLERANCE
            and yaw_error <= BATTERY_SEATED_YAW_TOLERANCE
        )
        return {
            "axial_error_m": axial_error,
            "lateral_error_m": lateral_error,
            "xy_error_m": lateral_error,
            "z_error_m": axial_error,
            "yaw_error_rad": yaw_error,
            "bottom_height_m": bottom_height,
            "seated": seated,
        }

    def write_axial_trace(self, path: Path) -> None:
        if not self.axial_trace_rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(self.axial_trace_rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.axial_trace_rows)

    def write_contact_breakdown_trace(self, path: Path) -> None:
        if not self.contact_breakdown_rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(self.contact_breakdown_rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.contact_breakdown_rows)

    def write_ik_stability_trace(self, path: Path) -> None:
        if not self.ik_stability_rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(self.ik_stability_rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.ik_stability_rows)

    def _end_effector_jacobian(self) -> np.ndarray:
        """Return the flange spatial Jacobian in articulation joint order."""

        view = self.robot._articulation_view
        body_names = list(view.body_names)
        if END_EFFECTOR_FRAME not in body_names:
            raise RuntimeError(
                f"End-effector body {END_EFFECTOR_FRAME!r} is absent from {body_names}"
            )
        all_jacobians = np.asarray(view.get_jacobians(), dtype=float)
        if all_jacobians.ndim != 4 or all_jacobians.shape[0] != 1:
            raise RuntimeError(
                f"Unexpected articulation Jacobian shape {all_jacobians.shape}"
            )
        body_index = body_names.index(END_EFFECTOR_FRAME)
        if all_jacobians.shape[1] == len(body_names) - 1:
            jacobian_index = body_index - 1
        elif all_jacobians.shape[1] == len(body_names):
            jacobian_index = body_index
        else:
            raise RuntimeError(
                "Jacobian/body metadata mismatch: "
                f"rows={all_jacobians.shape[1]}, bodies={len(body_names)}"
            )
        if jacobian_index < 0:
            raise RuntimeError(
                "End effector unexpectedly resolves to the fixed base"
            )
        return all_jacobians[
            0, jacobian_index, :, : self.robot.num_dof
        ].copy()

    def _horizontal_precontact_dls_target(
        self,
        *,
        current_joints: np.ndarray,
        flange_position: np.ndarray,
        target_position: np.ndarray,
        upright_delta: np.ndarray,
    ) -> np.ndarray:
        """Resolve one continuous free-space insertion step with damped IK."""

        jacobian = self._end_effector_jacobian()
        delta_quaternion = np.asarray(upright_delta, dtype=float)
        delta_quaternion /= np.linalg.norm(delta_quaternion)
        if delta_quaternion[0] < 0.0:
            delta_quaternion = -delta_quaternion
        vector_norm = float(np.linalg.norm(delta_quaternion[1:]))
        if vector_norm < 1e-12:
            rotation_vector = np.zeros(3)
        else:
            rotation_angle = 2.0 * float(
                np.arctan2(vector_norm, delta_quaternion[0])
            )
            rotation_vector = (
                delta_quaternion[1:] / vector_norm * rotation_angle
            )
        spatial_error = np.concatenate(
            (target_position - flange_position, rotation_vector)
        )
        regularized = (
            jacobian @ jacobian.T
            + HORIZONTAL_INSERT_DLS_DAMPING**2 * np.eye(6)
        )
        joint_delta = jacobian.T @ np.linalg.solve(
            regularized, spatial_error
        )
        if not np.all(np.isfinite(joint_delta)):
            raise RuntimeError(
                "Non-finite damped-IK command during precontact insertion"
            )
        maximum = float(np.max(np.abs(joint_delta)))
        if maximum > HORIZONTAL_INSERT_DLS_MAX_JOINT_STEP:
            joint_delta *= HORIZONTAL_INSERT_DLS_MAX_JOINT_STEP / maximum
        return current_joints + joint_delta

    def _end_effector_jacobian_metrics(self) -> dict[str, float | str]:
        """Return read-only physics Jacobian and joint-limit diagnostics."""

        view = self.robot._articulation_view
        body_names = list(view.body_names)
        if END_EFFECTOR_FRAME not in body_names:
            raise RuntimeError(
                f"End-effector body {END_EFFECTOR_FRAME!r} is absent from {body_names}"
            )
        all_jacobians = np.asarray(view.get_jacobians(), dtype=float)
        if all_jacobians.ndim != 4 or all_jacobians.shape[0] != 1:
            raise RuntimeError(
                f"Unexpected articulation Jacobian shape {all_jacobians.shape}"
            )
        body_index = body_names.index(END_EFFECTOR_FRAME)
        jacobian_body_count = all_jacobians.shape[1]
        if jacobian_body_count == len(body_names) - 1:
            jacobian_index = body_index - 1
        elif jacobian_body_count == len(body_names):
            jacobian_index = body_index
        else:
            raise RuntimeError(
                "Jacobian/body metadata mismatch: "
                f"rows={jacobian_body_count}, bodies={len(body_names)}"
            )
        if jacobian_index < 0:
            raise RuntimeError("End effector unexpectedly resolves to the fixed base")
        jacobian = all_jacobians[0, jacobian_index, :, : self.robot.num_dof]
        full_singular_values = np.linalg.svd(
            jacobian, compute_uv=False
        )
        translation_singular_values = np.linalg.svd(
            jacobian[:3], compute_uv=False
        )

        def condition_number(values: np.ndarray) -> float:
            smallest = float(values[-1])
            return (
                float(values[0] / smallest)
                if smallest > 1e-12
                else float("inf")
            )

        current_joints = np.asarray(
            self.robot.get_joint_positions(), dtype=float
        )
        limits = np.asarray(view.get_dof_limits(), dtype=float)[
            0, : self.robot.num_dof
        ]
        lower_margin = current_joints - limits[:, 0]
        upper_margin = limits[:, 1] - current_joints
        joint_margin = np.minimum(lower_margin, upper_margin)
        return {
            "jacobian_body": END_EFFECTOR_FRAME,
            "full_sigma_max": float(full_singular_values[0]),
            "full_sigma_min": float(full_singular_values[-1]),
            "full_condition": condition_number(full_singular_values),
            "full_manipulability": float(np.prod(full_singular_values)),
            "translation_sigma_max": float(translation_singular_values[0]),
            "translation_sigma_min": float(translation_singular_values[-1]),
            "translation_condition": condition_number(
                translation_singular_values
            ),
            "translation_manipulability": float(
                np.prod(translation_singular_values)
            ),
            "insertion_axis_jacobian_norm": float(
                np.linalg.norm(jacobian[0])
            ),
            "minimum_joint_limit_margin_rad": float(
                np.min(joint_margin)
            ),
        }

    def _append_horizontal_ik_stability_trace(
        self,
        *,
        battery_position: np.ndarray,
        flange_position: np.ndarray,
        target_position: np.ndarray,
        axial_error: float,
        lateral_position_error: float,
        clearance: float,
        raw_axial_force: float,
        ik_success: bool,
        current_joints: np.ndarray,
        solver_joint_positions: np.ndarray | None,
    ) -> None:
        """Record Step 24.4 diagnostics without changing controller output."""

        if ARGS.trace_ik_stability is None:
            return
        if (
            self.steps_in_state != 1
            and self.steps_in_state % ARGS.ik_stability_trace_stride != 0
            and ik_success
        ):
            return
        trace_step_delta = (
            0
            if self.ik_stability_last_step is None
            else self.steps_in_state - self.ik_stability_last_step
        )
        flange_x_delta = (
            0.0
            if self.ik_stability_last_flange_x is None
            else float(flange_position[0] - self.ik_stability_last_flange_x)
        )
        battery_x_delta = (
            0.0
            if self.ik_stability_last_battery_x is None
            else float(battery_position[0] - self.ik_stability_last_battery_x)
        )
        solver_delta = (
            np.asarray(solver_joint_positions, dtype=float) - current_joints
            if solver_joint_positions is not None
            else np.full_like(current_joints, np.nan)
        )
        clipped_delta = np.clip(solver_delta, -0.0020, 0.0020)
        solver_delta_norm = (
            float(np.linalg.norm(solver_delta))
            if solver_joint_positions is not None
            else float("nan")
        )
        solver_delta_max = (
            float(np.max(np.abs(solver_delta)))
            if solver_joint_positions is not None
            else float("nan")
        )
        clipped_delta_norm = (
            float(np.linalg.norm(clipped_delta))
            if solver_joint_positions is not None
            else float("nan")
        )
        clipped_delta_max = (
            float(np.max(np.abs(clipped_delta)))
            if solver_joint_positions is not None
            else float("nan")
        )
        row: dict[str, float | int | bool | str] = {
            "force_insert_step": self.steps_in_state,
            "trace_step_delta": trace_step_delta,
            "precontact": bool(
                raw_axial_force < 0.5
                and not self.axial_first_contact_seen
            ),
            "ik_success": bool(ik_success),
            "flange_x_m": float(flange_position[0]),
            "target_flange_x_m": float(target_position[0]),
            "battery_x_m": float(battery_position[0]),
            "flange_x_delta_since_trace_mm": flange_x_delta * 1000.0,
            "battery_x_delta_since_trace_mm": battery_x_delta * 1000.0,
            "axial_error_mm": axial_error * 1000.0,
            "lateral_position_error_mm": lateral_position_error * 1000.0,
            "clearance_mm": clearance * 1000.0,
            "raw_axial_force_n": raw_axial_force,
            "solver_joint_delta_norm_rad": solver_delta_norm,
            "solver_joint_delta_max_rad": solver_delta_max,
            "clipped_joint_delta_norm_rad": clipped_delta_norm,
            "clipped_joint_delta_max_rad": clipped_delta_max,
        }
        for index, value in enumerate(current_joints):
            row[f"current_q{index}_rad"] = float(value)
        for index in range(len(current_joints)):
            row[f"solver_q{index}_rad"] = (
                float(solver_joint_positions[index])
                if solver_joint_positions is not None
                else float("nan")
            )
        try:
            row.update(self._end_effector_jacobian_metrics())
        except Exception as exc:
            row.update(
                {
                    "jacobian_body": f"ERROR:{type(exc).__name__}:{exc}",
                    "full_sigma_max": float("nan"),
                    "full_sigma_min": float("nan"),
                    "full_condition": float("nan"),
                    "full_manipulability": float("nan"),
                    "translation_sigma_max": float("nan"),
                    "translation_sigma_min": float("nan"),
                    "translation_condition": float("nan"),
                    "translation_manipulability": float("nan"),
                    "insertion_axis_jacobian_norm": float("nan"),
                    "minimum_joint_limit_margin_rad": float("nan"),
                }
            )
        self.ik_stability_rows.append(row)
        self.ik_stability_last_flange_x = float(flange_position[0])
        self.ik_stability_last_battery_x = float(battery_position[0])
        self.ik_stability_last_step = self.steps_in_state

    def _contact_breakdown(
        self,
        force_matrix: np.ndarray,
        battery_position: np.ndarray,
        battery_orientation: np.ndarray,
    ) -> dict[str, float]:
        """Update and return component force/wrench diagnostics for the new battery."""
        rotation = quats_to_rot_matrices(battery_orientation)
        component_forces: dict[str, np.ndarray] = {}
        for index, label in enumerate(CONTACT_COMPONENT_LABELS):
            component_forces[label] = np.asarray(force_matrix[index], dtype=float)

        for label, force in component_forces.items():
            lateral_force = force - np.dot(force, INSERTION_AXIS) * INSERTION_AXIS
            self.max_component_force_norm[label] = max(
                self.max_component_force_norm[label], float(np.linalg.norm(force))
            )
            self.max_component_lateral_force[label] = max(
                self.max_component_lateral_force[label], float(np.linalg.norm(lateral_force))
            )

        environment_labels = ["base", *BAY_CONTACT_LABELS]
        finger_labels = ["left_finger", "right_finger"]
        environment_force = np.zeros(3)
        environment_torque = np.zeros(3)
        finger_force_on_battery = np.zeros(3)
        finger_torque_on_battery = np.zeros(3)
        for label in environment_labels:
            force = component_forces[label]
            arm = rotation @ nominal_contact_arm(label)
            environment_force += force
            environment_torque += np.cross(arm, force)
        for label in finger_labels:
            force = component_forces[label]
            arm = rotation @ nominal_contact_arm(label)
            finger_force_on_battery += force
            finger_torque_on_battery += np.cross(arm, force)

        # Reaction estimate applied to the gripper pads.  It is useful for
        # controller design but remains an approximation because the current
        # model uses proxy pads rather than the full Robotiq closed-chain drive.
        estimated_tool_force = -finger_force_on_battery
        estimated_tool_torque = -finger_torque_on_battery
        environment_force_norm = float(np.linalg.norm(environment_force))
        environment_torque_norm = float(np.linalg.norm(environment_torque))
        tool_force_norm = float(np.linalg.norm(estimated_tool_force))
        tool_torque_norm = float(np.linalg.norm(estimated_tool_torque))
        self.max_equivalent_environment_force = max(
            self.max_equivalent_environment_force, environment_force_norm
        )
        self.max_equivalent_environment_torque = max(
            self.max_equivalent_environment_torque, environment_torque_norm
        )
        self.max_estimated_tool_pad_force = max(self.max_estimated_tool_pad_force, tool_force_norm)
        self.max_estimated_tool_pad_torque = max(
            self.max_estimated_tool_pad_torque, tool_torque_norm
        )

        result: dict[str, float] = {
            "environment_force_x_n": float(environment_force[0]),
            "environment_force_y_n": float(environment_force[1]),
            "environment_force_z_n": float(environment_force[2]),
            "environment_force_norm_n": environment_force_norm,
            "environment_torque_x_nm": float(environment_torque[0]),
            "environment_torque_y_nm": float(environment_torque[1]),
            "environment_torque_z_nm": float(environment_torque[2]),
            "environment_torque_norm_nm": environment_torque_norm,
            "estimated_tool_pad_force_x_n": float(estimated_tool_force[0]),
            "estimated_tool_pad_force_y_n": float(estimated_tool_force[1]),
            "estimated_tool_pad_force_z_n": float(estimated_tool_force[2]),
            "estimated_tool_pad_force_norm_n": tool_force_norm,
            "estimated_tool_pad_torque_x_nm": float(estimated_tool_torque[0]),
            "estimated_tool_pad_torque_y_nm": float(estimated_tool_torque[1]),
            "estimated_tool_pad_torque_z_nm": float(estimated_tool_torque[2]),
            "estimated_tool_pad_torque_norm_nm": tool_torque_norm,
        }
        for label, force in component_forces.items():
            lateral_force = force - np.dot(force, INSERTION_AXIS) * INSERTION_AXIS
            result[f"{label}_force_x_n"] = float(force[0])
            result[f"{label}_force_y_n"] = float(force[1])
            result[f"{label}_force_z_n"] = float(force[2])
            result[f"{label}_force_norm_n"] = float(np.linalg.norm(force))
            result[f"{label}_lateral_force_n"] = float(np.linalg.norm(lateral_force))
        return result

    def _append_horizontal_insertion_traces(
        self,
        *,
        contact_breakdown: dict[str, float],
        battery_position: np.ndarray,
        axial_error: float,
        lateral_error_vector: np.ndarray,
        angle_error: float,
        clearance: float,
        clearance_y: float,
        clearance_z: float,
        raw_axial_force: float,
        lateral_force: float,
        in_force_band: bool,
        in_contact_qualified_geometry_band: bool,
    ) -> None:
        """Record +X insertion diagnostics using axis/lateral semantics."""
        common: dict[str, float | int | bool] = {
            "force_insert_step": self.steps_in_state,
            "battery_x_m": float(battery_position[0]),
            "battery_y_m": float(battery_position[1]),
            "battery_z_m": float(battery_position[2]),
            "axial_error_mm": float(axial_error * 1000.0),
            "lateral_y_error_mm": float(lateral_error_vector[0] * 1000.0),
            "lateral_z_error_mm": float(lateral_error_vector[1] * 1000.0),
            "raw_axial_force_n": float(raw_axial_force),
            "filtered_axial_force_n": float(self.filtered_axial_force),
            "lateral_force_n": float(lateral_force),
            "clearance_mm": float(clearance * 1000.0),
            "clearance_y_mm": float(clearance_y * 1000.0),
            "clearance_z_mm": float(clearance_z * 1000.0),
            "angle_error_deg": float(np.rad2deg(angle_error)),
            "in_force_band": in_force_band,
            "stable_steps": self.stable_steps,
            "in_contact_qualified_geometry_band": (
                in_contact_qualified_geometry_band
            ),
            "contact_qualified_seat_steps": (
                self.contact_qualified_seat_steps
            ),
        }
        if ARGS.trace_axial_force is not None:
            self.axial_trace_rows.append(dict(common))
        if ARGS.trace_contact_breakdown is not None:
            contact_row = dict(common)
            contact_row.update(contact_breakdown)
            self.contact_breakdown_rows.append(contact_row)

    def _append_contact_breakdown_trace(
        self,
        *,
        contact_breakdown: dict[str, float],
        battery_position: np.ndarray,
        battery_orientation: np.ndarray,
        battery_bottom: float,
        clearance: float,
        clearance_x: float,
        clearance_y: float,
        raw_axial_force: float,
        lateral_force: float,
    ) -> None:
        if ARGS.trace_contact_breakdown is None:
            return
        row: dict[str, float | int | bool] = {
            "force_insert_step": self.steps_in_state,
            "battery_x_m": float(battery_position[0]),
            "battery_y_m": float(battery_position[1]),
            "battery_z_m": float(battery_position[2]),
            "battery_bottom_m": float(battery_bottom),
            "bottom_clearance_to_guide_mm": float((battery_bottom - BAY_GUIDE_TOP_Z) * 1000.0),
            "raw_axial_force_n": float(raw_axial_force),
            "filtered_axial_force_n": float(self.filtered_axial_force),
            "lateral_force_n": float(lateral_force),
            "clearance_mm": float(clearance * 1000.0),
            "clearance_x_mm": float(clearance_x * 1000.0),
            "clearance_y_mm": float(clearance_y * 1000.0),
            "yaw_deg": float(np.rad2deg(quaternion_yaw(battery_orientation))),
            "first_contact_seen": self.axial_first_contact_seen,
            "first_contact_transition_step": self.axial_first_contact_steps,
        }
        row.update(contact_breakdown)
        self.contact_breakdown_rows.append(row)

    def _append_axial_trace(
        self,
        *,
        raw_axial_force: float,
        lateral_force: float,
        battery_position: np.ndarray,
        battery_orientation: np.ndarray,
        battery_bottom: float,
        clearance: float,
        clearance_x: float,
        clearance_y: float,
        target_flange_z: float,
        force_error: float,
        contact_phase: bool,
        in_force_band: bool,
        stable_steps_before_update: int,
    ) -> None:
        if ARGS.trace_axial_force is None:
            return
        xy_error = float(
            np.linalg.norm(
                ACTUAL_BATTERY_BAY_POSITION[:2] - battery_position[:2]
            )
        )
        _, angle_error = limited_upright_correction(battery_orientation, 0.0)
        self.axial_trace_rows.append(
            {
                "force_insert_step": self.steps_in_state,
                "battery_z_m": float(battery_position[2]),
                "battery_bottom_m": float(battery_bottom),
                "bottom_clearance_to_guide_mm": float((battery_bottom - BAY_GUIDE_TOP_Z) * 1000.0),
                "target_flange_z_m": float(target_flange_z),
                "battery_z_velocity_m_s": float(self.current_insert_battery_vz),
                "raw_axial_force_n": float(raw_axial_force),
                "filtered_axial_force_n": float(self.filtered_axial_force),
                "force_error_n": float(force_error),
                "lateral_force_n": float(lateral_force),
                "xy_error_mm": xy_error * 1000.0,
                "angle_error_deg": float(np.rad2deg(angle_error)),
                "yaw_deg": float(np.rad2deg(quaternion_yaw(battery_orientation))),
                "clearance_mm": float(clearance * 1000.0),
                "clearance_x_mm": float(clearance_x * 1000.0),
                "clearance_y_mm": float(clearance_y * 1000.0),
                "contact_phase": contact_phase,
                "first_contact_seen": self.axial_first_contact_seen,
                "first_contact_transition_step": self.axial_first_contact_steps,
                "in_force_band": in_force_band,
                "stable_steps_before_update": stable_steps_before_update,
                "max_axial_force_so_far_n": float(self.max_axial_bay_force),
                "admittance_position_m": float(self.axial_admittance_position),
                "admittance_velocity_m_s": float(self.axial_admittance_velocity),
                "admittance_energy_j": float(self.axial_admittance_energy),
            }
        )

    def _axial_admittance_step(self, force_error: float, contact_phase: bool) -> float:
        """Return a signed Z increment from a discrete mass-damper admittance model.

        Positive step means unloading upward; negative step means inserting
        downward.  The input force_error follows the existing convention:
        target_force - measured_force.  Therefore positive error commands
        continued downward insertion, and negative error commands upward
        unloading.
        """
        effective_error = 0.0 if abs(force_error) <= AXIAL_ADMITTANCE_FORCE_DEADBAND else force_error
        desired_direction_force = -effective_error
        restoring_force = -AXIAL_ADMITTANCE_STIFFNESS * self.axial_admittance_position
        damping_force = -AXIAL_ADMITTANCE_DAMPING * self.axial_admittance_velocity
        acceleration = (desired_direction_force + damping_force + restoring_force) / AXIAL_ADMITTANCE_MASS
        self.axial_admittance_velocity += acceleration * AXIAL_ADMITTANCE_DT
        self.axial_admittance_velocity = float(
            np.clip(
                self.axial_admittance_velocity,
                -AXIAL_ADMITTANCE_MAX_VELOCITY,
                AXIAL_ADMITTANCE_MAX_VELOCITY,
            )
        )
        raw_step = self.axial_admittance_velocity * AXIAL_ADMITTANCE_DT
        max_step = AXIAL_ADMITTANCE_MAX_STEP
        if contact_phase:
            max_step = min(max_step, AXIAL_ADMITTANCE_MAX_UP_STEP)
        step = float(np.clip(raw_step, -max_step, max_step))
        if contact_phase and step < 0.0:
            step = max(step, -AXIAL_CONTACT_MAX_DOWN_STEP)
        if not contact_phase and step < 0.0:
            step = max(step, -AXIAL_FREE_SPACE_MAX_DOWN_STEP)
        self.axial_admittance_position += step
        self.max_axial_admittance_velocity = max(
            self.max_axial_admittance_velocity, abs(self.axial_admittance_velocity)
        )
        self.max_axial_admittance_step = max(self.max_axial_admittance_step, abs(step))
        self.max_axial_force_error = max(self.max_axial_force_error, abs(force_error))
        self.axial_admittance_energy += abs(float(effective_error * step))
        return step

    def _check_gripper_bay_contact(self) -> None:
        """Audit forbidden gripper contact with the bay on every task frame."""
        force_matrix = np.asarray(
            self.gripper_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        contact_force = float(np.linalg.norm(force_matrix, axis=1).sum())
        self.max_gripper_bay_force = max(self.max_gripper_bay_force, contact_force)
        self.gripper_bay_contact_steps = (
            self.gripper_bay_contact_steps + 1
            if contact_force > GRIPPER_BAY_CONTACT_MAX_SAFE
            else 0
        )
        if self.gripper_bay_contact_steps >= 3:
            self._fail(f"Unsafe gripper-bay contact: {contact_force:.2f} N")

    def _check_carrier_contacts(self) -> None:
        """Fail sustained contact with any non-interface part of the carrier."""
        channels = (
            (
                "battery",
                self.battery_carrier_contact_view,
                "max_battery_carrier_force",
            ),
            (
                "gripper",
                self.gripper_carrier_contact_view,
                "max_gripper_carrier_force",
            ),
            (
                "robot",
                self.robot_carrier_contact_view,
                "max_robot_carrier_force",
            ),
        )
        for label, view, maximum_attribute in channels:
            force_matrix = np.asarray(
                view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            contact_force = float(np.linalg.norm(force_matrix, axis=1).sum())
            setattr(
                self,
                maximum_attribute,
                max(float(getattr(self, maximum_attribute)), contact_force),
            )
            self.carrier_contact_steps[label] = (
                self.carrier_contact_steps[label] + 1
                if contact_force > ANAFI_CARRIER_CONTACT_MAX_SAFE
                else 0
            )
            if self.carrier_contact_steps[label] >= 3:
                self._fail(
                    f"Unsafe {label}-ANAFI carrier contact: {contact_force:.2f} N"
                )
                return

    def _check_workcell_contacts(self) -> None:
        """Fail any sustained robot/gripper contact with a workcell platform."""
        channels = (
            (
                "gripper",
                self.gripper_workcell_contact_view,
                "max_gripper_workcell_force",
            ),
            (
                "robot",
                self.robot_workcell_contact_view,
                "max_robot_workcell_force",
            ),
        )
        for label, view, maximum_attribute in channels:
            force_matrix = np.asarray(
                view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            contact_force = float(np.linalg.norm(force_matrix, axis=1).sum())
            setattr(
                self,
                maximum_attribute,
                max(float(getattr(self, maximum_attribute)), contact_force),
            )
            self.workcell_contact_steps[label] = (
                self.workcell_contact_steps[label] + 1
                if contact_force > ANAFI_CARRIER_CONTACT_MAX_SAFE
                else 0
            )
            if self.workcell_contact_steps[label] >= 3:
                self._fail(
                    f"Unsafe {label}-workcell platform contact: "
                    f"{contact_force:.2f} N"
                )
                return

    def _command_old_guided_centering(
        self,
        *,
        target_yz: np.ndarray,
        correct_z: bool,
        additional_up_step: float = 0.0,
    ) -> tuple[float, float, float, float, float]:
        """Center and level the grasped old pack without adding a waypoint.

        The command is used while the existing close/release states are
        already active.  Its reference is the accepted wrist-vision datum,
        never the simulated true bay pose.
        """

        battery_position, battery_orientation = self.old_battery.get_world_pose()
        target = np.asarray(target_yz, dtype=float)
        if target.shape != (2,) or not np.all(np.isfinite(target)):
            raise ValueError("Malformed old-battery guided-centering target")
        correction_yz = target - battery_position[1:3]
        if not correct_z:
            correction_yz[1] = 0.0
        correction_yz[1] += max(0.0, float(additional_up_step))
        correction_norm = float(np.linalg.norm(correction_yz))
        if correction_norm > OLD_EXTRACTION_CENTERING_MAX_STEP:
            correction_yz *= OLD_EXTRACTION_CENTERING_MAX_STEP / correction_norm
        upright_delta, angle_error = limited_upright_correction(
            battery_orientation,
            OLD_EXTRACTION_UPRIGHT_MAX_STEP,
        )
        clearance, clearance_y, clearance_z = battery_bay_clearance_yz(
            battery_position,
            battery_orientation,
        )
        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        flange_target = flange_position.copy()
        flange_target[1:3] += correction_yz
        current = np.asarray(self.robot.get_joint_positions(), dtype=float)
        try:
            joint_target = self._horizontal_precontact_dls_target(
                current_joints=current,
                flange_position=flange_position,
                target_position=flange_target,
                upright_delta=upright_delta,
            )
        except Exception as exc:
            self._fail(
                "Continuous damped IK failed during zero-penetration "
                f"old-pack centering: {type(exc).__name__}: {exc}"
            )
            return correction_norm, angle_error, clearance, clearance_y, clearance_z
        self.controller.apply_action(
            ArticulationAction(joint_positions=joint_target)
        )
        return correction_norm, angle_error, clearance, clearance_y, clearance_z

    def _step_horizontal_pre_entry(self) -> None:
        """Align the carried pack outside the rear mouth before +X insertion."""
        battery_position, battery_orientation = self.new_battery.get_world_pose()
        target_battery_position = (
            PRE_ENTRY_BATTERY_POSITION
            + self.preentry_reference_bias_world_m
            + self.visual_preentry_correction_world_m
        )
        battery_error = target_battery_position - battery_position
        position_error = float(np.linalg.norm(battery_error))
        upright_delta, angle_error = limited_upright_correction(
            battery_orientation, BATTERY_YAW_MAX_STEP
        )
        if (
            self.steps_in_state == 1
            and angle_error
            > NEW_BATTERY_PREENTRY_INITIAL_MAX_ANGLE_RAD
        ):
            self._fail(
                "New battery entered pre-entry with a non-upright transit "
                f"attitude: {np.rad2deg(angle_error):.2f} deg"
            )
            return
        battery_front_x = battery_position[0] + BATTERY_SIZE[0] / 2.0
        mouth_gap = BATTERY_BAY_GUIDE_ENTRY_X - battery_front_x
        force_matrix = np.asarray(
            self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        guide_force = force_matrix[3:, :].sum(axis=0)
        guide_force[0] = 0.0
        lateral_force = float(np.linalg.norm(guide_force))
        if lateral_force > 1.0 or mouth_gap <= 0.005:
            self._fail(
                "Pre-entry alignment violated the outside-mouth condition: "
                f"mouth_gap={mouth_gap * 1000.0:.2f} mm, lateral={lateral_force:.2f} N"
            )
            return
        self.stable_steps = (
            self.stable_steps + 1
            if position_error <= 0.0007 and angle_error <= BATTERY_YAW_TOLERANCE
            else 0
        )
        if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
            clearance, clearance_y, clearance_z = battery_bay_clearance_yz(
                battery_position, battery_orientation
            )
            print(
                "  ANAFI horizontal pre-entry: "
                f"position_error={position_error * 1000.0:.2f} mm, "
                f"mouth_gap={mouth_gap * 1000.0:.2f} mm, "
                f"YZ_clearance={clearance * 1000.0:.2f} mm "
                f"(y={clearance_y * 1000.0:.2f}, z={clearance_z * 1000.0:.2f}), "
                f"angle={np.rad2deg(angle_error):.2f} deg"
            )
        if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
            true_yz_error = (
                battery_position[1:3]
                - (
                    ACTUAL_BATTERY_BAY_POSITION
                    - INSERTION_AXIS * PRE_ENTRY_STANDOFF
                )[1:3]
            )
            self.visual_preentry_true_yz_error_m = float(
                np.linalg.norm(true_yz_error)
            )
            self.visual_preentry_target_error_m = float(
                np.linalg.norm(
                    battery_position[1:3]
                    - target_battery_position[1:3]
                )
            )
            self.visual_preentry_outside_mouth_gap_m = float(mouth_gap)
            self.visual_preentry_executed = True
            print(
                "  ANAFI pre-entry pose locked outside the official rear bay; "
                f"reference_bias_yz_mm="
                f"{np.round(self.preentry_reference_bias_world_m[1:] * 1000.0, 4)}, "
                f"visual_correction_yz_mm="
                f"{np.round(self.visual_preentry_correction_world_m[1:] * 1000.0, 4)}, "
                f"true_yz_error_mm="
                f"{self.visual_preentry_true_yz_error_m * 1000.0:.4f}"
            )
            self._advance()
            return
        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        correction = battery_error.copy()
        correction_norm = float(np.linalg.norm(correction))
        if correction_norm > 0.0010:
            correction *= 0.0010 / correction_norm
        target = flange_position + correction
        target_orientation = quaternion_multiply(upright_delta, flange_orientation)
        action, success = self.ik.compute_inverse_kinematics(
            target_position=target,
            target_orientation=target_orientation,
            position_tolerance=0.00005,
            orientation_tolerance=0.002,
        )
        if not success or action.joint_positions is None:
            self.ik_failures += 1
            if self.ik_failures > 120:
                self._fail("IK repeatedly failed during ANAFI pre-entry alignment")
            return
        self.ik_failures = 0
        current = self.robot.get_joint_positions()
        action.joint_positions = current + np.clip(
            action.joint_positions - current, -0.004, 0.004
        )
        self.controller.apply_action(action)

    def _step_horizontal_force_insert(self) -> None:
        """Insert along +X while controlling YZ pose and axial stop force."""
        force_matrix = np.asarray(
            self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        raw_axial_force = float(abs(np.dot(force_matrix[0], INSERTION_AXIS)))
        guide_force = force_matrix[3:, :].sum(axis=0)
        lateral_force_vector = guide_force - np.dot(guide_force, INSERTION_AXIS) * INSERTION_AXIS
        lateral_force = float(np.linalg.norm(lateral_force_vector))
        self.max_axial_bay_force = max(self.max_axial_bay_force, raw_axial_force)
        self.max_lateral_bay_force = max(self.max_lateral_bay_force, lateral_force)
        self.filtered_axial_force += AXIAL_FORCE_FILTER_ALPHA * (
            raw_axial_force - self.filtered_axial_force
        )
        self.lateral_contact_steps = self.lateral_contact_steps + 1 if lateral_force > 5.0 else 0
        if self.lateral_contact_steps >= 3:
            self._fail(
                f"Unsafe sustained YZ contact during horizontal insertion: {lateral_force:.2f} N"
            )
            return
        if raw_axial_force > AXIAL_FORCE_MAX_SAFE:
            self._fail(f"Unsafe +X insertion force: {raw_axial_force:.2f} N")
            return

        battery_position, battery_orientation = self.new_battery.get_world_pose()
        if self.last_horizontal_insert_battery_x is None:
            self.current_horizontal_insert_battery_vx = 0.0
        else:
            self.current_horizontal_insert_battery_vx = float(
                (
                    battery_position[0]
                    - self.last_horizontal_insert_battery_x
                )
                / AXIAL_ADMITTANCE_DT
            )
        self.last_horizontal_insert_battery_x = float(
            battery_position[0]
        )
        axial_error = float(
            self.new_bay_reference_position[0] - battery_position[0]
        )
        if (
            raw_axial_force > HORIZONTAL_INSERT_FIRST_CONTACT_THRESHOLD
            and not self.axial_first_contact_seen
        ):
            self.axial_first_contact_seen = True
            self.axial_first_contact_steps = 0
            self.horizontal_insert_contact_free_steps = 0
            self.horizontal_precontact_target_x = None
            self.horizontal_precontact_stable_steps = 0
        if self.axial_first_contact_seen:
            contact_has_released = bool(
                raw_axial_force
                <= HORIZONTAL_INSERT_FIRST_CONTACT_THRESHOLD
                and self.filtered_axial_force
                <= HORIZONTAL_INSERT_FIRST_CONTACT_THRESHOLD
            )
            self.horizontal_insert_contact_free_steps = (
                self.horizontal_insert_contact_free_steps + 1
                if contact_has_released
                else 0
            )
            if (
                self.horizontal_insert_contact_free_steps
                >= HORIZONTAL_INSERT_RECONTACT_FREE_STEPS
                and axial_error > HORIZONTAL_INSERT_FINAL_BRAKE_AXIAL_ERROR
            ):
                # A contact transition may unload completely and contact the
                # seat again later.  Require more than the observed seven-frame
                # supported-contact oscillation before declaring that release.
                # Once the pack is inside the known final-brake geometry, keep
                # the contact phase latched: resetting there repeatedly bounced
                # between pre-contact crawl and force control.  The same 0.5 N
                # qualification rejects solver noise before the physical seat.
                self.axial_first_contact_seen = False
                self.axial_first_contact_steps = 0
                self.horizontal_insert_contact_free_steps = 0
            else:
                self.axial_first_contact_steps += 1
        if raw_axial_force < 0.5 and axial_error < -0.005:
            self._fail(
                "ANAFI insertion stop was not detected within 5 mm beyond "
                "the nominal seated position"
            )
            return
        lateral_error_vector = (
            self.new_bay_reference_position[1:3]
            - battery_position[1:3]
        )
        lateral_position_error = float(np.linalg.norm(lateral_error_vector))
        upright_delta, angle_error = limited_upright_correction(
            battery_orientation, 0.35 * BATTERY_YAW_MAX_STEP
        )
        clearance, clearance_y, clearance_z = battery_bay_clearance_yz(
            battery_position, battery_orientation
        )
        battery_front_x = battery_position[0] + BATTERY_SIZE[0] / 2.0
        if battery_front_x >= BATTERY_BAY_GUIDE_ENTRY_X:
            self.min_new_insertion_clearance = min(self.min_new_insertion_clearance, clearance)
            if clearance < 0.0:
                self._fail(
                    "ANAFI pack geometrically crossed the lateral guide boundary: "
                    f"{clearance * 1000.0:.2f} mm, force={lateral_force:.2f} N"
                )
                return
            if clearance < HORIZONTAL_INSERT_CLEARANCE_GUARD:
                self.horizontal_insert_clearance_guard_active = True
            elif (
                self.horizontal_insert_clearance_guard_active
                and clearance >= HORIZONTAL_INSERT_CLEARANCE_RELEASE
                and lateral_position_error <= 0.0003
                and angle_error <= np.deg2rad(0.1)
            ):
                self.horizontal_insert_clearance_guard_active = False

        contact_breakdown = self._contact_breakdown(
            force_matrix, battery_position, battery_orientation
        )
        pad_pressure = self.gripper.estimate_pad_pressure(
            contact_breakdown["estimated_tool_pad_force_norm_n"]
        )
        self.max_estimated_pad_pressure = max(self.max_estimated_pad_pressure, pad_pressure)
        in_force_band = (
            abs(self.filtered_axial_force - AXIAL_FORCE_TARGET) <= AXIAL_FORCE_TOLERANCE
            and raw_axial_force > 0.5
            and abs(axial_error) <= 0.004
            and lateral_position_error <= 0.001
            and angle_error <= BATTERY_SEATED_YAW_TOLERANCE
            and lateral_force <= 1.0
        )
        self.stable_steps = self.stable_steps + 1 if in_force_band else 0
        # The compliant stop can alternate between low and high force while a
        # correctly centred pack is already at its physical +2 mm seat.  Keep
        # the 5 N force band as the preferred completion path, but also allow
        # a contact-qualified geometric closure: a real >=1 N stop event must
        # have occurred, the pack must remain within +/-1 mm of the known
        # physical seat for 30 consecutive frames, and every lateral/attitude
        # safety condition must remain satisfied.  This cannot turn a
        # contact-free approach into success.
        physical_seat_axial_error = abs(
            axial_error + BATTERY_BAY_CLEARANCE
        )
        in_contact_qualified_geometry_band = bool(
            self.axial_first_contact_seen
            and self.max_axial_bay_force
            >= HORIZONTAL_INSERT_CONTACT_QUALIFIED_PEAK_FORCE
            and physical_seat_axial_error
            <= HORIZONTAL_INSERT_CONTACT_QUALIFIED_AXIAL_TOLERANCE
            and lateral_position_error <= BATTERY_SEATED_XY_TOLERANCE
            and angle_error <= BATTERY_SEATED_YAW_TOLERANCE
            and lateral_force <= 1.0
            and clearance > 0.0
        )
        self.contact_qualified_seat_steps = (
            self.contact_qualified_seat_steps + 1
            if in_contact_qualified_geometry_band
            else 0
        )
        self._append_horizontal_insertion_traces(
            contact_breakdown=contact_breakdown,
            battery_position=battery_position,
            axial_error=axial_error,
            lateral_error_vector=lateral_error_vector,
            angle_error=angle_error,
            clearance=clearance,
            clearance_y=clearance_y,
            clearance_z=clearance_z,
            raw_axial_force=raw_axial_force,
            lateral_force=lateral_force,
            in_force_band=in_force_band,
            in_contact_qualified_geometry_band=(
                in_contact_qualified_geometry_band
            ),
        )
        if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
            print(
                "  ANAFI hybrid insertion: "
                f"Fx raw={raw_axial_force:.2f} N, filtered={self.filtered_axial_force:.2f} N, "
                f"YZ_force={lateral_force:.2f} N, x={battery_position[0]:.5f} m, "
                f"axial_error={axial_error * 1000.0:.2f} mm, "
                f"YZ_clearance={clearance * 1000.0:.2f} mm "
                f"(y={clearance_y * 1000.0:.2f}, z={clearance_z * 1000.0:.2f})"
            )
        if self.stable_steps >= AXIAL_FORCE_STABLE_STEPS:
            self.insertion_completion_mode = "force_band"
            print(
                f"  +X seating force stabilized at {self.filtered_axial_force:.2f} N "
                f"for {AXIAL_FORCE_STABLE_STEPS} steps"
            )
            self._advance()
            return
        if (
            self.contact_qualified_seat_steps
            >= HORIZONTAL_INSERT_CONTACT_QUALIFIED_STABLE_STEPS
        ):
            self.insertion_completion_mode = (
                "contact_qualified_geometry"
            )
            print(
                "  contact-qualified geometric seat stabilized: "
                f"peak_Fx={self.max_axial_bay_force:.2f} N, "
                f"seat_axial_error="
                f"{physical_seat_axial_error * 1000.0:.3f} mm, "
                f"YZ_error={lateral_position_error * 1000.0:.3f} mm, "
                f"clearance={clearance * 1000.0:.3f} mm for "
                f"{HORIZONTAL_INSERT_CONTACT_QUALIFIED_STABLE_STEPS} steps"
            )
            self._advance()
            return

        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        target = flange_position.copy()
        in_first_contact_transition = bool(
            self.axial_first_contact_seen
            and self.axial_first_contact_steps
            <= HORIZONTAL_INSERT_FIRST_CONTACT_TRANSITION_STEPS
        )
        onset_impact = bool(
            self.filtered_axial_force
            < AXIAL_CONTACT_ONSET_FILTER_RELEASE
            and raw_axial_force
            > HORIZONTAL_INSERT_CONTACT_ONSET_UNLOAD_THRESHOLD
        )
        axial_unload_required = bool(
            raw_axial_force
            > HORIZONTAL_INSERT_CONTACT_UNLOAD_THRESHOLD
            or onset_impact
        )
        if axial_unload_required:
            # Axial braking has priority over the clearance-hysteresis and
            # lateral-recentering branches.  A headless trace showed genuine
            # contact beginning at 0.75 N while the clearance guard was
            # active; the old branch order held X until the force rose from
            # 24 N to the 30 N hard stop.  Retreating only along the legal
            # removal axis cannot reduce Y/Z clearance and preserves every
            # geometric and force safety gate.
            target += REMOVAL_AXIS * HORIZONTAL_INSERT_CONTACT_UNLOAD_STEP
        elif self.horizontal_insert_clearance_guard_active:
            # Hold axial progress while smoothly re-centering in Y/Z.  A tiny
            # legal-axis retreat is used only at the inner guard threshold;
            # hysteresis prevents stop/start chatter from exciting the grasp.
            lateral_step = lateral_error_vector.copy()
            norm = float(np.linalg.norm(lateral_step))
            if norm > HORIZONTAL_INSERT_LATERAL_MAX_STEP:
                lateral_step *= HORIZONTAL_INSERT_LATERAL_MAX_STEP / norm
            target[1:3] += lateral_step
            if clearance < HORIZONTAL_INSERT_CLEARANCE_RETREAT_THRESHOLD:
                target += (
                    REMOVAL_AXIS
                    * HORIZONTAL_INSERT_CLEARANCE_RETREAT_STEP
                )
        elif lateral_force > 1.0:
            target += 0.00010 * lateral_force_vector / lateral_force
            target += REMOVAL_AXIS * 0.00005
        else:
            lateral_step = lateral_error_vector.copy()
            norm = float(np.linalg.norm(lateral_step))
            if norm > HORIZONTAL_INSERT_LATERAL_MAX_STEP:
                lateral_step *= HORIZONTAL_INSERT_LATERAL_MAX_STEP / norm
            target[1:3] += lateral_step
            if in_first_contact_transition:
                # Hold X until the measured pack motion has dissipated.  Y/Z
                # centering and upright control remain active during this
                # short contact transition.
                pass
            elif (
                raw_axial_force < 0.5
                and not self.axial_first_contact_seen
            ):
                if (
                    self.horizontal_precontact_target_x is not None
                    or axial_error
                    <= HORIZONTAL_INSERT_FINAL_BRAKE_AXIAL_ERROR
                ):
                    # Lock one absolute flange-X reference at the conservative
                    # nominal-seat margin.  Hold that reference for 12 frames
                    # to brake the preceding motion, then advance it by a
                    # deterministic 30 um per frame (1.8 mm/s).  This remains
                    # a low-speed contact crawl, but stays above the local
                    # Cartesian servo deadband so the compliant stop can build
                    # a measurable seating force.  A measured
                    # instantaneous-velocity gate is deliberately avoided:
                    # PhysX reports a harmless seven-frame supported-contact
                    # pose cycle even while the pack stays within about
                    # 0.15 mm.  The reference is therefore latched once this
                    # phase starts; otherwise a one-frame crossing back above
                    # the -1.5 mm threshold repeatedly discards all accumulated
                    # crawl progress.
                    if self.horizontal_precontact_target_x is None:
                        self.horizontal_precontact_target_x = float(
                            flange_position[0]
                        )
                        self.horizontal_precontact_stable_steps = 0
                    if (
                        self.horizontal_precontact_stable_steps
                        >= HORIZONTAL_INSERT_FINAL_CRAWL_SETTLE_STEPS
                    ):
                        self.horizontal_precontact_target_x += (
                            HORIZONTAL_INSERT_FINAL_CRAWL_STEP
                        )
                    else:
                        self.horizontal_precontact_stable_steps += 1
                    target[0] = self.horizontal_precontact_target_x
                else:
                    self.horizontal_precontact_target_x = None
                    self.horizontal_precontact_stable_steps = 0
                    advance_step = (
                        HORIZONTAL_INSERT_NEAR_SEAT_ADVANCE_STEP
                        if axial_error
                        <= HORIZONTAL_INSERT_NEAR_SEAT_DISTANCE
                        else HORIZONTAL_INSERT_FREE_ADVANCE_STEP
                    )
                    target += INSERTION_AXIS * advance_step
            elif self.filtered_axial_force < AXIAL_FORCE_TARGET - AXIAL_FORCE_TOLERANCE:
                target += (
                    INSERTION_AXIS
                    * HORIZONTAL_INSERT_CONTACT_ADVANCE_STEP
                )
            elif self.filtered_axial_force > AXIAL_FORCE_TARGET + AXIAL_FORCE_TOLERANCE:
                target += REMOVAL_AXIS * AXIAL_ADMITTANCE_MAX_UP_STEP
        target_orientation = quaternion_multiply(upright_delta, flange_orientation)
        action, success = self.ik.compute_inverse_kinematics(
            target_position=target,
            target_orientation=target_orientation,
            # Retain the accepted global-solver tolerance for its feasibility
            # check; the continuous local DLS command below resolves the small
            # contact step without switching redundant-arm branches.
            position_tolerance=0.00005,
            orientation_tolerance=0.002,
        )
        current = np.asarray(
            self.robot.get_joint_positions(), dtype=float
        )
        solver_joint_positions = (
            None
            if action.joint_positions is None
            else np.asarray(action.joint_positions, dtype=float)
        )
        self._append_horizontal_ik_stability_trace(
            battery_position=battery_position,
            flange_position=flange_position,
            target_position=target,
            axial_error=axial_error,
            lateral_position_error=lateral_position_error,
            clearance=clearance,
            raw_axial_force=raw_axial_force,
            ik_success=bool(success and solver_joint_positions is not None),
            current_joints=current,
            solver_joint_positions=solver_joint_positions,
        )
        if not success or action.joint_positions is None:
            self.ik_failures += 1
            if self.ik_failures > 120:
                self._fail("IK repeatedly failed during ANAFI horizontal insertion")
            return
        self.ik_failures = 0
        # Use one continuous local damped solver throughout horizontal
        # insertion.  Switching back to the global IK for forward contact
        # micro-steps caused a visible redundant-joint branch flicker in the
        # wrist even though the Cartesian command was only a few micrometres.
        use_horizontal_local_dls = True
        if use_horizontal_local_dls:
            try:
                action.joint_positions = (
                    self._horizontal_precontact_dls_target(
                        current_joints=current,
                        flange_position=flange_position,
                        target_position=target,
                        upright_delta=upright_delta,
                    )
                )
            except Exception as exc:
                self._fail(
                    "Step 27 local damped IK failed closed during "
                    f"horizontal insertion: {type(exc).__name__}: {exc}"
                )
                return
            self.horizontal_insert_local_dls_steps += 1
        else:
            action.joint_positions = current + np.clip(
                action.joint_positions - current, -0.0020, 0.0020
            )
        self.controller.apply_action(action)

    def step(self) -> None:
        if self.done or self.failed:
            return

        self.steps_in_state += 1
        state_timeout = STATE_TIMEOUT_BY_STATE.get(self.state, STATE_TIMEOUT_STEPS)
        if self.steps_in_state > state_timeout:
            self._fail(f"State '{self.state}' timed out after {state_timeout} steps")
            return
        self._check_gripper_bay_contact()
        if self.failed:
            return
        self._check_carrier_contacts()
        if self.failed:
            return
        self._check_workcell_contacts()
        if self.failed:
            return
        if self.state in {"extract_old", "lift_old", "transfer_old", "correct_old_recycle", "descend_recycle"}:
            self._update_grasp_slip(self.old_battery)
            if self.failed:
                return
        if self.state in {"lift_new", "transfer_new", "pre_entry_align_new", "force_insert_new"}:
            self._update_grasp_slip(self.new_battery)
            if self.failed:
                return
        if self.state == "pre_entry_align_new":
            self._step_horizontal_pre_entry()
            return
        if self.state == "force_insert_new":
            self._step_horizontal_force_insert()
            return

        if self.state in {"align_old", "align_new"}:
            self.gripper.set_collisions_enabled(False)
            self.gripper.open_step()
            if self.steps_in_state >= GRIPPER_ALIGN_STEPS:
                battery = self._active_battery()
                battery_position, _ = battery.get_world_pose()
                pregrasp_error = float(np.linalg.norm(battery_position[:2] - self._pick_position()[:2]))
                if pregrasp_error > 0.005:
                    self._fail(f"Pre-grasp centering failed: battery shifted {pregrasp_error * 1000.0:.2f} mm")
                    return
                if self.state == "align_old":
                    self.old_grasp_visual_target_error_m = pregrasp_error
                    if self.old_grasp_visual_gate_configured:
                        self.old_grasp_visual_gate_executed = True
                self.gripper.set_collisions_enabled(True)
                print(f"  pre-grasp battery centering error={pregrasp_error * 1000.0:.2f} mm")
                self._advance()
            return

        if self.state in {"close_old", "close_new"}:
            battery = self._active_battery()
            if self.steps_in_state == 1:
                self.gripper.print_fingertip_diagnostics("before close", battery)
            self.gripper.close_step()
            if (
                self.state == "close_old"
                and self.gripper.measured_aperture
                <= BATTERY_SIZE[1] + 0.006
            ):
                (
                    _,
                    _,
                    close_clearance,
                    close_clearance_y,
                    close_clearance_z,
                ) = self._command_old_guided_centering(
                    target_yz=self.old_extraction_reference_position[1:3],
                    correct_z=True,
                )
                self.min_old_extraction_clearance = min(
                    self.min_old_extraction_clearance,
                    close_clearance,
                )
                self.min_old_extraction_clearance_y = min(
                    self.min_old_extraction_clearance_y,
                    close_clearance_y,
                )
                self.min_old_extraction_clearance_z = min(
                    self.min_old_extraction_clearance_z,
                    close_clearance_z,
                )
                if close_clearance < -GUIDE_SOLVER_PENETRATION_MAX_SAFE:
                    self._fail(
                        "Old battery geometrically crossed the guide boundary "
                        "during contact closing: "
                        f"{close_clearance * 1000.0:.3f} mm "
                        f"(y={close_clearance_y * 1000.0:.3f}, "
                        f"z={close_clearance_z * 1000.0:.3f})"
                    )
                    return
            if self.steps_in_state >= GRIPPER_COMMAND_STEPS:
                self.gripper.print_fingertip_diagnostics("after close", battery)
                print(
                    f"  target/measured finger aperture="
                    f"{self.gripper.aperture * 1000.0:.1f}/"
                    f"{self.gripper.measured_aperture * 1000.0:.1f} mm"
                )
                self._print_friction_contact(battery)
                battery_position, battery_orientation = battery.get_world_pose()
                if self.state == "close_old":
                    (
                        close_old_clearance,
                        close_old_clearance_y,
                        close_old_clearance_z,
                    ) = battery_bay_clearance_yz(
                        battery_position,
                        battery_orientation,
                    )
                    print(
                        "  old battery clearance immediately after grasp: "
                        f"minimum={close_old_clearance * 1000.0:.3f} mm "
                        f"(y={close_old_clearance_y * 1000.0:.3f}, "
                        f"z={close_old_clearance_z * 1000.0:.3f})"
                    )
                tool_center, _, _ = self.gripper.get_tool_center()
                self.grasp_offset = battery_position - tool_center
                _, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
                self.grasp_flange_orientation = flange_orientation.copy()
                self._reset_grasp_slip_reference(battery)
                expected_offset = -BATTERY_GRASP_POINT_OFFSET
                grasp_residual = self.grasp_offset - expected_offset
                grasp_error = float(np.linalg.norm(grasp_residual))
                if grasp_error > 0.015:
                    self._fail(f"Grasp-zone error is {grasp_error * 1000.0:.2f} mm")
                    return
                if not self.gripper.is_grasping_battery(battery):
                    self._fail("Robotiq proxy did not report a valid battery grasp after closing")
                    return
                compensation = grasp_residual.copy()
                compensation[2] = 0.0
                if self.state == "close_old":
                    self.targets["transfer_old"] -= compensation
                    self.targets["descend_recycle"] -= compensation
                else:
                    self.targets["transfer_new"] -= compensation
                    self.targets["descend_bay"] -= compensation
                print(
                    f"  measured grasp offset={np.round(self.grasp_offset * 1000.0, 2)} mm; "
                    "placement target compensated"
                )
                self._advance()
            return

        if self.state == "release_latch":
            # The official CAD exposes a release button but not its internal
            # spring/clip mechanics.  This actuator is therefore a visible
            # kinematic interface event, not a claimed latch-force model.
            phase = min(1.0, self.steps_in_state / 90.0)
            actuator_position = (
                LATCH_ACTUATOR_RETRACTED
                + phase * (LATCH_ACTUATOR_PRESSED - LATCH_ACTUATOR_RETRACTED)
            )
            latch_prim = get_current_stage().GetPrimAtPath(LATCH_ACTUATOR_PATH)
            UsdGeom.XformCommonAPI(latch_prim).SetTranslate(
                Gf.Vec3d(*[float(value) for value in actuator_position])
            )
            guide_envelope_phase = min(
                1.0, self.steps_in_state / 150.0
            )
            set_battery_bay_guide_rest_offset(
                GUIDE_INITIAL_REST_OFFSET
                + (
                    GUIDE_COLLISION_REST_OFFSET
                    - GUIDE_INITIAL_REST_OFFSET
                )
                * guide_envelope_phase
            )
            release_force_matrix = np.asarray(
                self.old_bay_contact_view.get_contact_force_matrix(
                    dt=1.0 / 60.0
                ),
                dtype=float,
            ).reshape(-1, 3)
            lower_guide_force = float(
                np.linalg.norm(release_force_matrix[5, :])
            )
            release_wall_force = float(
                np.linalg.norm(release_force_matrix[3:5, :].sum(axis=0))
            )
            self.max_old_extraction_wall_force = max(
                self.max_old_extraction_wall_force,
                release_wall_force,
            )
            self.max_old_extraction_support_force = max(
                self.max_old_extraction_support_force,
                lower_guide_force,
            )
            self.old_release_support_overload_steps = (
                self.old_release_support_overload_steps + 1
                if lower_guide_force > OLD_EXTRACTION_SUPPORT_FORCE_MAX_SAFE
                else 0
            )
            if self.old_release_support_overload_steps >= 3:
                self._fail(
                    "Unsafe sustained lower-guide support load before "
                    f"old-battery extraction: {lower_guide_force:.2f} N"
                )
                return
            if self.steps_in_state == 1:
                self.filtered_old_support_force = lower_guide_force
            else:
                self.filtered_old_support_force += 0.10 * (
                    lower_guide_force - self.filtered_old_support_force
                )
            (
                center_error,
                angle_error,
                clearance,
                clearance_y,
                clearance_z,
            ) = self._command_old_guided_centering(
                target_yz=self.old_extraction_reference_position[1:3],
                correct_z=True,
                additional_up_step=(
                    OLD_EXTRACTION_SUPPORT_UNLOAD_STEP
                    if lower_guide_force
                    > OLD_EXTRACTION_SUPPORT_FORCE_RELEASE
                    else 0.0
                ),
            )
            self.min_old_extraction_clearance = min(
                self.min_old_extraction_clearance,
                clearance,
            )
            self.min_old_extraction_clearance_y = min(
                self.min_old_extraction_clearance_y,
                clearance_y,
            )
            self.min_old_extraction_clearance_z = min(
                self.min_old_extraction_clearance_z,
                clearance_z,
            )
            if clearance < -GUIDE_SOLVER_PENETRATION_MAX_SAFE:
                self._fail(
                    "Old battery geometrically crossed the guide boundary "
                    "during release precentering: "
                    f"{clearance * 1000.0:.3f} mm "
                    f"(y={clearance_y * 1000.0:.3f}, "
                    f"z={clearance_z * 1000.0:.3f})"
                )
                return
            target_y_signed_error = float(
                self.old_extraction_reference_position[1]
                - self.old_battery.get_world_pose()[0][1]
            )
            target_y_error = abs(target_y_signed_error)
            centered = (
                target_y_error <= OLD_EXTRACTION_PRECENTER_POSITION_TOLERANCE
                and angle_error <= OLD_EXTRACTION_PRECENTER_ANGLE_TOLERANCE
                and clearance_y >= OLD_EXTRACTION_PRECENTER_CLEARANCE
                and clearance_z >= -GUIDE_SOLVER_PENETRATION_MAX_SAFE
                and self.filtered_old_support_force
                <= OLD_EXTRACTION_SUPPORT_FORCE_RELEASE
            )
            self.old_extraction_precenter_stable_steps = (
                self.old_extraction_precenter_stable_steps + 1
                if centered
                else 0
            )
            if (
                self.steps_in_state % 20 == 0
                or self.old_extraction_precenter_stable_steps == 1
            ):
                print(
                    "  old-pack zero-penetration precenter: "
                    f"target_Y_error={target_y_signed_error * 1000.0:.3f} mm, "
                    f"compliant_YZ_command_error={center_error * 1000.0:.3f} mm, "
                    f"angle={np.rad2deg(angle_error):.3f} deg, "
                    f"clearance={clearance * 1000.0:.3f} mm "
                    f"(y={clearance_y * 1000.0:.3f}, "
                    f"z={clearance_z * 1000.0:.3f}), stable="
                    f"{self.old_extraction_precenter_stable_steps}/"
                    f"{OLD_EXTRACTION_PRECENTER_STABLE_STEPS}, "
                    f"z_minus_force_raw/filtered="
                    f"{lower_guide_force:.3f}/"
                    f"{self.filtered_old_support_force:.3f} N"
                )
            if (
                self.old_extraction_precenter_stable_steps
                >= OLD_EXTRACTION_PRECENTER_STABLE_STEPS
                and guide_envelope_phase >= 1.0
            ):
                print(
                    "  ANAFI battery release button pressed; guided pack "
                    "centered and level before horizontal extraction"
                )
                self._advance()
            return

        if self.state in {"open_old", "open_new"}:
            if self.steps_in_state == 1:
                if self.state == "open_old":
                    self._release_old_transport_lock()
                    # While the fingers constrain the pack, PhysX can report a
                    # non-zero solver velocity even when the 30-frame world-pose
                    # window proves that the pack is stationary.  If that
                    # latent value is retained when the proxy contacts are
                    # removed it becomes a fictitious release impulse.  Match
                    # the rigid-body state to the measured stationary state in
                    # the same step as release; gravity and tray friction then
                    # govern the free pack normally.
                    self.old_battery.set_linear_velocity(np.zeros(3))
                    self.old_battery.set_angular_velocity(np.zeros(3))
                    print(
                        "  recycle release velocity synchronized to measured "
                        "stationary pose"
                    )
                # The hidden cuboids represent only the compliant contact pads,
                # not the real finger links' outward retraction path.  Disable
                # those proxy collisions after support has been transferred to
                # the recycle table or battery seat, otherwise their simplified
                # boxes can sweep through and launch an already released pack.
                # Friction/contact remains active throughout both grasps and all
                # carried motion; only the post-placement opening is excluded.
                if self.state == "open_new":
                    # Step 28.4: the frozen completion logic has already proved
                    # a stationary supported seat through either its preferred
                    # force band or its 30-frame contact-qualified geometry
                    # path.  Synchronize only residual solver velocity at
                    # release, as the accepted old-pack recycle release does.
                    # The measured pose is not changed and there is no in-bay
                    # search or reinsertion.
                    self.new_battery.set_linear_velocity(np.zeros(3))
                    self.new_battery.set_angular_velocity(np.zeros(3))
                    print(
                        "  seated new-pack release velocity synchronized to "
                        "the verified stationary seat"
                    )
                    self.gripper.set_collisions_enabled(False)
            if self.state == "open_old" and self.gripper.collisions_enabled:
                # Unload the old pack through a real gradual finger motion.
                # At 0.20 mm aperture change per 60 Hz step this is 12 mm/s,
                # below the declared 20 mm/s Robotiq command.  Remove the
                # simplified pad colliders only after a 60 mm clear aperture,
                # when they no longer touch the 50 mm-wide pack.
                self.gripper.open_step(max_delta=0.00020)
                if self.gripper.aperture >= GRIPPER_FAST_APERTURE:
                    self.old_battery.set_linear_velocity(np.zeros(3))
                    self.old_battery.set_angular_velocity(np.zeros(3))
                    self.gripper.set_collisions_enabled(False)
                    print(
                        "  recycle grasp unloaded through physical opening; "
                        f"clear aperture={self.gripper.aperture * 1000.0:.1f} mm"
                    )
            else:
                self.gripper.open_step()
            if self.gripper.is_width_reached():
                self._advance()
            return

        if self.state == "extract_old":
            battery_position, battery_orientation = self.old_battery.get_world_pose()
            force_matrix = np.asarray(
                self.old_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            guide_force = force_matrix[3:, :].sum(axis=0)
            guide_force[0] = 0.0
            lateral_force = float(np.linalg.norm(guide_force))
            wall_force = float(
                np.linalg.norm(force_matrix[3:5, :].sum(axis=0))
            )
            lower_guide_force = float(np.linalg.norm(force_matrix[5, :]))
            self.max_old_extraction_lateral_force = max(
                self.max_old_extraction_lateral_force, lateral_force
            )
            self.max_old_extraction_wall_force = max(
                self.max_old_extraction_wall_force, wall_force
            )
            self.max_old_extraction_support_force = max(
                self.max_old_extraction_support_force, lower_guide_force
            )
            self.lateral_contact_steps = (
                self.lateral_contact_steps + 1
                if (
                    wall_force > OLD_EXTRACTION_WALL_FORCE_MAX_SAFE
                    or lower_guide_force
                    > OLD_EXTRACTION_SUPPORT_FORCE_MAX_SAFE
                )
                else 0
            )
            if self.lateral_contact_steps >= 3:
                self._fail(
                    "Unsafe sustained guide contact during old-battery "
                    f"extraction: wall={wall_force:.2f} N, "
                    f"z_minus={lower_guide_force:.2f} N"
                )
                return

            lateral_center_error = float(
                np.linalg.norm(
                    battery_position[1:3]
                    - ACTUAL_BATTERY_BAY_POSITION[1:3]
                )
            )
            battery_front_x = battery_position[0] + BATTERY_SIZE[0] / 2.0
            guide_overlap = battery_front_x - BATTERY_BAY_GUIDE_ENTRY_X
            still_in_guide = battery_front_x >= BATTERY_BAY_GUIDE_ENTRY_X
            upright_delta, angle_error = limited_upright_correction(
                battery_orientation,
                OLD_EXTRACTION_UPRIGHT_MAX_STEP,
            )
            if still_in_guide and lateral_center_error > OLD_EXTRACTION_MAX_CENTER_ERROR:
                self._fail(
                    "Old battery deviated from bay centerline during guided extraction: "
                    f"{lateral_center_error * 1000.0:.2f} mm"
                )
                return
            clearance_y = float("nan")
            clearance_z = float("nan")
            if still_in_guide:
                clearance, clearance_y, clearance_z = battery_bay_clearance_yz(
                    battery_position, battery_orientation
                )
                self.min_old_extraction_clearance = min(
                    self.min_old_extraction_clearance, clearance
                )
                self.min_old_extraction_clearance_y = min(
                    self.min_old_extraction_clearance_y, clearance_y
                )
                self.min_old_extraction_clearance_z = min(
                    self.min_old_extraction_clearance_z, clearance_z
                )
                if clearance < -GUIDE_SOLVER_PENETRATION_MAX_SAFE:
                    self._fail(
                        "Old battery geometrically crossed the guide boundary "
                        "during extraction: "
                        f"{clearance * 1000.0:.3f} mm "
                        f"(y={clearance_y * 1000.0:.3f}, "
                        f"z={clearance_z * 1000.0:.3f})"
                    )
                    return
                if min(clearance_y, clearance_z) < OLD_EXTRACTION_CLEARANCE_GUARD:
                    self.old_extraction_clearance_guard_active = True
                elif (
                    self.old_extraction_clearance_guard_active
                    and min(clearance_y, clearance_z)
                    >= OLD_EXTRACTION_CLEARANCE_RELEASE
                    and angle_error <= OLD_EXTRACTION_PRECENTER_ANGLE_TOLERANCE
                ):
                    self.old_extraction_clearance_guard_active = False
            if battery_position[0] <= EXTRACTED_BATTERY_POSITION[0] + 0.002:
                self.gripper.move_to_width(
                    ROBOTIQ_2F85_OLD_TRANSPORT_WIDTH,
                    force=ROBOTIQ_2F85_OLD_TRANSPORT_FORCE,
                    command_name="close",
                )
                print(
                    f"  horizontal extraction clear; lateral peak="
                    f"{self.max_old_extraction_lateral_force:.2f} N, "
                    f"min clearance={self.min_old_extraction_clearance * 1000.0:.2f} mm, "
                    "rear stroke="
                    f"{(ACTUAL_BATTERY_BAY_POSITION[0] - battery_position[0]) * 1000.0:.1f} mm, "
                    "free-space transport clamp="
                    f"{ROBOTIQ_2F85_OLD_TRANSPORT_FORCE:.0f} N at "
                    f"{ROBOTIQ_2F85_OLD_TRANSPORT_WIDTH * 1000.0:.1f} mm"
                )
                self._engage_old_transport_lock()
                if self.failed:
                    return
                self._advance()
                return

            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            target = flange_position.copy()
            # Release-latch precentering establishes the guide frame.  During
            # the long slide, do not continuously chase the visual datum:
            # guide support plus grasp compliance otherwise turns that command
            # into pad-frame slip.  Use a very small concurrent Y trim rather
            # than repeated stop-and-recenter impulses against the guides.
            if still_in_guide:
                load_transfer_active = (
                    guide_overlap <= OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP
                    and lower_guide_force
                    < OLD_EXTRACTION_LOAD_TRANSFER_SUPPORT_FORCE
                )
                target[1] += float(
                    np.clip(
                        self.old_extraction_reference_position[1]
                        - battery_position[1],
                        -(
                            0.00004
                            if load_transfer_active
                            else 0.000005
                        ),
                        0.00004
                        if load_transfer_active
                        else 0.000005,
                    )
                )
                if (
                    self.old_extraction_clearance_guard_active
                    and clearance_z < OLD_EXTRACTION_CLEARANCE_RELEASE
                ):
                    target[2] += float(
                        np.clip(
                            self.old_extraction_reference_position[2]
                            - battery_position[2],
                            0.0,
                            0.00001,
                        )
                    )
            if lower_guide_force > OLD_EXTRACTION_SUPPORT_FORCE_MOVE:
                target[2] += OLD_EXTRACTION_SUPPORT_UNLOAD_STEP
            if (
                still_in_guide
                and load_transfer_active
            ):
                self.old_extraction_load_transfer_executed = True
                self.gripper.command_close(
                    force=ROBOTIQ_2F85_MAX_COMMAND_FORCE
                )
                target[2] += float(
                    np.clip(
                        self.old_extraction_reference_position[2]
                        + OLD_EXTRACTION_LOAD_TRANSFER_LIFT
                        - battery_position[2],
                        0.0,
                        OLD_EXTRACTION_LOAD_TRANSFER_LIFT_STEP,
                    )
                )
            if (
                not self.old_extraction_clearance_guard_active
                and wall_force <= 4.0
                and lower_guide_force <= OLD_EXTRACTION_SUPPORT_FORCE_MOVE
            ):
                target += REMOVAL_AXIS * OLD_EXTRACTION_UP_STEP
            if self.steps_in_state % 300 == 0:
                print(
                    f"  horizontal extraction: lateral={lateral_force:.2f} N, "
                    f"battery x={battery_position[0]:.5f} m, "
                    f"angle={np.rad2deg(angle_error):.3f} deg, "
                    f"wall_force={wall_force:.3f} N, "
                    f"target_Y_error="
                    f"{(self.old_extraction_reference_position[1] - battery_position[1]) * 1000.0:.3f} mm, "
                    f"z_minus_force={lower_guide_force:.3f} N, "
                    f"clearance_y/z={clearance_y * 1000.0:.3f}/"
                    f"{clearance_z * 1000.0:.3f} mm, "
                    f"clearance_guard={self.old_extraction_clearance_guard_active}"
                )
            target_orientation = quaternion_multiply(
                upright_delta,
                flange_orientation,
            )
            action, success = self.ik.compute_inverse_kinematics(
                target_position=target,
                target_orientation=target_orientation,
                position_tolerance=0.00005,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("IK repeatedly failed during constrained old-battery extraction")
                return
            self.ik_failures = 0
            current = self.robot.get_joint_positions()
            action.joint_positions = current + np.clip(
                action.joint_positions - current, -0.0020, 0.0020
            )
            self.controller.apply_action(action)
            return

        if self.state == "correct_old_recycle":
            battery_position, battery_orientation = self.old_battery.get_world_pose()
            position_error = RECYCLE_POSITION[:2] - battery_position[:2]
            xy_error = float(np.linalg.norm(position_error))
            upright_delta, angle_error = limited_upright_correction(
                battery_orientation, BATTERY_YAW_MAX_STEP
            )
            self.stable_steps = (
                self.stable_steps + 1
                if xy_error <= BATTERY_CLOSED_LOOP_TOLERANCE
                and angle_error <= OLD_RECYCLE_UPRIGHT_TOLERANCE
                else 0
            )
            if self.steps_in_state % 60 == 0:
                print(
                    f"  old recycle correction: xy={xy_error * 1000.0:.2f} mm, "
                    f"upright angle={np.rad2deg(angle_error):.2f} deg, "
                    f"yaw error={np.rad2deg(abs(quaternion_yaw(battery_orientation))):.2f} deg, "
                    f"z={battery_position[2]:.5f} m"
                )
            if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
                print(
                    f"  old battery recycle alignment: xy={xy_error * 1000.0:.2f} mm, "
                    f"upright angle={np.rad2deg(angle_error):.2f} deg, "
                    f"yaw error={np.rad2deg(abs(quaternion_yaw(battery_orientation))):.2f} deg"
                )
                _, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
                self.grasp_flange_orientation = flange_orientation.copy()
                self._advance()
                return
            if self.stable_steps > 0:
                # The measured pack pose already satisfies both recycle
                # tolerances.  Re-solving IK for the residual 0.1 mm position
                # error and 0.24 degree attitude error every frame created a
                # visible endpoint tremor without improving placement.
                return
            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            position_norm = float(np.linalg.norm(position_error))
            if position_norm > 0.0005:
                position_error *= 0.0005 / position_norm
            target = flange_position.copy()
            target[:2] += position_error
            target_orientation = quaternion_multiply(upright_delta, flange_orientation)
            action, success = self.ik.compute_inverse_kinematics(
                target_position=target,
                target_orientation=target_orientation,
                position_tolerance=0.00005,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("IK repeatedly failed during old-battery recycle alignment")
                return
            self.ik_failures = 0
            current = self.robot.get_joint_positions()
            action.joint_positions = current + np.clip(action.joint_positions - current, -0.003, 0.003)
            self.controller.apply_action(action)
            return

        if self.state == "descend_recycle":
            battery_position, _ = self.old_battery.get_world_pose()
            battery_bottom = float(battery_position[2] - BATTERY_CENTER_Z)
            recycle_hover_clearance = RECYCLE_RELEASE_CLEARANCE
            recycle_bottom_clearance = battery_bottom - RECYCLE_TRAY_TOP_Z
            recycle_xy_error_vector = RECYCLE_POSITION[:2] - battery_position[:2]
            recycle_xy_error = float(np.linalg.norm(recycle_xy_error_vector))
            recycle_xy_correction = recycle_xy_error_vector.copy()
            if recycle_xy_error > RECYCLE_DESCENT_XY_MAX_STEP:
                recycle_xy_correction *= (
                    RECYCLE_DESCENT_XY_MAX_STEP / recycle_xy_error
                )
            support_engaged = (
                recycle_bottom_clearance
                <= recycle_hover_clearance + 0.0005
            )
            recycle_settle_xy_tolerance = (
                RECYCLE_SUPPORTED_XY_SETTLE_TOLERANCE
                if support_engaged
                else BATTERY_CLOSED_LOOP_TOLERANCE
            )
            ready_to_settle = (
                recycle_bottom_clearance <= recycle_hover_clearance
                and recycle_xy_error <= recycle_settle_xy_tolerance
            )
            if ready_to_settle:
                battery_linear_velocity = np.asarray(
                    self.old_battery.get_linear_velocity(), dtype=float
                )
                battery_linear_speed = float(np.linalg.norm(battery_linear_velocity))
                battery_horizontal_speed = float(
                    np.linalg.norm(battery_linear_velocity[:2])
                )
                self.recycle_position_history.append(battery_position.copy())
                if (
                    len(self.recycle_position_history)
                    > RECYCLE_RELEASE_WINDOW_STEPS + 1
                ):
                    self.recycle_position_history.pop(0)
                if (
                    len(self.recycle_position_history)
                    < RECYCLE_RELEASE_WINDOW_STEPS + 1
                ):
                    measured_horizontal_speed = float("inf")
                else:
                    measured_horizontal_speed = float(
                        np.linalg.norm(
                            self.recycle_position_history[-1][:2]
                            - self.recycle_position_history[0][:2]
                        )
                        / (RECYCLE_RELEASE_WINDOW_STEPS * AXIAL_ADMITTANCE_DT)
                    )
                self.last_recycle_battery_position = battery_position.copy()
                flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
                if self.recycle_hold_position is None:
                    self.recycle_hold_position = flange_position.copy()
                    self.recycle_hold_orientation = flange_orientation.copy()
                self.stable_steps = (
                    self.stable_steps + 1
                    if measured_horizontal_speed <= RECYCLE_RELEASE_MAX_LINEAR_SPEED
                    else 0
                )
                if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
                    print(
                        "  recycle release settling: "
                        "bottom clearance="
                        f"{recycle_bottom_clearance * 1000.0:.2f} mm, "
                        f"xy error={recycle_xy_error * 1000.0:.2f} mm, "
                        f"velocity={np.round(battery_linear_velocity * 1000.0, 2)} mm/s, "
                        f"solver horizontal speed={battery_horizontal_speed * 1000.0:.2f} mm/s, "
                        "measured horizontal speed="
                        f"{measured_horizontal_speed * 1000.0:.2f} mm/s, "
                        f"stable={self.stable_steps}/{RECYCLE_RELEASE_STABLE_STEPS}"
                    )
                if self.stable_steps >= RECYCLE_RELEASE_STABLE_STEPS:
                    print(
                        "  recycle hover settled; "
                        "measured horizontal speed="
                        f"{measured_horizontal_speed * 1000.0:.2f} mm/s, "
                        f"solver horizontal speed={battery_horizontal_speed * 1000.0:.2f} mm/s, "
                        f"total speed={battery_linear_speed * 1000.0:.2f} mm/s"
                    )
                    self._advance()
                    return
                # Retain the last articulation target while the measured pose
                # window settles.  Recomputing the same Cartesian hold through
                # global IK each frame made redundant joints alternate even
                # though the battery's measured horizontal speed was zero.
                return
            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            if self.recycle_descent_reference_position is None:
                # Calibrate a fixed absolute XY reference from the measured
                # battery center at state entry.  Do not integrate from the
                # latest flange pose: small tracking errors would otherwise
                # become the next command and accumulate over the long stroke.
                self.recycle_descent_reference_position = flange_position.copy()
                self.recycle_descent_reference_position[:2] += (
                    RECYCLE_POSITION[:2] - battery_position[:2]
                )
            target = flange_position.copy()
            target[:2] = (
                self.recycle_descent_reference_position[:2]
                + recycle_xy_correction
            )
            if recycle_bottom_clearance > recycle_hover_clearance:
                recycle_down_step = (
                    0.00010 if recycle_bottom_clearance <= 0.005 else 0.00035
                )
                target[2] -= min(
                    recycle_down_step,
                    recycle_bottom_clearance - recycle_hover_clearance,
                )
            if self.steps_in_state % 120 == 0:
                print(
                    "  recycle closed-loop descent: "
                    f"xy error={recycle_xy_error * 1000.0:.2f} mm, "
                    f"bottom clearance={recycle_bottom_clearance * 1000.0:.2f} mm"
                )
            target_orientation = (
                self.grasp_flange_orientation
                if self.grasp_flange_orientation is not None
                else flange_orientation
            )
            action, success = self.ik.compute_inverse_kinematics(
                target_position=target,
                target_orientation=target_orientation,
                position_tolerance=0.00005,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("IK repeatedly failed during controlled recycle descent")
                return
            self.ik_failures = 0
            current = self.robot.get_joint_positions()
            action.joint_positions = current + np.clip(
                action.joint_positions - current, -0.0015, 0.0015
            )
            self.controller.apply_action(action)
            return

        if self.state == "correct_new":
            # Correct the carried battery itself immediately before release.  The
            # one-shot grasp-offset compensation above cannot observe relative
            # slip accumulated during transfer and descent.
            battery_position, battery_orientation = self.new_battery.get_world_pose()
            battery_yaw = quaternion_yaw(battery_orientation)
            upright_delta, battery_angle_error = limited_upright_correction(
                battery_orientation, BATTERY_YAW_MAX_STEP
            )
            pre_release_target = (
                NOMINAL_BATTERY_BAY_POSITION[:2]
                + INSERTION_ENTRY_BIAS
                - NEW_BATTERY_RELEASE_SHIFT
            )
            battery_error = pre_release_target - battery_position[:2]
            battery_xy_error = float(np.linalg.norm(battery_error))
            force_matrix = np.asarray(
                self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            guide_force_xy = force_matrix[3:, :2].sum(axis=0)
            lateral_force = float(np.linalg.norm(guide_force_xy))
            self.max_lateral_bay_force = max(self.max_lateral_bay_force, lateral_force)
            self.lateral_contact_steps = self.lateral_contact_steps + 1 if lateral_force > 5.0 else 0
            if self.lateral_contact_steps >= 3:
                self._fail(
                    f"Unsafe sustained side contact during insertion alignment: {lateral_force:.2f} N"
                )
                return
            self.stable_steps = (
                self.stable_steps + 1
                if battery_xy_error <= BATTERY_CLOSED_LOOP_TOLERANCE
                and battery_angle_error <= BATTERY_YAW_TOLERANCE
                and battery_position[2] - BATTERY_CENTER_Z
                >= BAY_GUIDE_TOP_Z + PRE_INSERTION_MIN_BOTTOM_CLEARANCE
                else 0
            )
            if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
                print(
                    "  pre-insertion battery closed-loop error="
                    f"{battery_xy_error * 1000.0:.2f} mm; "
                    f"3D angle={np.rad2deg(battery_angle_error):.2f} deg; "
                    f"yaw={np.rad2deg(battery_yaw):.2f} deg; "
                    f"bottom clearance above guide="
                    f"{(battery_position[2] - BATTERY_CENTER_Z - BAY_GUIDE_TOP_Z) * 1000.0:.2f} mm; "
                    f"release-bias target={np.round(pre_release_target, 5)}"
                )
                self._advance()
                return

            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            correction_norm = float(np.linalg.norm(battery_error))
            if correction_norm > BATTERY_CLOSED_LOOP_MAX_STEP:
                battery_error *= BATTERY_CLOSED_LOOP_MAX_STEP / correction_norm
            correction_target = flange_position.copy()
            if lateral_force > 1.0:
                # Force is reported on the battery and already points away
                # from the contacting wall: follow it to unload contact.
                correction_target[:2] += 0.0005 * guide_force_xy / lateral_force
                if self.steps_in_state % 30 == 0:
                    print(
                        f"  side contact {lateral_force:.2f} N; geometric XY correction suspended, unloading"
                    )
            else:
                correction_target[:2] += battery_error
            correction_orientation = quaternion_multiply(upright_delta, flange_orientation)
            action, success = self.ik.compute_inverse_kinematics(
                target_position=correction_target,
                target_orientation=correction_orientation,
                position_tolerance=0.0001,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("Numerical IK repeatedly failed during battery closed-loop correction")
                return
            self.ik_failures = 0
            current_joints = self.robot.get_joint_positions()
            action.joint_positions = current_joints + np.clip(
                action.joint_positions - current_joints, -0.006, 0.006
            )
            self.controller.apply_action(action)
            return

        if self.state == "pre_entry_align_new":
            # Move the carried new battery to a fixed hover just above the guide
            # mouth, then close the loop on battery XY and attitude before any
            # part of the battery enters the close-fit bay.  This prevents the
            # visually/physically invalid behavior of inserting first and then
            # correcting pose inside the box.
            battery_position, battery_orientation = self.new_battery.get_world_pose()
            target_battery_center = self.new_bay_reference_position.copy()
            target_battery_center[2] = (
                BATTERY_CENTER_Z
                + BAY_GUIDE_TOP_Z
                + ENTRY_HOVER_BOTTOM_CLEARANCE
            )
            battery_error = target_battery_center - battery_position
            battery_xy_error = float(np.linalg.norm(battery_error[:2]))
            battery_z_error = float(battery_error[2])
            upright_delta, battery_angle_error = limited_upright_correction(
                battery_orientation, BATTERY_YAW_MAX_STEP
            )
            battery_bottom = battery_position[2] - BATTERY_CENTER_Z
            bottom_clearance = battery_bottom - BAY_GUIDE_TOP_Z
            force_matrix = np.asarray(
                self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            guide_force_xy = force_matrix[3:, :2].sum(axis=0)
            lateral_force = float(np.linalg.norm(guide_force_xy))
            self.max_lateral_bay_force = max(self.max_lateral_bay_force, lateral_force)
            if lateral_force > 1.0:
                self._fail(
                    "New battery touched guide wall before entry alignment completed: "
                    f"{lateral_force:.2f} N"
                )
                return
            if battery_bottom <= BAY_GUIDE_TOP_Z:
                self._fail(
                    "New battery entered the guide before pre-entry alignment completed"
                )
                return
            self.stable_steps = (
                self.stable_steps + 1
                if battery_xy_error <= 0.0005
                and abs(battery_z_error) <= 0.0005
                and battery_angle_error <= BATTERY_YAW_TOLERANCE
                else 0
            )
            if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
                clearance, clearance_x, clearance_y = battery_bay_clearance_xy(
                    battery_position, battery_orientation
                )
                print(
                    "  pre-entry hover alignment: "
                    f"xy={battery_xy_error * 1000.0:.2f} mm, "
                    f"z_err={battery_z_error * 1000.0:.2f} mm, "
                    f"bottom_clearance={bottom_clearance * 1000.0:.2f} mm, "
                    f"clearance={clearance * 1000.0:.2f} mm "
                    f"(x={clearance_x * 1000.0:.2f}, y={clearance_y * 1000.0:.2f}), "
                    f"angle={np.rad2deg(battery_angle_error):.2f} deg"
                )
            if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
                print(
                    "  pre-entry alignment locked above guide: "
                    f"xy={battery_xy_error * 1000.0:.2f} mm, "
                    f"bottom_clearance={bottom_clearance * 1000.0:.2f} mm, "
                    f"3D angle={np.rad2deg(battery_angle_error):.2f} deg"
                )
                self._advance()
                return

            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            correction = battery_error.copy()
            xy_norm = float(np.linalg.norm(correction[:2]))
            if xy_norm > 0.0010:
                correction[:2] *= 0.0010 / xy_norm
            correction[2] = float(np.clip(correction[2], -0.00035, 0.00035))
            correction_target = flange_position + correction
            correction_orientation = quaternion_multiply(upright_delta, flange_orientation)
            action, success = self.ik.compute_inverse_kinematics(
                target_position=correction_target,
                target_orientation=correction_orientation,
                position_tolerance=0.00005,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("IK repeatedly failed during pre-entry alignment")
                return
            self.ik_failures = 0
            current_joints = self.robot.get_joint_positions()
            action.joint_positions = current_joints + np.clip(
                action.joint_positions - current_joints, -0.004, 0.004
            )
            self.controller.apply_action(action)
            return

        if self.state == "force_insert_new":
            force_matrix = np.asarray(
                self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            raw_axial_force = float(abs(force_matrix[0, 2]))
            guide_force_xy = force_matrix[3:, :2].sum(axis=0)
            lateral_force = float(np.linalg.norm(guide_force_xy))
            self.max_axial_bay_force = max(self.max_axial_bay_force, raw_axial_force)
            self.max_lateral_bay_force = max(self.max_lateral_bay_force, lateral_force)
            self.filtered_axial_force += AXIAL_FORCE_FILTER_ALPHA * (
                raw_axial_force - self.filtered_axial_force
            )

            self.lateral_contact_steps = self.lateral_contact_steps + 1 if lateral_force > 5.0 else 0
            if self.lateral_contact_steps >= 3:
                self._fail(f"Unsafe sustained side contact during force insertion: {lateral_force:.2f} N")
                return
            if raw_axial_force > AXIAL_FORCE_MAX_SAFE:
                self._fail(f"Unsafe axial insertion force: {raw_axial_force:.2f} N")
                return

            battery_position, battery_orientation = self.new_battery.get_world_pose()
            if self.last_insert_battery_z is None:
                self.current_insert_battery_vz = 0.0
            else:
                raw_insert_battery_vz = (
                    float(battery_position[2]) - self.last_insert_battery_z
                ) / AXIAL_ADMITTANCE_DT
                self.current_insert_battery_vz += (
                    AXIAL_PRECONTACT_VELOCITY_FILTER_ALPHA
                    * (raw_insert_battery_vz - self.current_insert_battery_vz)
                )
            self.last_insert_battery_z = float(battery_position[2])
            battery_bottom = battery_position[2] - BATTERY_CENTER_Z
            clearance, clearance_x, clearance_y = battery_bay_clearance_xy(
                battery_position, battery_orientation
            )
            contact_breakdown = self._contact_breakdown(
                force_matrix, battery_position, battery_orientation
            )
            pad_pressure = self.gripper.estimate_pad_pressure(
                contact_breakdown["estimated_tool_pad_force_norm_n"]
            )
            self.max_estimated_pad_pressure = max(self.max_estimated_pad_pressure, pad_pressure)
            if battery_bottom <= BAY_GUIDE_TOP_Z + 0.001:
                self.min_new_insertion_clearance = min(self.min_new_insertion_clearance, clearance)
                if clearance < 0.0008 and lateral_force > 0.2:
                    self._fail(
                        "New battery side clearance collapsed during insertion: "
                        f"{clearance * 1000.0:.2f} mm, lateral={lateral_force:.2f} N"
                    )
                    return
            in_force_band = (
                abs(self.filtered_axial_force - AXIAL_FORCE_TARGET) <= AXIAL_FORCE_TOLERANCE
                and self.max_axial_bay_force > 0.5
                and battery_position[2]
                <= self.new_bay_reference_position[2] + 0.0020
                and lateral_force <= 1.0
            )
            stable_steps_before_update = self.stable_steps
            self.stable_steps = self.stable_steps + 1 if in_force_band else 0
            if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
                print(
                    f"  hybrid insertion: Fz raw={raw_axial_force:.2f} N, "
                    f"filtered={self.filtered_axial_force:.2f} N, "
                    f"lateral={lateral_force:.2f} N, z={battery_position[2]:.5f} m, "
                    f"xy={np.round(battery_position[:2], 5)}, "
                    f"clearance={clearance * 1000.0:.2f} mm "
                    f"(x={clearance_x * 1000.0:.2f}, y={clearance_y * 1000.0:.2f}), "
                    f"yaw={np.rad2deg(quaternion_yaw(battery_orientation)):.2f} deg"
                )
            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            correction_target = flange_position.copy()
            force_error = AXIAL_FORCE_TARGET - self.filtered_axial_force
            contact_phase = (
                raw_axial_force > 0.5
                or battery_bottom <= BAY_GUIDE_TOP_Z + 0.006
                or battery_position[2]
                <= self.new_bay_reference_position[2] + 0.003
            )
            if raw_axial_force > AXIAL_FIRST_CONTACT_THRESHOLD and not self.axial_first_contact_seen:
                self.axial_first_contact_seen = True
                self.axial_first_contact_steps = 0
                # The free-space admittance is normally saturated downward at
                # first contact.  Clear that stored velocity immediately so it
                # cannot re-command penetration after the short braking phase.
                self.axial_admittance_velocity = 0.0
            if self.axial_first_contact_seen:
                self.axial_first_contact_steps += 1
            self._append_contact_breakdown_trace(
                contact_breakdown=contact_breakdown,
                battery_position=battery_position,
                battery_orientation=battery_orientation,
                battery_bottom=battery_bottom,
                clearance=clearance,
                clearance_x=clearance_x,
                clearance_y=clearance_y,
                raw_axial_force=raw_axial_force,
                lateral_force=lateral_force,
            )
            if self.stable_steps >= AXIAL_FORCE_STABLE_STEPS:
                self._append_axial_trace(
                    raw_axial_force=raw_axial_force,
                    lateral_force=lateral_force,
                    battery_position=battery_position,
                    battery_orientation=battery_orientation,
                    battery_bottom=battery_bottom,
                    clearance=clearance,
                    clearance_x=clearance_x,
                    clearance_y=clearance_y,
                    target_flange_z=correction_target[2],
                    force_error=force_error,
                    contact_phase=contact_phase,
                    in_force_band=in_force_band,
                    stable_steps_before_update=stable_steps_before_update,
                )
                print(
                    f"  axial force stabilized at {self.filtered_axial_force:.2f} N "
                    f"for {AXIAL_FORCE_STABLE_STEPS} steps"
                )
                self._advance()
                return

            upright_delta, _ = limited_upright_correction(
                battery_orientation, 0.35 * BATTERY_YAW_MAX_STEP
            )
            correction_orientation = quaternion_multiply(upright_delta, flange_orientation)
            if lateral_force > 1.0:
                # Hybrid selection: suspend axial insertion and unload in the
                # measured lateral-force direction instead of chasing XY pose.
                correction_target[:2] += 0.0001 * guide_force_xy / lateral_force
                correction_target[2] += 0.00005
            else:
                # Hybrid selection matrix used in this simplified controller:
                # XY and yaw remain position-controlled while Z is governed by
                # the force/admittance loop.  This models the desired real
                # insertion behavior better than letting the battery drift until
                # it contacts a guide wall.
                battery_error = (
                    self.new_bay_reference_position[:2]
                    + INSERTION_ENTRY_BIAS
                    - battery_position[:2]
                )
                error_norm = float(np.linalg.norm(battery_error))
                xy_step = 0.00080 if battery_bottom > BAY_GUIDE_TOP_Z else 0.00025
                if error_norm > xy_step:
                    battery_error *= xy_step / error_norm
                correction_target[:2] += battery_error
                in_precontact_approach = (
                    not self.axial_first_contact_seen
                    and battery_bottom <= AXIAL_PRECONTACT_BOTTOM_HEIGHT
                )
                in_contact_reapproach = (
                    self.axial_first_contact_seen
                    and raw_axial_force <= AXIAL_FIRST_CONTACT_THRESHOLD
                    and self.filtered_axial_force <= AXIAL_FIRST_CONTACT_THRESHOLD
                )
                in_first_contact_transition = (
                    self.axial_first_contact_seen
                    and self.axial_first_contact_steps <= AXIAL_FIRST_CONTACT_TRANSITION_STEPS
                )
                onset_impact = (
                    self.filtered_axial_force < AXIAL_CONTACT_ONSET_FILTER_RELEASE
                    and raw_axial_force > AXIAL_CONTACT_ONSET_UNLOAD_THRESHOLD
                )
                if (
                    raw_axial_force > AXIAL_FIRST_CONTACT_UNLOAD_THRESHOLD
                    or onset_impact
                ):
                    # Raw force reacts one filter window earlier than the
                    # admittance signal.  Keep this emergency unloading branch
                    # active for every re-contact, not only the first ten
                    # transition frames.
                    self.axial_admittance_velocity = 0.0
                    unload_reference = (
                        self.axial_precontact_target_z
                        if self.axial_precontact_target_z is not None
                        else flange_position[2]
                    )
                    self.axial_precontact_target_z = (
                        unload_reference + AXIAL_FIRST_CONTACT_UP_STEP
                    )
                    self.axial_precontact_stable_steps = 0
                    correction_target[2] = self.axial_precontact_target_z
                elif in_precontact_approach or in_contact_reapproach:
                    # Do not wait for a force sample before arresting the long
                    # deep-bay descent.  The physical joint controller can lag
                    # the per-frame flange target, so use measured battery
                    # velocity in the final 2.5 mm and approach the seat only
                    # after that residual velocity has been removed.
                    self.axial_admittance_velocity = 0.0
                    if self.axial_precontact_target_z is None:
                        self.axial_precontact_target_z = float(flange_position[2])
                        self.axial_precontact_stable_steps = 0
                    velocity_settled = (
                        abs(self.current_insert_battery_vz)
                        <= abs(AXIAL_PRECONTACT_MAX_DESCENT_VELOCITY)
                    )
                    self.axial_precontact_stable_steps = (
                        self.axial_precontact_stable_steps + 1
                        if velocity_settled
                        else 0
                    )
                    if (
                        self.axial_precontact_stable_steps
                        >= AXIAL_PRECONTACT_SETTLE_STEPS
                    ):
                        self.axial_precontact_target_z -= AXIAL_PRECONTACT_DOWN_STEP
                    correction_target[2] = self.axial_precontact_target_z
                elif in_first_contact_transition:
                    # Command enough upward travel to overcome the measured
                    # joint/controller lag while the battery is still moving
                    # downward.  A 0.04 mm command was smaller than the observed
                    # ~0.05 mm/frame lag and therefore allowed force to build
                    # even though the nominal target was unloading.  The normal
                    # 30 N hard stop remains unchanged.
                    if (
                        self.current_insert_battery_vz
                        < AXIAL_FIRST_CONTACT_DESCENT_VELOCITY
                    ):
                        transition_reference = (
                            self.axial_precontact_target_z
                            if self.axial_precontact_target_z is not None
                            else flange_position[2]
                        )
                        self.axial_precontact_target_z = (
                            transition_reference + AXIAL_FIRST_CONTACT_UP_STEP
                        )
                        correction_target[2] = self.axial_precontact_target_z
                    elif self.axial_precontact_target_z is not None:
                        correction_target[2] = self.axial_precontact_target_z
                    # Otherwise hold Z during the short first-contact transition.
                else:
                    self.axial_precontact_target_z = None
                    self.axial_precontact_stable_steps = 0
                    correction_target[2] += self._axial_admittance_step(force_error, contact_phase)
            self._append_axial_trace(
                raw_axial_force=raw_axial_force,
                lateral_force=lateral_force,
                battery_position=battery_position,
                battery_orientation=battery_orientation,
                battery_bottom=battery_bottom,
                clearance=clearance,
                clearance_x=clearance_x,
                clearance_y=clearance_y,
                target_flange_z=correction_target[2],
                force_error=force_error,
                contact_phase=contact_phase,
                in_force_band=in_force_band,
                stable_steps_before_update=stable_steps_before_update,
            )
            action, success = self.ik.compute_inverse_kinematics(
                target_position=correction_target,
                target_orientation=correction_orientation,
                position_tolerance=0.00005,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("IK repeatedly failed during hybrid force insertion")
                return
            current = self.robot.get_joint_positions()
            action.joint_positions = current + np.clip(action.joint_positions - current, -0.0015, 0.0015)
            self.controller.apply_action(action)
            return

        if self.state not in self.MOTION_STATES:
            self._fail(f"Unknown controller state: {self.state}")
            return

        target = self.targets[self.state]
        if self.state in {"lift_new", "transfer_new"}:
            _, transit_battery_orientation = (
                self.new_battery.get_world_pose()
            )
            _, transit_battery_angle = limited_upright_correction(
                transit_battery_orientation,
                0.0,
            )
            in_clamp_recovery = bool(
                self.state == "lift_new"
                and self.steps_in_state
                <= NEW_BATTERY_TRANSIT_RECOVERY_STEPS
            )
            if not in_clamp_recovery:
                self.max_new_battery_transit_angle_rad = max(
                    self.max_new_battery_transit_angle_rad,
                    transit_battery_angle,
                )
            transit_angle_limit = (
                NEW_BATTERY_TRANSIT_RECOVERY_MAX_ANGLE_RAD
                if in_clamp_recovery
                else NEW_BATTERY_TRANSIT_MAX_ANGLE_RAD
            )
            if transit_battery_angle > transit_angle_limit:
                self._fail(
                    "New-battery safe transit attitude exceeded its bounded "
                    "post-clamp recovery limit: "
                    f"state={self.state}, "
                    f"angle={np.rad2deg(transit_battery_angle):.2f} deg, "
                    f"limit={np.rad2deg(transit_angle_limit):.2f} deg"
                )
                return
        held_motion_states = {
            "lift_old",
            "transfer_old",
            "descend_recycle",
            "clear_old_recycle_safe",
            "lift_new",
            "transfer_new",
            "descend_bay",
        }
        target_orientation = self.target_orientations.get(self.state)
        if target_orientation is None:
            target_orientation = (
                self.grasp_flange_orientation
                if self.state in held_motion_states and self.grasp_flange_orientation is not None
                else TOOL_DOWN_ORIENTATION
            )
        collision_audited_route_motion = bool(
            ARGS.enable_wrist_empty_bay_route_observation
            and self.state
            in {
                "clear_old_recycle_safe",
                "observe_empty_bay_route",
                "depart_empty_bay_safe",
                "approach_new",
            }
        )
        convergence_target_orientation = target_orientation
        if collision_audited_route_motion:
            _, flange_orientation = get_world_pose(
                END_EFFECTOR_PRIM_PATH
            )
            target_orientation, _ = limited_orientation_step(
                flange_orientation,
                convergence_target_orientation,
                np.deg2rad(0.5),
            )
        if self.state in {"lift_new", "transfer_new"}:
            # Keep the carried battery level continuously instead of allowing
            # attitude error to accumulate for a large correction at the bay.
            flange_position, flange_orientation = get_world_pose(
                END_EFFECTOR_PRIM_PATH
            )
            upright_delta, _ = limited_upright_correction(
                transit_battery_orientation,
                0.50 * BATTERY_YAW_MAX_STEP,
            )
            target_orientation = quaternion_multiply(
                upright_delta,
                flange_orientation,
            )
            convergence_target_orientation = target_orientation

        # These two states deliberately render several accepted frames at the
        # endpoint.  Once the measured pose is inside the same convergence
        # gate used below, latch the measured articulation pose and command
        # zero velocity during the review window.  This is the simulated
        # equivalent of a position-servo hold; it prevents sub-pixel link and
        # pack motion from feeding the renderer's temporal history.
        if self.state in {"transfer_old", "observe_empty_bay_route"}:
            hold_position, hold_rotation = self.ik.compute_end_effector_pose(
                position_only=self.state != "observe_empty_bay_route"
            )
            hold_position_error = float(
                np.linalg.norm(hold_position - target)
            )
            hold_orientation_error_deg = 0.0
            if self.state == "observe_empty_bay_route":
                hold_target_rotation = quats_to_rot_matrices(
                    convergence_target_orientation
                )
                hold_relative_rotation = (
                    np.asarray(hold_rotation).T @ hold_target_rotation
                )
                hold_orientation_error_deg = float(
                    np.rad2deg(
                        np.arccos(
                            np.clip(
                                (np.trace(hold_relative_rotation) - 1.0) / 2.0,
                                -1.0,
                                1.0,
                            )
                        )
                    )
                )
            hold_pose_converged = bool(
                hold_position_error <= 0.004
                and (
                    self.state != "observe_empty_bay_route"
                    or hold_orientation_error_deg <= 1.0
                )
            )
            if hold_pose_converged:
                flange_position, _ = get_world_pose(END_EFFECTOR_PRIM_PATH)
                battery_position, _ = self.old_battery.get_world_pose()
                current_joints = np.asarray(
                    self.robot.get_joint_positions(), dtype=float
                )
                if self.render_hold_state != self.state:
                    self.render_hold_state = self.state
                    self.render_hold_frames = 0
                    self.render_hold_flange_anchor = flange_position.copy()
                    self.render_hold_battery_anchor = battery_position.copy()
                    self.render_hold_joint_anchor = current_joints.copy()
                    self.render_hold_visual_aperture_anchor = float(
                        self.gripper.visual_aperture
                    )
                    self.render_hold_last_flange = flange_position.copy()
                    self.render_hold_last_battery = battery_position.copy()
                    self.render_hold_last_joints = current_joints.copy()
                    self.robot.set_joint_velocities(
                        np.zeros(self.robot.num_dof, dtype=float)
                    )
                    self.robot.set_joint_positions(current_joints.copy())
                    self.controller.apply_action(
                        ArticulationAction(
                            joint_positions=current_joints.copy()
                        )
                    )
                    world = World.instance()
                    if world is None:
                        raise RuntimeError(
                            "World singleton is unavailable for stationary render hold"
                        )
                    world.pause()
                    self.render_hold_world_paused = True
                    self.stable_steps = 0
                    return

                # Physics is paused for this short review/camera window, so
                # every rendered frame uses the exact same USD transforms.
                # The controller still counts and validates frames below; it
                # resumes physics before advancing to the next motion state.

                flange_frame_delta = float(
                    np.linalg.norm(
                        flange_position - self.render_hold_last_flange
                    )
                )
                battery_frame_delta = float(
                    np.linalg.norm(
                        battery_position - self.render_hold_last_battery
                    )
                )
                battery_frame_delta_xyz = (
                    battery_position - self.render_hold_last_battery
                )
                joint_frame_delta = float(
                    np.max(
                        np.abs(current_joints - self.render_hold_last_joints)
                    )
                )
                self.render_hold_last_flange = flange_position.copy()
                self.render_hold_last_battery = battery_position.copy()
                self.render_hold_last_joints = current_joints.copy()
                render_frame_stationary = bool(
                    flange_frame_delta <= 0.000020
                    and joint_frame_delta <= 0.000050
                    and (
                        self.state == "observe_empty_bay_route"
                        or battery_frame_delta <= 0.000030
                    )
                )
                if not render_frame_stationary:
                    if self.steps_in_state % 300 == 0:
                        print(
                            "  stationary render gate waiting: "
                            f"state={self.state}, "
                            f"flange_frame={flange_frame_delta * 1000.0:.4f} mm, "
                            f"battery_frame={battery_frame_delta * 1000.0:.4f} mm, "
                            "battery_frame_xyz="
                            f"{np.round(battery_frame_delta_xyz * 1000.0, 4)} mm, "
                            "battery_velocity_xyz="
                            f"{np.round(self.old_battery.get_linear_velocity() * 1000.0, 3)} mm/s, "
                            f"joint_frame={joint_frame_delta * 1000.0:.4f} mrad"
                        )
                    # Do not expose deceleration or solver settling frames to
                    # the visual/temporal gate.  Reset the accepted window and
                    # measure its span from the new stationary candidate.
                    self.stable_steps = 0
                    self.render_hold_frames = 0
                    self.render_hold_flange_anchor = flange_position.copy()
                    self.render_hold_battery_anchor = battery_position.copy()
                    self.render_hold_joint_anchor = current_joints.copy()
                    self.render_hold_visual_aperture_anchor = float(
                        self.gripper.visual_aperture
                    )
                    self.render_hold_max_flange_delta = 0.0
                    self.render_hold_max_battery_delta = 0.0
                    self.render_hold_max_joint_delta = 0.0
                    self.render_hold_max_visual_aperture_delta = 0.0
                    return

                self.render_hold_frames += 1
                self.render_hold_max_flange_delta = max(
                    self.render_hold_max_flange_delta,
                    float(
                        np.linalg.norm(
                            flange_position - self.render_hold_flange_anchor
                        )
                    ),
                )
                self.render_hold_max_battery_delta = max(
                    self.render_hold_max_battery_delta,
                    float(
                        np.linalg.norm(
                            battery_position - self.render_hold_battery_anchor
                        )
                    ),
                )
                self.render_hold_max_joint_delta = max(
                    self.render_hold_max_joint_delta,
                    float(
                        np.max(
                            np.abs(current_joints - self.render_hold_joint_anchor)
                        )
                    ),
                )
                self.render_hold_max_visual_aperture_delta = max(
                    self.render_hold_max_visual_aperture_delta,
                    abs(
                        float(self.gripper.visual_aperture)
                        - self.render_hold_visual_aperture_anchor
                    ),
                )
                self.stable_steps += 1
                required_hold_steps = max(
                    RENDER_REVIEW_STABLE_STEPS,
                    (
                        WRIST_EMPTY_BAY_ROUTE_STABLE_STEPS
                        if self.state == "observe_empty_bay_route"
                        else REQUIRED_STABLE_STEPS
                    ),
                )
                if self.stable_steps >= required_hold_steps:
                    print(
                        "  reached target under zero-command render hold; "
                        f"position error={hold_position_error * 1000.0:.2f} mm"
                    )
                    self._advance()
                return
            self.stable_steps = 0
        command_target = target
        if (
            self.state in {"lift_new", "transfer_new"}
            or collision_audited_route_motion
        ):
            # Follow the shortest task-space segment from the current pose.
            # Solving the distant endpoint and clipping joints independently
            # can select a different redundant-arm branch and produce visible
            # loops even though the endpoint is correct.
            current_cartesian_position, _ = (
                self.ik.compute_end_effector_pose(position_only=True)
            )
            remaining = target - current_cartesian_position
            remaining_norm = float(np.linalg.norm(remaining))
            # Short acceleration ramp avoids a clamp-load impulse; the
            # 1.25 mm steady step is 75 mm/s at the 60 Hz physics rate.
            cartesian_step = min(
                0.00125,
                0.00010 * max(1, self.steps_in_state),
            )
            if remaining_norm > cartesian_step:
                command_target = (
                    current_cartesian_position
                    + cartesian_step * remaining / remaining_norm
                )
        action, success = self.ik.compute_inverse_kinematics(
            target_position=command_target,
            target_orientation=target_orientation,
            position_tolerance=(
                0.0005
                if self.state in {"lift_new", "transfer_new"}
                or collision_audited_route_motion
                else POSITION_TOLERANCE / 2.0
            ),
            orientation_tolerance=(
                0.002
                if self.state in {"lift_new", "transfer_new"}
                or collision_audited_route_motion
                else 0.05
            ),
        )
        if not success:
            self.ik_failures += 1
            if self.ik_failures > 120:
                self._fail(f"Numerical IK repeatedly failed in state '{self.state}'")
            return

        if action.joint_positions is None or not np.all(np.isfinite(action.joint_positions)):
            self._fail(f"Numerical IK returned a non-finite action in state '{self.state}'")
            return

        self.ik_failures = 0
        current_joints = self.robot.get_joint_positions()
        if collision_audited_route_motion:
            joint_step_limit = 0.008
        elif (
            ARGS.enable_wrist_empty_bay_route_observation
            and self.state == "observe_empty_bay_route"
        ):
            # Keep the empty-bay viewing turn smooth enough that thin inner-jaw
            # edges remain temporally stable in the viewport.  The observation
            # is not allowed to start until the tighter final-pose gate below.
            joint_step_limit = 0.004
        elif self.state == "transfer_new":
            # The local Cartesian target keeps the redundant arm on one branch
            # and bounds acceleration without slowing the transfer to the
            # previous endpoint-clipped crawl.
            joint_step_limit = 0.004
        elif self.state == "lift_new":
            joint_step_limit = 0.004
        elif self.state == "transfer_old":
            joint_step_limit = 0.0025
        else:
            joint_step_limit = 0.0015 if self.state in held_motion_states else 0.012
        action.joint_positions = current_joints + np.clip(
            action.joint_positions - current_joints, -joint_step_limit, joint_step_limit
        )
        self.controller.apply_action(action)

        route_orientation_constrained = bool(
            self.state == "observe_empty_bay_route"
            or collision_audited_route_motion
            or self.state in {"lift_new", "transfer_new"}
        )
        current_position, current_rotation = self.ik.compute_end_effector_pose(
            position_only=not route_orientation_constrained
        )
        error = float(np.linalg.norm(current_position - target))
        orientation_error_deg = 0.0
        if route_orientation_constrained:
            target_rotation = quats_to_rot_matrices(
                convergence_target_orientation
            )
            relative_rotation = np.asarray(current_rotation).T @ target_rotation
            orientation_error_deg = float(
                np.rad2deg(
                    np.arccos(
                        np.clip(
                            (np.trace(relative_rotation) - 1.0) / 2.0,
                            -1.0,
                            1.0,
                        )
                    )
                )
            )
        motion_tolerance = (
            0.004
            if self.state in {"transfer_old", "observe_empty_bay_route"}
            else (
                0.012
                if self.state in held_motion_states
                else POSITION_TOLERANCE
            )
        )
        pose_converged = bool(
            error <= motion_tolerance
            and (
                not route_orientation_constrained
                or orientation_error_deg
                <= (
                    1.0
                    if self.state in {"lift_new", "transfer_new"}
                    or collision_audited_route_motion
                    else 1.0
                )
            )
        )
        self.stable_steps = self.stable_steps + 1 if pose_converged else 0
        if self.steps_in_state % 300 == 0:
            orientation_status = (
                f", orientation_error={orientation_error_deg:.2f} deg"
                if route_orientation_constrained
                else ""
            )
            print(
                f"  {self.state} motion progress: flange_error={error * 1000.0:.2f} mm, "
                f"tolerance={motion_tolerance * 1000.0:.1f} mm"
                f"{orientation_status}"
            )
        required_stable_steps = (
            WRIST_EMPTY_BAY_ROUTE_STABLE_STEPS
            if self.state == "observe_empty_bay_route"
            else REQUIRED_STABLE_STEPS
        )
        if self.stable_steps >= required_stable_steps:
            print(f"  reached target; position error={error * 1000.0:.2f} mm")
            if self.state == "approach_old":
                self.gripper.max_mount_error = 0.0
                self.gripper.max_mount_error_state = "not_observed"
                self.gripper.max_base_mount_error = 0.0
            if self.state in {"lift_old", "lift_new"}:
                battery_position, _ = self._active_battery().get_world_pose()
                if battery_position[2] < 0.10:
                    self._fail(
                        "Physical grasp failed: battery did not rise above 100 mm "
                        f"(z={battery_position[2]:.4f} m)"
                    )
                    return
                print(f"  physical grasp verified; battery z={battery_position[2]:.3f} m")
            self._advance()


def build_world() -> tuple[
    World,
    Robot,
    PhysicalRobotiq2F85Gripper,
    EyeInHandRgbdRig,
    FixedBayRgbdProbe | None,
    DynamicCuboid,
    DynamicCuboid,
    RigidContactView,
    RigidContactView,
    RigidContactView,
    RigidContactView,
    RigidContactView,
    RigidContactView,
    RigidContactView,
    RigidContactView,
]:
    assets_root = get_assets_root_path()
    if not assets_root:
        raise RuntimeError("Isaac Sim assets root is unavailable")
    validate_static_workcell_layout()
    old_initial_position = (
        ACTUAL_BATTERY_BAY_POSITION
        + xy_perturbation_mm(ARGS.old_battery_xy_mm)
    )
    new_initial_position = NEW_BATTERY_POSITION + xy_perturbation_mm(ARGS.new_battery_xy_mm)
    old_initial_orientation = yaw_orientation(ARGS.old_battery_yaw_deg)
    new_initial_orientation = yaw_orientation(ARGS.new_battery_yaw_deg)

    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
    world.scene.add_default_ground_plane()
    add_demo_lighting()
    base_contact_material = PhysicsMaterial(
        prim_path="/World/BatteryBayCompliantBaseMaterial",
        name="battery_bay_compliant_base_material",
        static_friction=2.0 * ARGS.friction_scale,
        dynamic_friction=1.5 * ARGS.friction_scale,
        restitution=0.0,
    )
    base_material_prim = get_current_stage().GetPrimAtPath(
        "/World/BatteryBayCompliantBaseMaterial"
    )
    base_material_api = PhysxSchema.PhysxMaterialAPI.Apply(base_material_prim)
    base_material_api.CreateCompliantContactStiffnessAttr().Set(
        BAY_BASE_CONTACT_STIFFNESS
    )
    base_material_api.CreateCompliantContactDampingAttr().Set(
        BAY_BASE_CONTACT_DAMPING
    )
    base_material_api.CreateCompliantContactAccelerationSpringAttr().Set(False)
    carrier_collision_paths = add_anafi_horizontal_guides(world, base_contact_material)
    set_battery_bay_collisions(True)
    high_friction_material = PhysicsMaterial(
        prim_path="/World/HighFrictionMaterial",
        name="high_friction_material",
        static_friction=2.0 * ARGS.friction_scale,
        dynamic_friction=1.5 * ARGS.friction_scale,
        restitution=0.0,
    )
    battery_shell_material = PhysicsMaterial(
        prim_path="/World/BatteryShellMaterial",
        name="battery_shell_material",
        static_friction=BATTERY_SHELL_STATIC_FRICTION * ARGS.friction_scale,
        dynamic_friction=BATTERY_SHELL_DYNAMIC_FRICTION * ARGS.friction_scale,
        restitution=0.0,
    )
    fingertip_rubber_material = PhysicsMaterial(
        prim_path="/World/FingertipRubberMaterial",
        name="fingertip_rubber_material",
        static_friction=ROBOTIQ_PAD_STATIC_FRICTION * ARGS.friction_scale,
        dynamic_friction=ROBOTIQ_PAD_DYNAMIC_FRICTION * ARGS.friction_scale,
        restitution=0.0,
    )
    for material_path in ("/World/BatteryShellMaterial", "/World/FingertipRubberMaterial"):
        material_prim = get_current_stage().GetPrimAtPath(material_path)
        PhysxSchema.PhysxMaterialAPI.Apply(
            material_prim
        ).CreateFrictionCombineModeAttr().Set("average")

    robot_asset = assets_root + "/Isaac/Robots/Flexiv/Rizon4/flexiv_rizon4.usd"
    add_reference_to_stage(robot_asset, ROBOT_PRIM_PATH)
    # The imported USD supplies the visible linkage.  The dynamic cuboids are
    # co-located rubber contact pads with explicit friction and force limits.
    robot = world.scene.add(Robot(prim_path=ROBOT_PRIM_PATH, name=ROBOT_NAME))
    robot.set_joints_default_state(
        positions=np.array([0.0, -0.5, 0.0002, 0.5, 0.0, 0.0, 0.0])
    )

    old_battery = add_physical_anafi_battery(
        world,
        battery_path="/World/OldBattery",
        name="old_battery",
        position=old_initial_position,
        orientation=old_initial_orientation,
        mass=ARGS.battery_mass,
        physics_material=battery_shell_material,
    )
    new_battery = add_physical_anafi_battery(
        world,
        battery_path="/World/NewBattery",
        name="new_battery",
        position=new_initial_position,
        orientation=new_initial_orientation,
        mass=ARGS.battery_mass,
        physics_material=battery_shell_material,
    )
    bay_contact_view = RigidContactView(
        prim_paths_expr="/World/NewBattery",
        filter_paths_expr=[
            BAY_BASE_PATH,
            LEFT_FINGER_PATH,
            RIGHT_FINGER_PATH,
            *BAY_CONTACT_PATHS,
        ],
        name="battery_bay_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=64,
    )
    old_bay_contact_view = RigidContactView(
        prim_paths_expr="/World/OldBattery",
        filter_paths_expr=[
            BAY_BASE_PATH,
            LEFT_FINGER_PATH,
            RIGHT_FINGER_PATH,
            *BAY_CONTACT_PATHS,
        ],
        name="old_battery_bay_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=64,
    )
    gripper_bay_contact_view = RigidContactView(
        prim_paths_expr="/World/PhysicalGripper/.*Finger",
        filter_paths_expr=[
            BAY_BASE_PATH,
            *BAY_CONTACT_PATHS,
        ],
        name="gripper_bay_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=128,
    )
    world.scene.add(FixedCuboid(
        prim_path="/World/RecycleTray",
        name="recycle_tray",
        position=np.array(
            [RECYCLE_POSITION[0], RECYCLE_POSITION[1], 0.5 * RECYCLE_TRAY_TOP_Z]
        ),
        size=1.0,
        scale=RECYCLE_TRAY_SIZE,
        color=np.array([0.1, 0.8, 0.2]),
        physics_material=high_friction_material,
    ))
    world.scene.add(FixedCuboid(
        prim_path="/World/NewBatteryStand",
        name="new_battery_stand",
        position=np.array(
            [
                NEW_BATTERY_POSITION[0],
                NEW_BATTERY_POSITION[1],
                0.5 * NEW_BATTERY_STAND_TOP_Z,
            ]
        ),
        size=1.0,
        scale=NEW_BATTERY_STAND_SIZE,
        color=np.array([0.12, 0.32, 0.72]),
        physics_material=high_friction_material,
    ))
    flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
    flange_rotation = quats_to_rot_matrices(flange_orientation)
    palm_position = flange_position + flange_rotation @ np.array([0.0, 0.0, GRIPPER_PALM_LOCAL_Z])
    tool_center = flange_position + flange_rotation @ np.array([0.0, 0.0, FLANGE_TO_GRIP_POINT_OFFSET])
    open_center_offset = GRIPPER_OPEN_APERTURE / 2.0 + FINGER_THICKNESS / 2.0
    lateral = flange_rotation @ np.array([0.0, open_center_offset, 0.0])

    left_finger = world.scene.add(
        DynamicCuboid(
            prim_path=LEFT_FINGER_PATH,
            name="physical_left_finger",
            position=tool_center + lateral,
            orientation=flange_orientation,
            size=1.0,
            scale=np.array([FINGER_WIDTH, FINGER_THICKNESS, FINGER_LENGTH]),
            visible=False,
            mass=0.20,
            physics_material=fingertip_rubber_material,
        )
    )
    right_finger = world.scene.add(
        DynamicCuboid(
            prim_path=RIGHT_FINGER_PATH,
            name="physical_right_finger",
            position=tool_center - lateral,
            orientation=flange_orientation,
            size=1.0,
            scale=np.array([FINGER_WIDTH, FINGER_THICKNESS, FINGER_LENGTH]),
            visible=False,
            mass=0.20,
            physics_material=fingertip_rubber_material,
        )
    )
    stem = add_visual_cylinder(
        prim_path=GRIPPER_STEM_PATH,
        local_translation=np.array([0.0, 0.0, GRIPPER_STEM_LOCAL_Z]),
        radius=0.026,
        height=GRIPPER_STEM_HEIGHT,
        color=np.array([0.16, 0.16, 0.18]),
    )
    add_visual_cylinder(
        prim_path=GRIPPER_MOUNT_PLATE_PATH,
        local_translation=np.array([0.0, 0.0, GRIPPER_MOUNT_LOCAL_Z]),
        radius=0.044,
        height=GRIPPER_MOUNT_HEIGHT,
        color=np.array([0.08, 0.08, 0.10]),
    )
    flange_gap = GRIPPER_MOUNT_LOCAL_Z - 0.5 * GRIPPER_MOUNT_HEIGHT
    stem_overlap = (
        GRIPPER_MOUNT_LOCAL_Z
        + 0.5 * GRIPPER_MOUNT_HEIGHT
        - (GRIPPER_STEM_LOCAL_Z - 0.5 * GRIPPER_STEM_HEIGHT)
    )
    print(
        "Gripper visual mount continuity: "
        f"flange_gap={flange_gap * 1000.0:.1f} mm, "
        f"plate_stem_overlap={stem_overlap * 1000.0:.1f} mm"
    )
    add_robotiq_visual_model()
    eye_in_hand_camera = add_eye_in_hand_rgbd_camera()
    fixed_bay_camera = add_fixed_bay_rgbd_probe()
    stage = get_current_stage()
    palm_body_prim = UsdGeom.Xform.Define(stage, GRIPPER_PALM_BODY_PATH).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(palm_body_prim)
    UsdPhysics.MassAPI.Apply(palm_body_prim).CreateMassAttr(0.50)
    palm_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(palm_body_prim)
    palm_physx.CreateSolverPositionIterationCountAttr(128)
    palm_physx.CreateSolverVelocityIterationCountAttr(16)
    PhysxSchema.PhysxContactReportAPI.Apply(palm_body_prim).CreateThresholdAttr(0.0)
    palm = SingleXFormPrim(GRIPPER_PALM_BODY_PATH)
    palm.set_world_pose(palm_position, flange_orientation)
    fixed_joint = UsdPhysics.FixedJoint.Define(stage, GRIPPER_FIXED_JOINT_PATH)
    fixed_joint.GetBody0Rel().SetTargets([Sdf.Path(END_EFFECTOR_PRIM_PATH)])
    fixed_joint.GetBody1Rel().SetTargets([Sdf.Path(GRIPPER_PALM_BODY_PATH)])
    fixed_joint.GetLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, GRIPPER_PALM_LOCAL_Z))
    fixed_joint.GetLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    fixed_joint.GetExcludeFromArticulationAttr().Set(True)

    drives = []
    for path, finger_path, lower, upper, target in (
        (LEFT_SLIDE_PATH, LEFT_FINGER_PATH, 0.021, 0.051, open_center_offset),
        (RIGHT_SLIDE_PATH, RIGHT_FINGER_PATH, -0.051, -0.021, -open_center_offset),
    ):
        joint = UsdPhysics.PrismaticJoint.Define(stage, path)
        joint.GetBody0Rel().SetTargets([Sdf.Path(GRIPPER_PALM_BODY_PATH)])
        joint.GetBody1Rel().SetTargets([Sdf.Path(finger_path)])
        joint.GetAxisAttr().Set(UsdPhysics.Tokens.y)
        joint.GetLowerLimitAttr().Set(lower)
        joint.GetUpperLimitAttr().Set(upper)
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, GRIPPER_SLIDE_LOCAL_Z))
        joint.GetLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.GetExcludeFromArticulationAttr().Set(True)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        drive.GetTypeAttr().Set("force")
        drive.GetStiffnessAttr().Set(
            0.5 * ROBOTIQ_2F85_DEFAULT_FORCE / ROBOTIQ_PAD_DESIGN_COMPRESSION
        )
        drive.GetDampingAttr().Set(200.0)
        drive.GetMaxForceAttr().Set(0.5 * ROBOTIQ_2F85_DEFAULT_FORCE)
        drive.GetTargetPositionAttr().Set(target)
        drives.append(drive)
    gripper = PhysicalRobotiq2F85Gripper(left_finger, right_finger, stem, palm, drives[0], drives[1])
    set_prim_visible(LEFT_FINGER_PATH, False)
    set_prim_visible(RIGHT_FINGER_PATH, False)
    print(
        "Robotiq 2F-85 friction-contact model configured: "
        f"max_width={ROBOTIQ_2F85_MAX_WIDTH * 1000.0:.1f} mm, "
        f"no_load_close_target={GRIPPER_CLOSED_APERTURE * 1000.0:.1f} mm, "
        f"battery_contact_width={BATTERY_SIZE[1] * 1000.0:.1f} mm, "
        f"pad_size={np.round(np.array([FINGER_WIDTH, FINGER_THICKNESS, FINGER_LENGTH]) * 1000.0, 1)} mm, "
        f"shell_mu={BATTERY_SHELL_STATIC_FRICTION:.2f}/{BATTERY_SHELL_DYNAMIC_FRICTION:.2f}, "
        f"rubber_mu={ROBOTIQ_PAD_STATIC_FRICTION:.2f}/{ROBOTIQ_PAD_DYNAMIC_FRICTION:.2f}, "
        f"combine=average, total_clamp_force_limit={ROBOTIQ_2F85_DEFAULT_FORCE:.0f} N, "
        "visible/collision contact planes=coincident"
    )
    for battery_path in ("/World/OldBattery", "/World/NewBattery"):
        battery_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(get_current_stage().GetPrimAtPath(battery_path))
        battery_physx.CreateAngularDampingAttr(10.0)
        battery_physx.CreateLinearDampingAttr(0.5)
        battery_physx.CreateSolverPositionIterationCountAttr(128)
        battery_physx.CreateSolverVelocityIterationCountAttr(16)
    for finger_path in (LEFT_FINGER_PATH, RIGHT_FINGER_PATH):
        finger_prim = get_current_stage().GetPrimAtPath(finger_path)
        finger_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(finger_prim)
        finger_physx.CreateSolverPositionIterationCountAttr(128)
        finger_physx.CreateSolverVelocityIterationCountAttr(16)
        PhysxSchema.PhysxContactReportAPI.Apply(finger_prim).CreateThresholdAttr(0.0)
    battery_carrier_contact_view = RigidContactView(
        prim_paths_expr="/World/*Battery",
        filter_paths_expr=carrier_collision_paths,
        name="battery_carrier_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=256,
    )
    gripper_carrier_contact_view = RigidContactView(
        prim_paths_expr="/World/PhysicalGripper/.*",
        filter_paths_expr=carrier_collision_paths,
        name="gripper_carrier_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=256,
    )
    robot_carrier_contact_view = RigidContactView(
        prim_paths_expr="/World/Rizon4/.*",
        filter_paths_expr=carrier_collision_paths,
        name="robot_carrier_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=512,
    )
    workcell_platform_paths = [
        "/World/AnafiServicePlatform",
        "/World/RecycleTray",
        "/World/NewBatteryStand",
    ]
    gripper_workcell_contact_view = RigidContactView(
        prim_paths_expr="/World/PhysicalGripper/.*",
        filter_paths_expr=workcell_platform_paths,
        name="gripper_workcell_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=128,
    )
    robot_workcell_contact_view = RigidContactView(
        prim_paths_expr="/World/Rizon4/.*",
        filter_paths_expr=workcell_platform_paths,
        name="robot_workcell_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=256,
    )
    world.reset()
    bay_contact_view.initialize()
    old_bay_contact_view.initialize()
    gripper_bay_contact_view.initialize()
    battery_carrier_contact_view.initialize()
    gripper_carrier_contact_view.initialize()
    robot_carrier_contact_view.initialize()
    gripper_workcell_contact_view.initialize()
    robot_workcell_contact_view.initialize()
    contact_audit_shape_counts = {
        "battery": int(battery_carrier_contact_view.num_shapes),
        "gripper": int(gripper_carrier_contact_view.num_shapes),
        "robot": int(robot_carrier_contact_view.num_shapes),
        "gripper_workcell": int(gripper_workcell_contact_view.num_shapes),
        "robot_workcell": int(robot_workcell_contact_view.num_shapes),
    }
    contact_audit_filter_counts = {
        "battery": int(battery_carrier_contact_view.num_filters),
        "gripper": int(gripper_carrier_contact_view.num_filters),
        "robot": int(robot_carrier_contact_view.num_filters),
        "gripper_workcell": int(gripper_workcell_contact_view.num_filters),
        "robot_workcell": int(robot_workcell_contact_view.num_filters),
    }
    if (
        min(contact_audit_shape_counts.values()) <= 0
        or min(contact_audit_filter_counts.values()) <= 0
    ):
        raise RuntimeError(
            "ANAFI collision audit contact view resolved no rigid shapes or "
            f"filters: shapes={contact_audit_shape_counts}, "
            f"filters={contact_audit_filter_counts}"
        )
    print(
        "ANAFI_COLLISION_AUDIT_VIEWS: PASS "
        f"shapes={contact_audit_shape_counts} "
        f"filters={contact_audit_filter_counts}"
    )
    eye_in_hand_camera.initialize()
    if fixed_bay_camera is not None:
        fixed_bay_camera.initialize()
    gripper.set_collisions_enabled(False)
    if not ARGS.headless:
        set_camera_view(
            eye=np.array([1.08, 0.72, 0.72]),
            target=np.array([0.47, -0.08, 0.30]),
            camera_prim_path="/OmniverseKit_Persp",
        )
    return (
        world,
        robot,
        gripper,
        eye_in_hand_camera,
        fixed_bay_camera,
        old_battery,
        new_battery,
        old_bay_contact_view,
        bay_contact_view,
        gripper_bay_contact_view,
        battery_carrier_contact_view,
        gripper_carrier_contact_view,
        robot_carrier_contact_view,
        gripper_workcell_contact_view,
        robot_workcell_contact_view,
    )


def main() -> int:
    try:
        print_regression_configuration()
        (
            world,
            robot,
            gripper,
            eye_in_hand_camera,
            fixed_bay_camera,
            old_battery,
            new_battery,
            old_bay_contact_view,
            bay_contact_view,
            gripper_bay_contact_view,
            battery_carrier_contact_view,
            gripper_carrier_contact_view,
            robot_carrier_contact_view,
            gripper_workcell_contact_view,
            robot_workcell_contact_view,
        ) = build_world()
        controller = BatterySwapController(
            robot,
            gripper,
            old_battery,
            new_battery,
            old_bay_contact_view,
            bay_contact_view,
            gripper_bay_contact_view,
            battery_carrier_contact_view,
            gripper_carrier_contact_view,
            robot_carrier_contact_view,
            gripper_workcell_contact_view,
            robot_workcell_contact_view,
        )
        wrist_old_multiview_result: dict[str, object] | None = None
        wrist_old_multiview_overlays: dict[str, Image.Image] = {}

        for _ in range(ARGS.max_steps):
            if not simulation_app.is_running():
                break
            state_before_step = controller.state
            gripper.sync_to_flange(state_before_step)
            eye_in_hand_camera.update_platform_clearance(state_before_step)
            if fixed_bay_camera is not None:
                fixed_bay_camera.update_dynamic_clearance(
                    state_before_step
                )
            camera_audit_state = (
                eye_in_hand_camera.audit_requested
                and state_before_step in EYE_IN_HAND_AUDIT_STATES
            )
            extraction_visual_stream = (
                eye_in_hand_camera.shadow_runtime_requested
                and state_before_step == "extract_old"
                and len(eye_in_hand_camera.shadow_runtime_records) < 24
            )
            wrist_empty_bay_route_stream = bool(
                ARGS.capture_wrist_empty_bay_route_stream
                and state_before_step in WRIST_EMPTY_BAY_ROUTE_STATES
            )
            wrist_empty_bay_observation_render = bool(
                ARGS.enable_wrist_empty_bay_route_observation
                and state_before_step == "observe_empty_bay_route"
            )
            fixed_bay_probe_render = bool(
                fixed_bay_camera is not None
                and (
                    fixed_bay_camera.record is None
                    or (
                        fixed_bay_camera.runtime_requested
                        and len(fixed_bay_camera.runtime_records)
                        < FIXED_BAY_RUNTIME_EXPECTED_FRAMES
                    )
                )
                and state_before_step
                in {"descend_recycle", "open_old"}
            )
            # Rendering replaces no physics steps: the normal 60 Hz step is
            # simply rendered while an audit pose is converging.  This warms
            # both RGB and depth annotators without changing controller timing.
            world.step(
                render=(
                    not ARGS.headless
                    or camera_audit_state
                    or extraction_visual_stream
                    or wrist_empty_bay_route_stream
                    or wrist_empty_bay_observation_render
                    or fixed_bay_probe_render
                )
            )
            if ARGS.step_delay > 0.0:
                time.sleep(ARGS.step_delay)
            approach_stream_record_count = sum(
                label.startswith("old_battery_approach_stream_")
                for label in eye_in_hand_camera.records
            )
            if (
                ARGS.capture_wrist_old_approach_stream
                and eye_in_hand_camera.audit_requested
                and state_before_step == "approach_old"
                and controller.steps_in_state
                >= WRIST_OLD_APPROACH_STREAM_START_STEP
                and controller.steps_in_state
                % WRIST_OLD_APPROACH_STREAM_INTERVAL_STEPS
                == 0
                and approach_stream_record_count
                < WRIST_OLD_APPROACH_STREAM_MAX_FRAMES
            ):
                old_position, _ = old_battery.get_world_pose()
                eye_in_hand_camera.capture(
                    (
                        "old_battery_approach_stream_"
                        f"{controller.steps_in_state:04d}"
                    ),
                    {"old_battery_center": old_position},
                )
            if wrist_empty_bay_route_stream:
                (
                    route_start_step,
                    route_interval_steps,
                    route_max_frames,
                ) = WRIST_EMPTY_BAY_ROUTE_STATES[state_before_step]
                route_prefix = f"empty_bay_route_{state_before_step}_"
                route_record_count = sum(
                    label.startswith(route_prefix)
                    for label in eye_in_hand_camera.records
                )
                if (
                    controller.steps_in_state >= route_start_step
                    and controller.steps_in_state
                    % route_interval_steps
                    == 0
                    and route_record_count < route_max_frames
                ):
                    mouth_center = np.array(
                        [
                            BATTERY_BAY_GUIDE_ENTRY_X,
                            ACTUAL_BATTERY_BAY_POSITION[1],
                            ACTUAL_BATTERY_BAY_POSITION[2],
                        ]
                    )
                    mouth_half_y = (
                        BATTERY_SIZE[1] / 2.0 + BATTERY_BAY_CLEARANCE
                    )
                    mouth_half_z = (
                        BATTERY_SIZE[2] / 2.0 + BATTERY_BAY_CLEARANCE
                    )
                    eye_in_hand_camera.capture(
                        f"{route_prefix}{controller.steps_in_state:04d}",
                        {
                            "bay_mouth_center": mouth_center,
                            "bay_mouth_y_minus_z_minus": mouth_center
                            + np.array(
                                [0.0, -mouth_half_y, -mouth_half_z]
                            ),
                            "bay_mouth_y_minus_z_plus": mouth_center
                            + np.array(
                                [0.0, -mouth_half_y, mouth_half_z]
                            ),
                            "bay_mouth_y_plus_z_minus": mouth_center
                            + np.array(
                                [0.0, mouth_half_y, -mouth_half_z]
                            ),
                            "bay_mouth_y_plus_z_plus": mouth_center
                            + np.array(
                                [0.0, mouth_half_y, mouth_half_z]
                            ),
                        },
                    )
            if (
                wrist_empty_bay_observation_render
                and controller.stable_steps
                == WRIST_EMPTY_BAY_ROUTE_STABLE_STEPS - 1
                and WRIST_EMPTY_BAY_OBSERVATION_LABEL
                not in eye_in_hand_camera.records
            ):
                mouth_center = np.array(
                    [
                        BATTERY_BAY_GUIDE_ENTRY_X,
                        ACTUAL_BATTERY_BAY_POSITION[1],
                        ACTUAL_BATTERY_BAY_POSITION[2],
                    ]
                )
                mouth_half_y = BATTERY_SIZE[1] / 2.0 + BATTERY_BAY_CLEARANCE
                mouth_half_z = BATTERY_SIZE[2] / 2.0 + BATTERY_BAY_CLEARANCE
                eye_in_hand_camera.capture(
                    WRIST_EMPTY_BAY_OBSERVATION_LABEL,
                    {
                        "bay_mouth_center": mouth_center,
                        "bay_mouth_y_minus_z_minus": mouth_center
                        + np.array([0.0, -mouth_half_y, -mouth_half_z]),
                        "bay_mouth_y_minus_z_plus": mouth_center
                        + np.array([0.0, -mouth_half_y, mouth_half_z]),
                        "bay_mouth_y_plus_z_minus": mouth_center
                        + np.array([0.0, mouth_half_y, -mouth_half_z]),
                        "bay_mouth_y_plus_z_plus": mouth_center
                        + np.array([0.0, mouth_half_y, mouth_half_z]),
                    },
                )
            if (
                wrist_empty_bay_observation_render
                and eye_in_hand_camera.wrist_empty_bay_runtime_requested
                and controller.stable_steps
                >= WRIST_EMPTY_BAY_RUNTIME_START_STABLE_STEP
                and len(
                    eye_in_hand_camera.wrist_empty_bay_runtime_records
                )
                < WRIST_EMPTY_BAY_RUNTIME_EXPECTED_FRAMES
            ):
                controller_reference = np.array(
                    [
                        NOMINAL_BATTERY_BAY_GUIDE_ENTRY_X,
                        NOMINAL_BATTERY_BAY_POSITION[1],
                        NOMINAL_BATTERY_BAY_POSITION[2],
                    ],
                    dtype=float,
                )
                controller_reference[1:] += (
                    np.asarray(
                        ARGS.preentry_reference_bias_yz_mm,
                        dtype=float,
                    )
                    / 1000.0
                )
                eye_in_hand_camera.capture_wrist_empty_bay_runtime_frame(
                    simulation_time_s=_ / 60.0,
                    controller_reference_world_m=controller_reference,
                )
                if (
                    (
                        ARGS.enable_wrist_empty_bay_visual_preentry_correction
                        or ARGS.enable_step28_safe_bay_datum_arbitration
                    )
                    and len(
                        eye_in_hand_camera.wrist_empty_bay_runtime_records
                    )
                    == WRIST_EMPTY_BAY_RUNTIME_EXPECTED_FRAMES
                    and not controller.visual_preentry_correction_configured
                ):
                    correction = (
                        eye_in_hand_camera
                        .prepare_wrist_empty_bay_route_correction()
                    )
                    if not bool(
                        eye_in_hand_camera.visual_preentry_application[
                            "accepted"
                        ]
                    ):
                        controller._fail(
                            "Wrist empty-bay route aggregate did not satisfy "
                            "the contact-free control gate"
                        )
                    else:
                        if ARGS.enable_step28_safe_bay_datum_arbitration:
                            try:
                                late_view_preentry_y_m = None
                                late_view_record = None
                                if ARGS.enable_step28_6_late_view_preentry_fusion:
                                    if wrist_old_multiview_result is None:
                                        raise RuntimeError(
                                            "Step-28.6 late-view inference is unavailable"
                                        )
                                    dense_measurements = {
                                        item["label"]: item
                                        for item in wrist_old_multiview_result[
                                            "step_28_4_dense_consensus"
                                        ]["measurements"]
                                    }
                                    terminal_measurement = next(
                                        item
                                        for item in wrist_old_multiview_result[
                                            "view_measurements"
                                        ]
                                        if item["label"]
                                        == "old_battery_pregrasp_observation"
                                    )
                                    source_y_mm = {
                                        "old_battery_approach_stream_0240": float(
                                            dense_measurements[
                                                "old_battery_approach_stream_0240"
                                            ]["lateral_estimate_mm"]
                                        ),
                                        "old_battery_approach_stream_0250": float(
                                            dense_measurements[
                                                "old_battery_approach_stream_0250"
                                            ]["lateral_estimate_mm"]
                                        ),
                                        "old_battery_pregrasp_observation": float(
                                            terminal_measurement[
                                                "lateral_estimate_mm"
                                            ]
                                        ),
                                    }
                                    fused_y_mm = (
                                        0.125
                                        * source_y_mm[
                                            "old_battery_approach_stream_0240"
                                        ]
                                        + 0.250
                                        * source_y_mm[
                                            "old_battery_approach_stream_0250"
                                        ]
                                        + 0.625
                                        * source_y_mm[
                                            "old_battery_pregrasp_observation"
                                        ]
                                    )
                                    quality_residual_record = None
                                    if ARGS.enable_step28_8_quality_residual_preentry:
                                        model = (
                                            eye_in_hand_camera
                                            .step_28_8_quality_residual_model
                                        )
                                        if model is None:
                                            raise RuntimeError(
                                                "Step-28.8 frozen model is unavailable"
                                            )
                                        fused_y_mm, quality_residual_record = (
                                            apply_step_28_8_quality_residual(
                                                fused_y_mm,
                                                [
                                                    dense_measurements[
                                                        "old_battery_approach_stream_0240"
                                                    ],
                                                    dense_measurements[
                                                        "old_battery_approach_stream_0250"
                                                    ],
                                                    terminal_measurement,
                                                ],
                                                model,
                                            )
                                        )
                                    late_view_preentry_y_m = fused_y_mm / 1000.0
                                    late_view_record = {
                                        "schema": (
                                            "step_28_6_fixed_late_view_preentry_fusion_v1"
                                        ),
                                        "source_y_mm": source_y_mm,
                                        "weights": {
                                            "old_battery_approach_stream_0240": 0.125,
                                            "old_battery_approach_stream_0250": 0.250,
                                            "old_battery_pregrasp_observation": 0.625,
                                        },
                                        "fused_y_mm": round(fused_y_mm, 6),
                                        "old_pack_grasp_and_extraction_datum_unchanged": True,
                                        "new_pack_contact_free_preentry_y_only": True,
                                        "visual_z_control_authority": False,
                                        "added_waypoint_hold_or_return": False,
                                    }
                                    if quality_residual_record is not None:
                                        late_view_record[
                                            "step_28_8_quality_residual"
                                        ] = quality_residual_record
                                correction, arbitration = (
                                    controller.arbitrate_step28_safe_bay_datum(
                                        correction,
                                        late_view_preentry_y_m,
                                    )
                                )
                            except (ValueError, RuntimeError) as exc:
                                controller._fail(
                                    "Step-28 safe bay-datum arbitration "
                                    f"failure: {exc}"
                                )
                            else:
                                application = (
                                    eye_in_hand_camera
                                    .visual_preentry_application
                                )
                                application[
                                    "step_28_safe_bay_datum_arbitration"
                                ] = arbitration
                                if late_view_record is not None:
                                    application[
                                        "step_28_6_late_view_preentry_fusion"
                                    ] = late_view_record
                                if not arbitration["accepted"]:
                                    controller._fail(
                                        "Step-28 independent bay observations "
                                        "failed the contact-free consistency gate"
                                    )
                        if ARGS.enable_limited_learned_preentry_control:
                            try:
                                correction, arbitration = (
                                    eye_in_hand_camera
                                    .prepare_limited_learned_preentry_correction(
                                        correction
                                    )
                                )
                            except (OSError, ValueError, RuntimeError) as exc:
                                controller._fail(
                                    "Step-26 limited learned-control runtime "
                                    f"failure: {exc}"
                                )
                            else:
                                if (
                                    arbitration["decision"]
                                    == "shared_upstream_abort"
                                ):
                                    controller._fail(
                                        "Step-26 shared upstream gate rejected; "
                                        "learned fallback is forbidden"
                                    )
                        if controller.failed:
                            continue
                        try:
                            applied_correction = (
                                controller.set_visual_preentry_correction(
                                    correction
                                )
                            )
                        except (ValueError, RuntimeError) as exc:
                            controller._fail(str(exc))
                        else:
                            application = (
                                eye_in_hand_camera
                                .visual_preentry_application
                            )
                            application[
                                "old_pack_bay_datum_prior_world_m"
                            ] = (
                                controller
                                .old_grasp_visual_correction_world_m
                                .tolist()
                            )
                            application[
                                "controller_fused_correction_world_m"
                            ] = applied_correction.tolist()
                            application[
                                "applied_control_correction_world_m"
                            ] = applied_correction.tolist()
                            application[
                                "controller_fusion_used"
                            ] = bool(
                                ARGS.enable_wrist_old_bay_datum_correction
                                and not ARGS.enable_step28_safe_bay_datum_arbitration
                            )
                            if ARGS.enable_limited_learned_preentry_control:
                                step_26 = application[
                                    "step_26_limited_learned_control"
                                ]
                                step_26[
                                    "controller_fused_correction_world_m"
                                ] = applied_correction.tolist()
                                step_26[
                                    "disabled_before_force_insert"
                                ] = True
                                eye_in_hand_camera.write_wrist_empty_bay_runtime()
            if (
                fixed_bay_camera is not None
                and fixed_bay_camera.runtime_requested
                and state_before_step == "open_old"
                and 10 <= controller.steps_in_state <= 56
                and controller.steps_in_state
                % FIXED_BAY_RUNTIME_SAMPLE_INTERVAL_STEPS
                == 0
                and len(fixed_bay_camera.runtime_records)
                < FIXED_BAY_RUNTIME_EXPECTED_FRAMES
            ):
                fixed_bay_camera.capture_runtime_frame(
                    simulation_time_s=_ / 60.0,
                    controller_state=state_before_step,
                )
            if (
                eye_in_hand_camera.shadow_runtime_requested
                and state_before_step == "extract_old"
                and len(eye_in_hand_camera.shadow_runtime_records) < 24
                and float(old_battery.get_world_pose()[0][0]) <= 0.425
                and controller.steps_in_state
                    % VISUAL_SHADOW_STREAM_SAMPLE_INTERVAL_STEPS
                    == 0
            ):
                eye_in_hand_camera.capture_shadow_runtime_frame(
                    simulation_time_s=(
                        controller.steps_in_state / 60.0
                    )
                )
            if world.is_playing() or controller.render_hold_world_paused:
                controller.step()
            if (
                fixed_bay_camera is not None
                and state_before_step == "open_old"
                and controller.state != state_before_step
                and ARGS.enable_fixed_bay_visual_preentry_correction
            ):
                correction = (
                    fixed_bay_camera.prepare_visual_preentry_correction()
                )
                if not bool(
                    fixed_bay_camera.visual_preentry_application[
                        "accepted"
                    ]
                ):
                    controller._fail(
                        "Fixed bay-camera aggregate did not satisfy the "
                        "Step 23.4 contact-free control gate"
                    )
                else:
                    controller.set_visual_preentry_correction(correction)
            if (
                fixed_bay_camera is not None
                and fixed_bay_camera.record is None
                and state_before_step == "open_old"
                and controller.steps_in_state >= 60
            ):
                fixed_bay_camera.capture(
                    controller_state=state_before_step,
                )
            if (
                state_before_step == "extract_old"
                and controller.state != state_before_step
                and ARGS.enable_visual_preentry_correction
            ):
                correction = (
                    eye_in_hand_camera.prepare_visual_preentry_correction()
                )
                if not bool(
                    eye_in_hand_camera.visual_preentry_application[
                        "accepted"
                    ]
                ):
                    controller._fail(
                        "Visual pre-entry aggregate did not satisfy the "
                        "Step 22.9 contact-free control gate"
                    )
                else:
                    controller.set_visual_preentry_correction(correction)
            if (
                eye_in_hand_camera.audit_requested
                and state_before_step in EYE_IN_HAND_AUDIT_STATES
                and controller.state != state_before_step
            ):
                # The just-rendered normal physics frame is the last accepted
                # frame of this stable alignment state.
                label = EYE_IN_HAND_AUDIT_STATES[state_before_step]
                if state_before_step in {"approach_old", "align_old"}:
                    old_position, _ = old_battery.get_world_pose()
                    targets = {"old_battery_center": old_position}
                elif state_before_step == "align_new":
                    new_position, _ = new_battery.get_world_pose()
                    targets = {"new_battery_center": new_position}
                else:
                    mouth_center = np.array(
                        [
                            BATTERY_BAY_GUIDE_ENTRY_X,
                            ACTUAL_BATTERY_BAY_POSITION[1],
                            ACTUAL_BATTERY_BAY_POSITION[2],
                        ]
                    )
                    mouth_half_y = BATTERY_SIZE[1] / 2.0 + BATTERY_BAY_CLEARANCE
                    mouth_half_z = BATTERY_SIZE[2] / 2.0 + BATTERY_BAY_CLEARANCE
                    targets = {
                        "bay_mouth_center": mouth_center,
                        "bay_mouth_y_minus_z_minus": mouth_center
                        + np.array([0.0, -mouth_half_y, -mouth_half_z]),
                        "bay_mouth_y_minus_z_plus": mouth_center
                        + np.array([0.0, -mouth_half_y, mouth_half_z]),
                        "bay_mouth_y_plus_z_minus": mouth_center
                        + np.array([0.0, mouth_half_y, -mouth_half_z]),
                        "bay_mouth_y_plus_z_plus": mouth_center
                        + np.array([0.0, mouth_half_y, mouth_half_z]),
                    }
                    if state_before_step == "pre_entry_align_new":
                        new_position, _ = new_battery.get_world_pose()
                        targets = {"new_battery_center": new_position, **targets}
                eye_in_hand_camera.capture(label, targets)
                if (
                    state_before_step == "approach_old"
                    and ARGS.wrist_old_multiview_output is not None
                ):
                    assert ARGS.wrist_old_nominal_reference_dir is not None
                    assert ARGS.camera_audit_dir is not None
                    (
                        wrist_old_multiview_result,
                        wrist_old_multiview_overlays,
                    ) = localize_multiview_shadow(
                        ARGS.wrist_old_nominal_reference_dir.resolve(),
                        ARGS.camera_audit_dir.resolve(),
                        enable_step_24_3_bay_datum_estimate=(
                            ARGS.enable_wrist_old_bay_datum_correction
                        ),
                    )
                    if ARGS.enable_wrist_old_bay_datum_correction:
                        bay_datum_estimate = wrist_old_multiview_result[
                            "step_24_3_bay_datum_estimate"
                        ]
                        correction_yz_mm = np.asarray(
                            bay_datum_estimate[
                                "suggested_correction_world_yz_mm"
                            ],
                            dtype=float,
                        )
                        estimate_world_m = np.array(
                            [
                                0.0,
                                correction_yz_mm[0] / 1000.0,
                                correction_yz_mm[1] / 1000.0,
                            ],
                            dtype=float,
                        )
                        accepted = bool(bay_datum_estimate["accepted"])
                        displayed_correction_mm = correction_yz_mm
                        applied_axes = ["Y", "Z"]
                        constraint_projection = (
                            "constrained installed pack shifts the whole old "
                            "bay-guide datum once; no free-object chasing"
                        )
                    else:
                        correction_xy_mm = np.asarray(
                            wrist_old_multiview_result[
                                "suggested_correction_world_xy_mm"
                            ],
                            dtype=float,
                        )
                        estimate_world_m = np.array(
                            [
                                correction_xy_mm[0] / 1000.0,
                                correction_xy_mm[1] / 1000.0,
                                0.0,
                            ],
                            dtype=float,
                        )
                        accepted = bool(
                            wrist_old_multiview_result[
                                "accepted_for_future_contact_free_use"
                            ]
                        )
                        displayed_correction_mm = correction_xy_mm
                        applied_axes = []
                        constraint_projection = (
                            "accepted visual estimate authorizes nominal "
                            "bay-guide datum; no free-object pose chasing"
                        )
                    wrist_old_multiview_result["control_application"] = {
                        "requested": bool(
                            ARGS.enable_wrist_old_grasp_visual_gate
                        ),
                        "control_boundary": (
                            "pre_extraction_centerline_authorization"
                        ),
                        "applied_axes": applied_axes,
                        "constraint_projection": constraint_projection,
                        "maximum_component_mm": (
                            WRIST_OLD_GRASP_MAX_CORRECTION_COMPONENT_M
                            * 1000.0
                        ),
                        "maximum_norm_mm": (
                            WRIST_OLD_GRASP_MAX_CORRECTION_NORM_M
                            * 1000.0
                        ),
                        "configured": False,
                        "executed": False,
                        "failure_closed": False,
                    }
                    if ARGS.enable_wrist_old_grasp_visual_gate:
                        if not accepted:
                            wrist_old_multiview_result[
                                "control_application"
                            ]["failure_closed"] = True
                            controller._fail(
                                "Wrist old-battery multiview localization "
                                "did not satisfy the pre-contact control gate"
                            )
                        else:
                            try:
                                if (
                                    ARGS.enable_wrist_old_bay_datum_correction
                                ):
                                    controller.set_old_bay_datum_from_visual_estimate(
                                        estimate_world_m
                                    )
                                else:
                                    controller.authorize_old_grasp_from_visual_estimate(
                                        estimate_world_m
                                    )
                            except (ValueError, RuntimeError) as exc:
                                wrist_old_multiview_result[
                                    "control_application"
                                ]["failure_closed"] = True
                                controller._fail(str(exc))
                            else:
                                wrist_old_multiview_result[
                                    "mode"
                                ] = (
                                    "guide_datum_visual_pre_contact_update"
                                    if ARGS.enable_wrist_old_bay_datum_correction
                                    else "guide_constrained_pre_contact_gate"
                                )
                                wrist_old_multiview_result[
                                    "applied_to_control"
                                ] = bool(
                                    ARGS.enable_wrist_old_bay_datum_correction
                                )
                                wrist_old_multiview_result[
                                    "applied_control_correction_world_m"
                                ] = (
                                    estimate_world_m.tolist()
                                    if ARGS.enable_wrist_old_bay_datum_correction
                                    else [0.0, 0.0, 0.0]
                                )
                                if (
                                    ARGS.enable_wrist_old_bay_datum_correction
                                ):
                                    wrist_old_multiview_result[
                                        "step_24_3_bay_datum_estimate"
                                    ]["applied_to_control"] = True
                                    wrist_old_multiview_result[
                                        "step_24_3_bay_datum_estimate"
                                    ][
                                        "applied_control_correction_world_m"
                                    ] = estimate_world_m.tolist()
                                wrist_old_multiview_result[
                                    "control_application"
                                ]["configured"] = True
                    result_path = write_multiview_shadow_result(
                        wrist_old_multiview_result,
                        wrist_old_multiview_overlays,
                        ARGS.wrist_old_multiview_output.resolve(),
                    )
                    print(
                        "Wrist old-battery multiview result: "
                        f"accepted={accepted}, "
                        f"correction_mm={np.round(displayed_correction_mm, 4)}, "
                        f"visual_gate_enabled="
                        f"{ARGS.enable_wrist_old_grasp_visual_gate}, "
                        f"result={result_path}"
                    )
            if controller.done or controller.failed:
                # Let both released batteries settle before measuring results.
                for _ in range(120):
                    gripper.sync_to_flange()
                    eye_in_hand_camera.update_platform_clearance(controller.state)
                    world.step(render=not ARGS.headless)
                break

        if wrist_old_multiview_result is not None:
            control_application = wrist_old_multiview_result[
                "control_application"
            ]
            control_application["executed"] = bool(
                controller.old_grasp_visual_gate_executed
            )
            control_application["controller_failed"] = bool(
                controller.failed
            )
            control_application["controller_failure_reason"] = (
                controller.failure_reason
            )
            control_application["target_error_mm"] = (
                round(
                    controller.old_grasp_visual_target_error_m * 1000.0,
                    4,
                )
                if np.isfinite(
                    controller.old_grasp_visual_target_error_m
                )
                else None
            )
            write_multiview_shadow_result(
                wrist_old_multiview_result,
                wrist_old_multiview_overlays,
                ARGS.wrist_old_multiview_output.resolve(),
            )

        if ARGS.trace_axial_force is not None:
            controller.write_axial_trace(ARGS.trace_axial_force)
            print(f"Axial force trace CSV: {ARGS.trace_axial_force}")
        if ARGS.trace_contact_breakdown is not None:
            controller.write_contact_breakdown_trace(ARGS.trace_contact_breakdown)
            print(f"Contact breakdown trace CSV: {ARGS.trace_contact_breakdown}")
        if ARGS.trace_ik_stability is not None:
            controller.write_ik_stability_trace(ARGS.trace_ik_stability)
            print(f"IK stability trace CSV: {ARGS.trace_ik_stability}")
        if eye_in_hand_camera.audit_requested:
            audit_path = eye_in_hand_camera.write_audit()
            print(f"Eye-in-hand RGB-D audit: {audit_path}")
        if eye_in_hand_camera.shadow_runtime_requested:
            shadow_path = eye_in_hand_camera.write_shadow_runtime()
            print(f"Runtime visual shadow log: {shadow_path}")
        if eye_in_hand_camera.wrist_empty_bay_runtime_requested:
            wrist_empty_bay_path = (
                eye_in_hand_camera.write_wrist_empty_bay_runtime()
            )
            print(
                "Wrist empty-bay route runtime log: "
                f"{wrist_empty_bay_path}"
            )
        if fixed_bay_camera is not None:
            fixed_bay_camera.record_control_outcome(controller)
            fixed_audit_path = fixed_bay_camera.write_audit()
            fixed_runtime_path = fixed_bay_camera.write_runtime()
            fixed_record = fixed_bay_camera.record
            print(
                "Step 23 fixed bay-camera result: "
                f"passed={fixed_bay_camera.passed()}, "
                "view_passed="
                f"{None if fixed_record is None else fixed_record['passed']}, "
                "min_dynamic_clearance_mm="
                f"{fixed_bay_camera.minimum_dynamic_clearance_m * 1000.0:.2f}, "
                f"runtime_passed={fixed_bay_camera.runtime_passed()}, "
                f"audit={fixed_audit_path}, runtime={fixed_runtime_path}"
            )
        print(
            "Camera/platform swept clearance: "
            f"min={eye_in_hand_camera.minimum_platform_clearance_m * 1000.0:.2f} mm, "
            f"required={EYE_IN_HAND_MIN_PLATFORM_CLEARANCE_M * 1000.0:.1f} mm, "
            f"samples={eye_in_hand_camera.clearance_sample_count}, "
            f"event={eye_in_hand_camera.minimum_clearance_event}"
        )
        print(
            "Visible robot/gripper workcell clearance across the complete task: "
            "min="
            f"{eye_in_hand_camera.minimum_visible_assembly_platform_clearance_m * 1000.0:.2f} mm, "
            f"required={VISIBLE_ASSEMBLY_MIN_PLATFORM_CLEARANCE_M * 1000.0:.1f} mm, "
            f"mesh_samples={eye_in_hand_camera.visible_assembly_clearance_sample_count}, "
            f"event={eye_in_hand_camera.minimum_visible_assembly_clearance_event}"
        )
        print(
            "Full-task forbidden physical contacts: "
            f"gripper_bay={controller.max_gripper_bay_force:.3f} N, "
            f"battery_carrier={controller.max_battery_carrier_force:.3f} N, "
            f"gripper_carrier={controller.max_gripper_carrier_force:.3f} N, "
            f"robot_carrier={controller.max_robot_carrier_force:.3f} N, "
            f"gripper_workcell={controller.max_gripper_workcell_force:.3f} N, "
            f"robot_workcell={controller.max_robot_workcell_force:.3f} N"
        )
        print(
            "Visible robot/gripper clearance from the released old battery: "
            "min="
            f"{eye_in_hand_camera.minimum_released_old_battery_visible_clearance_m * 1000.0:.2f} mm, "
            "required="
            f"{RELEASED_OLD_BATTERY_MIN_VISIBLE_CLEARANCE_M * 1000.0:.1f} mm, "
            "mesh_samples="
            f"{eye_in_hand_camera.released_old_battery_clearance_sample_count}, "
            "event="
            f"{eye_in_hand_camera.minimum_released_old_battery_clearance_event}"
        )

        if controller.failed:
            print(f"RESULT: FAILED - {controller.failure_reason}")
            return 1
        if not controller.done:
            print(f"RESULT: FAILED - global step limit ({ARGS.max_steps}) reached")
            return 1
        if not eye_in_hand_camera.platform_clearance_passed():
            print("RESULT: FAILED - camera assembly violates the platform clearance requirement")
            return 1
        if not eye_in_hand_camera.visible_assembly_clearance_passed():
            print(
                "RESULT: FAILED - visible robot/gripper assembly violates "
                "the full-task platform-clearance requirement"
            )
            return 1
        if not eye_in_hand_camera.released_old_battery_clearance_passed():
            print(
                "RESULT: FAILED - visible robot/gripper assembly intersects "
                "the physically released old battery"
            )
            return 1
        if eye_in_hand_camera.audit_requested and not eye_in_hand_camera.audit_passed():
            print(
                "RESULT: FAILED - eye-in-hand RGB-D audit is incomplete, "
                "a target left the image, or platform clearance failed"
            )
            return 1
        if not eye_in_hand_camera.shadow_runtime_passed():
            print(
                "RESULT: FAILED - runtime visual shadow stream did not "
                "satisfy the spatial/temporal and contact-free control audit"
            )
            return 1
        if not eye_in_hand_camera.wrist_empty_bay_runtime_passed():
            print(
                "RESULT: FAILED - wrist empty-bay route stream did not "
                "satisfy the truth-isolated spatial/temporal and "
                "contact-free control audit"
            )
            return 1
        if (
            fixed_bay_camera is not None
            and not fixed_bay_camera.passed()
        ):
            print(
                "RESULT: FAILED - Step 23 fixed bay-camera view is missing, "
                "occluded, or rejected by the no-ground-truth detector"
            )
            return 1
        if (
            (
                ARGS.enable_visual_preentry_correction
                or ARGS.enable_fixed_bay_visual_preentry_correction
                or ARGS.enable_wrist_empty_bay_visual_preentry_correction
                or ARGS.enable_step28_safe_bay_datum_arbitration
            )
            and (
                not controller.visual_preentry_correction_configured
                or not controller.visual_preentry_executed
            )
        ):
            print(
                "RESULT: FAILED - visual pre-entry correction was not both "
                "configured and executed"
            )
            return 1
        if (
            ARGS.enable_wrist_old_grasp_visual_gate
            and (
                wrist_old_multiview_result is None
                or not controller.old_grasp_visual_gate_configured
                or not controller.old_grasp_visual_gate_executed
            )
        ):
            print(
                "RESULT: FAILED - wrist old-grasp visual gate did not both "
                "authorize and execute the guide-frame grasp/extraction datum"
            )
            return 1
        if ARGS.enable_limited_learned_preentry_control:
            step_26 = eye_in_hand_camera.visual_preentry_application.get(
                "step_26_limited_learned_control"
            )
            learned_authority_completed = bool(
                isinstance(step_26, dict)
                and step_26.get("learned_authority_granted", False)
                and step_26.get("learned_control_event_count") == 1
                and step_26.get("learned_output_controls_robot", False)
            )
            analytical_fallback_completed = bool(
                isinstance(step_26, dict)
                and step_26.get("decision") == "revoke_learned_authority"
                and step_26.get("fallback") == "frozen_analytical_correction"
                and not step_26.get("learned_authority_granted", False)
                and step_26.get("learned_control_event_count") == 0
                and not step_26.get("learned_output_controls_robot", False)
            )
            if (
                not isinstance(step_26, dict)
                or not (
                    learned_authority_completed
                    or analytical_fallback_completed
                )
                or not step_26.get("disabled_before_force_insert", False)
            ):
                print(
                    "RESULT: FAILED - Step-26 limited learned authority "
                    "neither completed once nor failed closed to the frozen "
                    "analytical correction before contact"
                )
                return 1

        old_final_position, old_final_orientation = old_battery.get_world_pose()
        new_final_position, new_final_orientation = new_battery.get_world_pose()
        _, old_final_angle = limited_level_correction(old_final_orientation, np.pi)
        _, new_final_angle = limited_upright_correction(new_final_orientation, np.pi)
        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        rotation = quats_to_rot_matrices(flange_orientation)
        expected_tool_center = flange_position + rotation @ np.array([0.0, 0.0, FLANGE_TO_GRIP_POINT_OFFSET])
        left_position, _ = gripper.left_finger.get_world_pose()
        right_position, _ = gripper.right_finger.get_world_pose()
        mount_error = float(np.linalg.norm((left_position + right_position) / 2.0 - expected_tool_center))
        old_xy_error = float(np.linalg.norm(old_final_position[:2] - RECYCLE_POSITION[:2]))
        old_z_error = abs(float(old_final_position[2] - RECYCLE_POSITION[2]))
        gripper_status = gripper.interface_status()
        gripper_mount = gripper.mounting_summary()
        battery_model = battery_model_summary()
        new_seating = controller.battery_seating_status(new_final_position, new_final_orientation)
        new_lateral_error = float(new_seating["lateral_error_m"])
        new_axial_error = float(new_seating["axial_error_m"])
        frozen_bay_reference_error = float(
            np.linalg.norm(
                controller.new_bay_reference_position
                - ACTUAL_BATTERY_BAY_POSITION
            )
        )
        print(f"Final old battery position: {np.round(old_final_position, 5)}")
        print(f"Final new battery position: {np.round(new_final_position, 5)}")
        print(
            "Step 24.3 bay datum split: "
            f"nominal={np.round(NOMINAL_BATTERY_BAY_POSITION, 6)}, "
            f"actual={np.round(ACTUAL_BATTERY_BAY_POSITION, 6)}, "
            "frozen_controller_reference="
            f"{np.round(controller.new_bay_reference_position, 6)}, "
            f"reference_error={frozen_bay_reference_error * 1000.0:.4f} mm"
        )
        print(
            f"Final battery angle error: old-level={np.rad2deg(old_final_angle):.2f} deg, "
            f"new={np.rad2deg(new_final_angle):.2f} deg"
        )
        print(f"Final finger-center error: {mount_error * 1000.0:.2f} mm")
        print(f"Maximum finger-center deflection: {gripper.max_mount_error * 1000.0:.2f} mm")
        print(f"Maximum finger-center deflection state: {gripper.max_mount_error_state}")
        print(f"Maximum palm-to-flange mount error: {gripper.max_base_mount_error * 1000.0:.2f} mm")
        print(
            "Maximum new-battery safe-transit angle: "
            f"{np.rad2deg(controller.max_new_battery_transit_angle_rad):.2f} deg "
            "(required <=2.00 deg)"
        )
        print(
            "Robotiq 2F-85 proxy interface: "
            f"backend={gripper_status['backend']}, "
            f"command={gripper_status['command']}, "
            f"target_width={float(gripper_status['target_width_m']) * 1000.0:.1f} mm, "
            f"actual_width={float(gripper_status['actual_width_m']) * 1000.0:.1f} mm, "
            f"speed={float(gripper_status['speed_m_s']) * 1000.0:.1f} mm/s, "
            f"force={float(gripper_status['force_n']):.1f} N, "
            f"commands={int(gripper_status['command_count'])}"
        )
        print(
            "Robotiq 2F-85 proxy dynamics/contact: "
            f"max_width_step={float(gripper_status['max_width_step_m']) * 1000.0:.2f} mm/step, "
            f"max_pad_pressure={float(gripper_status['max_pad_pressure_pa']) / 1000.0:.2f} kPa, "
            f"max_grasp_slip={controller.max_grasp_slip * 1000.0:.2f} mm "
            f"(old={controller.max_old_grasp_slip * 1000.0:.2f}, "
            f"new={controller.max_new_grasp_slip * 1000.0:.2f}), "
            f"supported_recycle_axial_unload="
            f"{controller.max_supported_recycle_axial_unload * 1000.0:.2f} mm"
        )
        print(
            "Mount/TCP model: "
            f"flange_to_tcp_z={gripper_mount['flange_to_tcp_z_m'] * 1000.0:.1f} mm, "
            f"palm_z={gripper_mount['palm_local_z_m'] * 1000.0:.1f} mm, "
            f"pad_area={gripper_mount['pad_contact_area_m2'] * 1e6:.1f} mm^2, "
            f"nominal_mu={gripper_mount['nominal_pad_mu']:.2f}"
        )
        print(
            "Battery/bay model: "
            f"official_visual={battery_model['battery_visual_length_m'] * 1000.0:.1f}x"
            f"{battery_model['battery_visual_width_m'] * 1000.0:.1f}x"
            f"{battery_model['battery_visual_height_m'] * 1000.0:.1f} mm, "
            f"inset_proxy={battery_model['battery_proxy_length_m'] * 1000.0:.1f}x"
            f"{battery_model['battery_proxy_width_m'] * 1000.0:.1f}x"
            f"{battery_model['battery_proxy_height_m'] * 1000.0:.1f} mm, "
            f"mass={battery_model['battery_mass_kg']:.2f} kg, "
            f"bay_clearance={battery_model['bay_clearance_m'] * 1000.0:.1f} mm, "
            f"guide_length={battery_model['bay_guide_height_m'] * 1000.0:.1f} mm, "
            f"seat_tol_lateral/axial="
            f"{battery_model['seat_lateral_tolerance_m'] * 1000.0:.1f}/"
            f"{battery_model['seat_axial_tolerance_m'] * 1000.0:.1f} mm, "
            f"seat_yaw_tol={np.rad2deg(battery_model['seat_yaw_tolerance_rad']):.2f} deg, "
            f"slip_limit={battery_model['grasp_slip_limit_m'] * 1000.0:.1f} mm, "
            f"base_contact_k/c="
            f"{battery_model['bay_base_contact_stiffness_n_m']:.0f} N/m/"
            f"{battery_model['bay_base_contact_damping_ns_m']:.0f} N*s/m"
        )
        print(
            "New battery seating status: "
            f"seated={bool(new_seating['seated'])}, "
            f"lateral={float(new_seating['lateral_error_m']) * 1000.0:.2f} mm, "
            f"axial={float(new_seating['axial_error_m']) * 1000.0:.2f} mm, "
            f"yaw={np.rad2deg(float(new_seating['yaw_error_rad'])):.2f} deg, "
            f"bottom={float(new_seating['bottom_height_m']) * 1000.0:.2f} mm"
        )
        print(
            "Axial admittance control: "
            f"mass={AXIAL_ADMITTANCE_MASS:.2f} kg, "
            f"damping={AXIAL_ADMITTANCE_DAMPING:.1f} N*s/m, "
            f"stiffness={AXIAL_ADMITTANCE_STIFFNESS:.1f} N/m, "
            f"max_velocity={controller.max_axial_admittance_velocity * 1000.0:.2f} mm/s, "
            f"max_step={controller.max_axial_admittance_step * 1000.0:.3f} mm, "
            f"max_force_error={controller.max_axial_force_error:.2f} N, "
            f"energy={controller.axial_admittance_energy:.6f} J"
        )
        print(
            "Horizontal insertion completion: "
            f"mode={controller.insertion_completion_mode}, "
            "contact_qualified_stable_steps="
            f"{controller.contact_qualified_seat_steps}, "
            "required="
            f"{HORIZONTAL_INSERT_CONTACT_QUALIFIED_STABLE_STEPS}"
        )
        print(f"Old battery recycle error: xy={old_xy_error * 1000.0:.2f} mm, z={old_z_error * 1000.0:.2f} mm")
        print(
            "New battery insertion error: "
            f"lateral={new_lateral_error * 1000.0:.2f} mm, "
            f"axial={new_axial_error * 1000.0:.2f} mm"
        )
        print(f"Maximum lateral battery-bay contact force: {controller.max_lateral_bay_force:.2f} N")
        print(
            "Maximum old-battery extraction lateral force: "
            f"{controller.max_old_extraction_lateral_force:.2f} N"
        )
        print(
            "Step 27 old-extraction force split: "
            f"wall={controller.max_old_extraction_wall_force:.3f} N, "
            f"lower_support={controller.max_old_extraction_support_force:.3f} N, "
            "load_transfer_executed="
            f"{controller.old_extraction_load_transfer_executed}"
        )
        print(f"Maximum gripper-bay contact force: {controller.max_gripper_bay_force:.2f} N")
        print(
            "Maximum non-interface ANAFI contact forces: "
            f"battery={controller.max_battery_carrier_force:.2f} N, "
            f"gripper={controller.max_gripper_carrier_force:.2f} N, "
            f"robot={controller.max_robot_carrier_force:.2f} N"
        )
        print(
            "Wrist old-grasp visual gate: "
            f"enabled={ARGS.enable_wrist_old_grasp_visual_gate}, "
            "configured="
            f"{controller.old_grasp_visual_gate_configured}, "
            f"executed={controller.old_grasp_visual_gate_executed}, "
            "estimated_world_mm="
            f"{np.round(controller.old_grasp_visual_estimate_world_m * 1000.0, 4)}, "
            "applied_correction_world_mm="
            f"{np.round(controller.old_grasp_visual_correction_world_m * 1000.0, 4)}, "
            "target_error_mm="
            f"{controller.old_grasp_visual_target_error_m * 1000.0:.4f}"
        )
        print(
            "Visual observation added robot motion: "
            f"{ARGS.enable_wrist_empty_bay_route_observation}; "
            "route return segment: False"
        )
        print(
            "Maximum equivalent environment force estimate: "
            f"{controller.max_equivalent_environment_force:.2f} N"
        )
        print(
            "Maximum equivalent environment torque estimate: "
            f"{controller.max_equivalent_environment_torque:.4f} N*m"
        )
        print(
            "Maximum estimated tool-pad reaction force: "
            f"{controller.max_estimated_tool_pad_force:.2f} N"
        )
        print(
            "Maximum estimated tool-pad reaction torque: "
            f"{controller.max_estimated_tool_pad_torque:.4f} N*m"
        )
        guide_lateral_summary = ", ".join(
            f"{label}={controller.max_component_lateral_force[label]:.2f}N"
            for label in BAY_CONTACT_LABELS
        )
        print(f"Maximum per-guide lateral forces: {guide_lateral_summary}")
        print(
            "Step 27 minimum old-battery guide clearances: "
            f"combined={controller.min_old_extraction_clearance * 1000.0:.6f} mm, "
            f"wall={controller.min_old_extraction_clearance_y * 1000.0:.6f} mm, "
            f"bottom/top={controller.min_old_extraction_clearance_z * 1000.0:.6f} mm"
        )
        print(
            "Minimum new-battery insertion side clearance: "
            f"{controller.min_new_insertion_clearance * 1000.0:.2f} mm"
        )
        print(f"Maximum axial battery-bay contact force: {controller.max_axial_bay_force:.2f} N")
        shadow_summary = eye_in_hand_camera.shadow_runtime_summary()
        wrist_route_summary = (
            eye_in_hand_camera.wrist_empty_bay_runtime_summary()
        )
        print(
            "RESULT_METRICS "
            f"old_xy_error_mm={old_xy_error * 1000.0:.2f} "
            f"old_z_error_mm={old_z_error * 1000.0:.2f} "
            f"new_lateral_error_mm={new_lateral_error * 1000.0:.2f} "
            f"new_axial_error_mm={new_axial_error * 1000.0:.2f} "
            f"bay_body_translation_x_mm="
            f"{BAY_BODY_TRANSLATION_WORLD_M[0] * 1000.0:.4f} "
            f"bay_body_translation_y_mm="
            f"{BAY_BODY_TRANSLATION_WORLD_M[1] * 1000.0:.4f} "
            f"bay_body_translation_z_mm="
            f"{BAY_BODY_TRANSLATION_WORLD_M[2] * 1000.0:.4f} "
            f"bay_body_translation_norm_mm="
            f"{np.linalg.norm(BAY_BODY_TRANSLATION_WORLD_M) * 1000.0:.4f} "
            f"frozen_bay_reference_error_mm="
            f"{frozen_bay_reference_error * 1000.0:.4f} "
            f"old_angle_deg={np.rad2deg(old_final_angle):.2f} "
            f"new_angle_deg={np.rad2deg(new_final_angle):.2f} "
            f"max_lateral_force_n={controller.max_lateral_bay_force:.2f} "
            f"max_old_extraction_lateral_force_n={controller.max_old_extraction_lateral_force:.2f} "
            f"max_old_extraction_wall_force_n={controller.max_old_extraction_wall_force:.4f} "
            f"max_old_extraction_support_force_n={controller.max_old_extraction_support_force:.4f} "
            f"old_extraction_load_transfer_executed="
            f"{int(controller.old_extraction_load_transfer_executed)} "
            f"max_gripper_bay_force_n={controller.max_gripper_bay_force:.2f} "
            f"max_battery_carrier_force_n={controller.max_battery_carrier_force:.2f} "
            f"max_gripper_carrier_force_n={controller.max_gripper_carrier_force:.2f} "
            f"max_robot_carrier_force_n={controller.max_robot_carrier_force:.2f} "
            f"max_gripper_workcell_force_n={controller.max_gripper_workcell_force:.2f} "
            f"max_robot_workcell_force_n={controller.max_robot_workcell_force:.2f} "
            f"min_camera_platform_clearance_mm="
            f"{eye_in_hand_camera.minimum_platform_clearance_m * 1000.0:.4f} "
            f"min_visible_robot_workcell_clearance_mm="
            f"{eye_in_hand_camera.minimum_visible_assembly_platform_clearance_m * 1000.0:.4f} "
            f"min_released_old_battery_visible_clearance_mm="
            f"{eye_in_hand_camera.minimum_released_old_battery_visible_clearance_m * 1000.0:.4f} "
            f"max_new_battery_transit_angle_deg="
            f"{np.rad2deg(controller.max_new_battery_transit_angle_rad):.2f} "
            f"visual_observation_added_motion="
            f"{int(ARGS.enable_wrist_empty_bay_route_observation)} "
            f"wrist_old_grasp_visual_gate_enabled="
            f"{int(ARGS.enable_wrist_old_grasp_visual_gate)} "
            f"wrist_old_grasp_visual_gate_configured="
            f"{int(controller.old_grasp_visual_gate_configured)} "
            f"wrist_old_grasp_visual_gate_executed="
            f"{int(controller.old_grasp_visual_gate_executed)} "
            f"wrist_old_grasp_visual_estimate_norm_mm="
            f"{np.linalg.norm(controller.old_grasp_visual_estimate_world_m) * 1000.0:.4f} "
            f"wrist_old_grasp_visual_applied_correction_norm_mm="
            f"{np.linalg.norm(controller.old_grasp_visual_correction_world_m) * 1000.0:.4f} "
            f"wrist_old_grasp_visual_target_error_mm="
            f"{controller.old_grasp_visual_target_error_m * 1000.0:.4f} "
            f"max_finger_center_deflection_mm="
            f"{gripper.max_mount_error * 1000.0:.2f} "
            f"max_palm_mount_error_mm="
            f"{gripper.max_base_mount_error * 1000.0:.2f} "
            f"max_equivalent_environment_force_n={controller.max_equivalent_environment_force:.2f} "
            f"max_equivalent_environment_torque_nm={controller.max_equivalent_environment_torque:.4f} "
            f"max_estimated_tool_pad_force_n={controller.max_estimated_tool_pad_force:.2f} "
            f"max_estimated_tool_pad_torque_nm={controller.max_estimated_tool_pad_torque:.4f} "
            f"gripper_target_width_mm={float(gripper_status['target_width_m']) * 1000.0:.1f} "
            f"gripper_actual_width_mm={float(gripper_status['actual_width_m']) * 1000.0:.1f} "
            f"gripper_commanded_force_n={float(gripper_status['force_n']):.1f} "
            f"gripper_command_count={int(gripper_status['command_count'])} "
            f"gripper_max_width_step_mm={float(gripper_status['max_width_step_m']) * 1000.0:.2f} "
            f"max_pad_pressure_kpa={float(gripper_status['max_pad_pressure_pa']) / 1000.0:.2f} "
            f"max_grasp_slip_mm={controller.max_grasp_slip * 1000.0:.2f} "
            f"supported_recycle_axial_unload_mm="
            f"{controller.max_supported_recycle_axial_unload * 1000.0:.2f} "
            f"flange_to_tcp_z_mm={gripper_mount['flange_to_tcp_z_m'] * 1000.0:.1f} "
            f"battery_visual_length_mm={battery_model['battery_visual_length_m'] * 1000.0:.1f} "
            f"battery_visual_width_mm={battery_model['battery_visual_width_m'] * 1000.0:.1f} "
            f"battery_visual_height_mm={battery_model['battery_visual_height_m'] * 1000.0:.1f} "
            f"battery_proxy_length_mm={battery_model['battery_proxy_length_m'] * 1000.0:.1f} "
            f"battery_proxy_width_mm={battery_model['battery_proxy_width_m'] * 1000.0:.1f} "
            f"battery_proxy_height_mm={battery_model['battery_proxy_height_m'] * 1000.0:.1f} "
            f"battery_mass_kg={battery_model['battery_mass_kg']:.2f} "
            f"bay_clearance_mm={battery_model['bay_clearance_m'] * 1000.0:.1f} "
            f"bay_guide_height_mm={battery_model['bay_guide_height_m'] * 1000.0:.1f} "
            f"bay_base_contact_stiffness_n_m="
            f"{battery_model['bay_base_contact_stiffness_n_m']:.1f} "
            f"bay_base_contact_damping_ns_m="
            f"{battery_model['bay_base_contact_damping_ns_m']:.1f} "
            f"seat_lateral_tolerance_mm="
            f"{battery_model['seat_lateral_tolerance_m'] * 1000.0:.1f} "
            f"seat_axial_tolerance_mm="
            f"{battery_model['seat_axial_tolerance_m'] * 1000.0:.1f} "
            f"seat_yaw_tolerance_deg={np.rad2deg(battery_model['seat_yaw_tolerance_rad']):.2f} "
            f"grasp_slip_limit_mm={battery_model['grasp_slip_limit_m'] * 1000.0:.1f} "
            f"new_battery_seated={int(bool(new_seating['seated']))} "
            f"admittance_mass_kg={AXIAL_ADMITTANCE_MASS:.2f} "
            f"admittance_damping_ns_m={AXIAL_ADMITTANCE_DAMPING:.1f} "
            f"admittance_max_velocity_mm_s={controller.max_axial_admittance_velocity * 1000.0:.2f} "
            f"admittance_max_step_mm={controller.max_axial_admittance_step * 1000.0:.3f} "
            f"admittance_energy_j={controller.axial_admittance_energy:.6f} "
            f"min_old_clearance_mm={controller.min_old_extraction_clearance * 1000.0:.6f} "
            f"min_old_wall_clearance_mm={controller.min_old_extraction_clearance_y * 1000.0:.6f} "
            f"min_old_vertical_clearance_mm={controller.min_old_extraction_clearance_z * 1000.0:.6f} "
            f"min_new_clearance_mm={controller.min_new_insertion_clearance * 1000.0:.2f} "
            f"max_axial_force_n={controller.max_axial_bay_force:.2f} "
            f"insertion_completion_mode="
            f"{controller.insertion_completion_mode} "
            f"contact_qualified_seat_steps="
            f"{controller.contact_qualified_seat_steps} "
            f"precontact_local_dls_steps="
            f"{controller.horizontal_insert_local_dls_steps} "
            f"shadow_runtime_frames={len(eye_in_hand_camera.shadow_runtime_records)} "
            f"shadow_spatial_accepted={int(shadow_summary['spatial_accepted_count'])} "
            f"shadow_temporal_accepted={int(shadow_summary['temporal_accepted_count'])} "
            f"shadow_stable_tail_frames={int(shadow_summary['stable_tail_frame_count'])} "
            f"shadow_unique_rgb_frames={int(shadow_summary['unique_rgb_frame_count'])} "
            f"shadow_all_control_zero="
            f"{int(bool(shadow_summary['all_control_outputs_zero']))} "
            f"wrist_route_runtime_frames="
            f"{int(wrist_route_summary['frame_count'])} "
            f"wrist_route_spatial_accepted="
            f"{int(wrist_route_summary['spatial_accepted_count'])} "
            f"wrist_route_temporal_accepted="
            f"{int(wrist_route_summary['temporal_accepted_count'])} "
            f"wrist_route_unique_rgb_frames="
            f"{int(wrist_route_summary['unique_rgb_frame_count'])} "
            f"wrist_route_all_per_frame_control_zero="
            f"{int(bool(wrist_route_summary['all_per_frame_control_outputs_zero']))} "
            "wrist_route_return_segment=0 "
            f"visual_preentry_enabled="
            f"{int(ARGS.enable_visual_preentry_correction or ARGS.enable_fixed_bay_visual_preentry_correction or ARGS.enable_wrist_empty_bay_visual_preentry_correction or ARGS.enable_step28_safe_bay_datum_arbitration)} "
            f"visual_preentry_source="
            f"{'step28_6_late_view_fusion' if ARGS.enable_step28_6_late_view_preentry_fusion else 'step28_safe_bay_datum' if ARGS.enable_step28_safe_bay_datum_arbitration else 'fixed_bay' if ARGS.enable_fixed_bay_visual_preentry_correction else 'wrist_empty_bay_route' if ARGS.enable_wrist_empty_bay_visual_preentry_correction else 'wrist_extraction_legacy' if ARGS.enable_visual_preentry_correction else 'none'} "
            f"preentry_reference_bias_norm_mm="
            f"{np.linalg.norm(controller.preentry_reference_bias_world_m[1:]) * 1000.0:.4f} "
            f"visual_preentry_correction_norm_mm="
            f"{np.linalg.norm(controller.visual_preentry_correction_world_m[1:]) * 1000.0:.4f} "
            f"visual_preentry_true_yz_error_mm="
            f"{controller.visual_preentry_true_yz_error_m * 1000.0:.4f} "
            f"visual_preentry_target_error_mm="
            f"{controller.visual_preentry_target_error_m * 1000.0:.4f} "
            f"visual_preentry_executed="
            f"{int(controller.visual_preentry_executed)}"
        )
        if mount_error > 0.005:
            print("RESULT: FAILED - final finger-center error exceeded 5 mm")
            return 1
        if gripper.max_base_mount_error > 0.002:
            print("RESULT: FAILED - palm-to-flange mount error exceeded 2 mm")
            return 1
        if gripper.max_mount_error > 0.015:
            print("RESULT: FAILED - moving gripper mount error exceeded 15 mm")
            return 1
        if controller.max_grasp_slip > GRASP_SLIP_MAX_SAFE:
            print("RESULT: FAILED - battery slip exceeded safe threshold")
            return 1
        if not bool(new_seating["seated"]):
            print("RESULT: FAILED - new battery seating detector did not confirm seated state")
            return 1
        if max(old_xy_error, old_z_error, new_lateral_error, new_axial_error) > 0.03:
            print("RESULT: FAILED - a battery is outside the 30 mm acceptance region")
            return 1
        if old_final_angle > np.deg2rad(2.0):
            print("RESULT: FAILED - old battery recycle level error exceeded 2 deg")
            return 1
        if new_final_angle > np.deg2rad(2.0):
            print("RESULT: FAILED - new battery insertion orientation exceeded 2 deg")
            return 1
        if controller.max_gripper_bay_force > GRIPPER_BAY_CONTACT_MAX_SAFE:
            print("RESULT: FAILED - gripper contacted the battery bay")
            return 1
        if max(
            controller.max_battery_carrier_force,
            controller.max_gripper_carrier_force,
            controller.max_robot_carrier_force,
        ) > ANAFI_CARRIER_CONTACT_MAX_SAFE:
            print("RESULT: FAILED - battery, gripper or robot contacted the non-interface ANAFI body")
            return 1
        if max(
            controller.max_gripper_workcell_force,
            controller.max_robot_workcell_force,
        ) > ANAFI_CARRIER_CONTACT_MAX_SAFE:
            print(
                "RESULT: FAILED - gripper or robot contacted a workcell platform"
            )
            return 1
        if controller.max_lateral_bay_force > 1.0:
            print("RESULT: FAILED - insertion side force exceeded 1 N")
            return 1
        if controller.min_new_insertion_clearance < -0.0001:
            print("RESULT: FAILED - new battery geometrically penetrated side guide clearance")
            return 1
        if controller.min_old_extraction_clearance < -GUIDE_SOLVER_PENETRATION_MAX_SAFE:
            print("RESULT: FAILED - old battery exceeded guided-contact solver compliance")
            return 1

        print("RESULT: SUCCESS")
        if ARGS.keep_open and not ARGS.headless:
            print("Demo complete. Close the Isaac Sim window to exit.")
            while simulation_app.is_running():
                gripper.sync_to_flange()
                world.step(render=True)
                time.sleep(max(ARGS.step_delay, 1.0 / 60.0))
        return 0
    except Exception as exc:
        traceback.print_exc()
        carb.log_error(f"Fatal error: {exc}")
        print(f"RESULT: FAILED - {exc}", file=sys.stderr)
        return 1
    finally:
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
