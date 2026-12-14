"""Autonomous multi-box semantic sorting runner (Thor SAM 3 + D405 + LiteArm + LiteGrip).

Routes detected tabletop items into designated color/type boxes (e.g., pens -> white box,
plastic cups -> brown cardboard box) with elevated retract waypoints between cycles,
continuous camera-view H.264 MP4 recording, and per-phase timing reports.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np

from conveyor_sorting.perception.async_scene_analyzer import (
    BackgroundSceneAnalyzer,
    QueuedSceneItem,
    SharedWorldState,
)
from conveyor_sorting.perception.graspgen_client import GraspGenRemoteClient
from conveyor_sorting.perception.qwen_vlm_client import (
    DEFAULT_BOX_DESCRIPTIONS,
    DEFAULT_OPEN_VOCAB_ITEM_PROMPTS,
    DEFAULT_QWEN_SERVER_URL,
    QwenVLMRemoteClient,
)
from conveyor_sorting.perception.sam3_client import SAM3RemoteClient
from litearm_sim2real.constants import (
    ARM_JOINTS,
    CONTROL_PERIOD_S,
    DEFAULT_CONFIG_DIR,
    JOINT_POSITION_KEYS,
    OVERHEAD_CAM,
    OVERHEAD_CAM_DEPTH,
)
from litearm_sim2real.pick_place_box import (
    FINAL_PARK_POSE_Q,
    OBSERVE_POSE_Q,
    DetectedBox,
    DetectedItem,
    PickPlaceBoxController,
    PlacedBoxDrop,
    classify_items_with_qwen,
    detect_items_and_boxes_rgbd_with_stats,
    enrich_item_with_graspgen,
    is_long_lying_for_box,
    is_slender_thin_item,
)
from litearm_sim2real.real_devices import (
    LiteArmRealFollowerDevice,
    RealSenseCameraDevice,
    RemoteThorCameraDevice,
    create_real_device_layer,
    probe_hardware_readonly,
)
from litearm_sim2real.safety import GRAVITY_SAG_R_FAR_M, GRAVITY_SAG_R_NEAR_M

DEFAULT_SORT_RULES = [
    "marker pen,pen,ballpoint pen,pencil,box cutter,blue utility knife -> white_box:white box",
    "paper cup,white cup,small cup,cup,bottle,drink bottle,plastic bottle,small container -> brown_box:cardboard box,brown cardboard box",
]

DEFAULT_BOX_PROMPTS: dict[str, tuple[str, ...]] = {
    "white_box": (
        "white box",
        "clear glass plate",
        "glass plate",
        "glass bowl",
        "open round box",
        "round box",
        "round gift box",
        # Thor SAM 3 grounds the red shredded-paper round gift box only with this
        # generic phrase; the "round gift box"/"open round box" wording returns 0 dets.
        "round container",
    ),
    "brown_box": (
        "cardboard box",
        "brown cardboard box",
        "wooden tray",
        "wood tray",
        "round cardboard box",
        "black organizer box",
        "black compartment box",
        "black storage box",
        "divided organizer box",
        "black box",
    ),
}


def _parse_key_values(entries: list[str] | None, *, split_values: bool) -> dict[str, Any]:
    """Parses repeatable `'box_key:value'` CLI arguments."""
    out: dict[str, Any] = {}
    if not entries:
        return out
    for raw in entries:
        if ":" not in raw:
            raise ValueError(f"Expected 'box_key:value', got {raw!r}")
        k, v = raw.split(":", 1)
        k = k.strip()
        v = v.strip()
        if not k or not v:
            raise ValueError(f"Empty key or value in {raw!r}")
        if split_values:
            out[k] = tuple(s.strip() for s in v.split(",") if s.strip())
        else:
            out[k] = v
    return out


def _parse_sort_rules(rules: list[str]) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """Parses `'item1,item2 -> box_key:box_prompt1,box_prompt2'` rules."""
    item_to_box: dict[str, str] = {}
    box_prompts: dict[str, list[str]] = {}
    for raw in rules:
        if "->" not in raw or ":" not in raw:
            raise ValueError(f"Invalid --sort-rule {raw!r}; expected 'items -> box_key:box_prompts'")
        lhs, rhs = raw.split("->", 1)
        bkey_raw, bprompts_raw = rhs.split(":", 1)
        bkey = bkey_raw.strip()
        if not bkey:
            raise ValueError(f"Empty box key in --sort-rule {raw!r}")
        bp_list = [s.strip() for s in bprompts_raw.split(",") if s.strip()]
        box_prompts.setdefault(bkey, [])
        for bp in bp_list:
            if bp not in box_prompts[bkey]:
                box_prompts[bkey].append(bp)
        for ip in [s.strip() for s in lhs.split(",") if s.strip()]:
            item_to_box[ip] = bkey
    return item_to_box, {k: tuple(v) for k, v in box_prompts.items()}


def check_lift_grasp_telemetry(
    telemetry: Mapping[str, float],
    *,
    min_lift_force_n: float,
    is_compressible: bool = False,
) -> str | None:
    """Checks lift gripper telemetry and returns an abort reason on empty grasps.

    Genuine empty-jaw closures bottom out near the mechanical stop (``< 0.40 mm``)
    with near-zero clamping force (``< min_lift_force_n``). Compressible or thin
    objects squeezed to ``0.4–2.0 mm`` still maintain strong resistance force
    (``>= min_lift_force_n``) and must not be aborted in mid-air; for bulky soft
    items held gently at ``>= 12.0 mm`` opening, ``min_lift_force_n`` softens down
    to ``1.8 N`` (and ``3.0 N`` at ``8.0–12.0 mm``) so feather-soft buns are not
    forced into pancake crushing.
    """
    min_f = float(min_lift_force_n)
    if min_f <= 0.0:
        return None
    f_n = float(telemetry.get("force_n", 0.0))
    pos_mm = float(telemetry.get("position_mm", 0.0))
    if not np.isfinite(f_n) or not np.isfinite(pos_mm):
        return None
    if is_compressible and pos_mm >= 12.0:
        eff_min_f = min(min_f, 1.8)
    elif is_compressible and pos_mm >= 8.0:
        eff_min_f = min(min_f, 3.0)
    else:
        eff_min_f = min_f
    if abs(f_n) < eff_min_f:
        if pos_mm < 2.0:
            return f"empty jaws closed pos={pos_mm:.2f}mm < 2.0mm (force_n={f_n:.2f}N)"
        return f"force_n={f_n:.2f}N < {eff_min_f:.1f}N (pos={pos_mm:.1f}mm)"
    if pos_mm < 0.40:
        return f"empty jaws closed pos={pos_mm:.2f}mm < 0.40mm (force_n={f_n:.2f}N)"
    return None


def _overlaps_robot_mask(item: DetectedItem, mask: np.ndarray) -> bool:
    """Check whether the previous detection is substantially occluded by the robot arm."""
    h, w = mask.shape[:2]
    u = int(np.clip(round(item.centroid_uv[0]), 0, w - 1))
    v = int(np.clip(round(item.centroid_uv[1]), 0, h - 1))
    if bool(mask[v, u]):
        return True
    radius = min(32, max(6, int(round(0.55 * np.sqrt(max(1.0, float(item.area_px)) / np.pi)))))
    patch = mask[max(0, v - radius):v + radius + 1, max(0, u - radius):u + radius + 1]
    return bool(patch.size > 0 and float(patch.mean()) >= 0.30)


def _annotate_sorting_scene(
    rgb: np.ndarray,
    items: list[DetectedItem],
    boxes: dict[str, DetectedBox],
    cal: Any,
    title: str = "",
) -> np.ndarray:
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if title:
        cv2.putText(vis, title, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    box_colors = {"white_box": (255, 255, 255), "brown_box": (0, 180, 255)}
    for bkey, bx in boxes.items():
        col = box_colors.get(bkey, (255, 180, 0))
        buv = (int(round(bx.centroid_uv[0])), int(round(bx.centroid_uv[1])))
        cv2.drawMarker(vis, buv, col, cv2.MARKER_DIAMOND, 24, 3)
        cv2.putText(
            vis,
            f"{bkey.upper()} ({bx.center_base[0]:.3f},{bx.center_base[1]:.3f}) rim={bx.rim_z_m:.3f}m",
            (max(10, buv[0] - 160), max(28, buv[1] - 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            col,
            2,
        )

    for idx, it in enumerate(items):
        uv = (int(round(it.centroid_uv[0])), int(round(it.centroid_uv[1])))
        col = (0, 255, 255) if it.target_box_key == "white_box" else (0, 255, 0)
        cv2.circle(vis, uv, 9, col, 3)
        # Draw gripper jaw-opening axis line (+/- 3 cm along grasp_yaw_rad)
        if getattr(it, "graspgen_candidates", ()):
            c0 = it.graspgen_candidates[0]
            pad_p = np.asarray(c0.pad_pos_ref, dtype=np.float64)
            app = np.asarray(c0.approach_vec_ref, dtype=np.float64)
            jaw = np.asarray(c0.jaw_axis_ref, dtype=np.float64)
            half_w = 0.040
            pts_w = [
                pad_p - 0.070 * app,
                pad_p - 0.028 * app,
                pad_p - 0.028 * app - half_w * jaw,
                pad_p - 0.028 * app + half_w * jaw,
                pad_p + 0.0158 * app - half_w * jaw,
                pad_p + 0.0158 * app + half_w * jaw,
                pad_p,
            ]
            uvs = [cal.base_to_pixel(p) for p in pts_w]
            pts_px = [(int(round(u[0])), int(round(u[1]))) for u in uvs]
            for i_e, j_e in ((0, 1), (2, 3), (2, 4), (3, 5)):
                cv2.line(vis, pts_px[i_e], pts_px[j_e], (0, 255, 0), 3, cv2.LINE_AA)
            cv2.circle(vis, pts_px[6], 5, (0, 0, 255), -1)
            gg_tag = f" [GG c={c0.confidence:.2f} t={c0.tilt_deg:.0f}d]"
        else:
            dxy = 0.035 * np.array([np.cos(it.grasp_yaw_rad), np.sin(it.grasp_yaw_rad), 0.0])
            p_a = it.center_base + np.array([0.0, 0.0, 0.5 * it.height_m]) + dxy
            p_b = it.center_base + np.array([0.0, 0.0, 0.5 * it.height_m]) - dxy
            uva = cal.base_to_pixel(p_a)
            uvb = cal.base_to_pixel(p_b)
            cv2.line(
                vis,
                (int(round(uva[0])), int(round(uva[1]))),
                (int(round(uvb[0])), int(round(uvb[1]))),
                (0, 0, 255),
                2,
            )
            gg_tag = f" [{getattr(it, 'grasp_source', 'pca')}]"
        vlm_tag = (
            f" [{it.vlm_category}:{it.vlm_confidence:.2f}]"
            if getattr(it, "vlm_category", "")
            else ""
        )
        cv2.putText(
            vis,
            f"#{idx} {it.label}{vlm_tag} -> {it.target_box_key} ({it.center_base[0]:.3f},{it.center_base[1]:.3f}) "
            f"h={it.height_m*100:.1f}cm w={it.width_minor_m*100:.1f}cm{gg_tag}",
            (max(10, uv[0] - 180), max(28, uv[1] - 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            col,
            2,
        )
    return vis


def _save_video_and_sheet(
    frames: list[tuple[np.ndarray, str]], out_dir: Path, stem: str
) -> tuple[str, str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not frames:
        return "", "", ""
    raw_mp4 = out_dir / f"{stem}.mp4"
    h264_mp4 = out_dir / f"{stem}_h264.mp4"
    sheet_path = out_dir / f"{stem}_sheet.png"

    h, w = frames[0][0].shape[:2]
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    annotated: list[np.ndarray] = []
    for rgb, lbl in frames:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, lbl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        writer.write(bgr)
        annotated.append(bgr)
    writer.release()

    idxs = sorted({int(x) for x in np.linspace(0, len(annotated) - 1, min(6, len(annotated)))})
    tiles = [cv2.resize(annotated[i], (480, 270)) for i in idxs]
    while len(tiles) < 6:
        tiles.append(tiles[-1].copy())
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
    cv2.imwrite(str(sheet_path), sheet)

    # Transcode to universally playable H.264 MP4 if ffmpeg is installed
    h264_out = ""
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_mp4),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(h264_mp4),
            ],
            capture_output=True,
            check=False,
            timeout=60,
        )
        if proc.returncode == 0 and h264_mp4.exists() and h264_mp4.stat().st_size > 0:
            h264_out = str(h264_mp4)
    except Exception:  # noqa: BLE001
        pass
    if h264_out:
        # Keep only the H.264 copy; the raw mp4v intermediate is deleted.
        raw_mp4.unlink(missing_ok=True)
        return "", h264_out, str(sheet_path)
    # ffmpeg unavailable/failed: keep the raw stream as a fallback.
    return str(raw_mp4), "", str(sheet_path)


def _print_timing_table(report: dict[str, Any]) -> None:
    use_qwen = bool(report.get("use_qwen", False))
    use_gg = bool(report.get("use_graspgen", False))
    stack_parts = ["SAM 3"]
    if use_qwen:
        stack_parts.append("Qwen3.5-9B open-vocab")
    if use_gg:
        stack_parts.append("GraspGen 6-DoF")
    print("\n================ AUTONOMOUS MULTI-BOX SORTING SUMMARY ================")
    print(f"Runtime cloud intervention  : 0.000 s (100% local Thor {' + '.join(stack_parts)})")
    print(f"Hardware connect & warmup   : {report['hardware_init_s']:.3f} s")
    if use_qwen:
        hdr = (
            f"{'Cycle':<6} {'Item -> Box':<30} {'SAM3':>7} {'Qwen':>7} {'RGB-D':>7} "
            f"{'IK':>6} {'Motion':>8} {'Verify':>7} {'Total':>8} {'Status':<8}"
        )
    else:
        hdr = (
            f"{'Cycle':<6} {'Item -> Box':<30} {'SAM3':>7} {'RGB-D':>7} "
            f"{'IK':>6} {'Motion':>8} {'Verify':>7} {'Total':>8} {'Status':<8}"
        )
    print(hdr)
    print("-" * len(hdr))
    for c in report["cycles"]:
        t = c["timing_s"]
        route = f"{c['item_label']} -> {c['target_box']}"[:29]
        exec_st = (c.get("execution_result") or {}).get("status", "")
        if c.get("error"):
            status = "ERROR"
        elif exec_st == "aborted_empty_grasp":
            status = "ABORT"
        elif c.get("removed_from_pick_spot"):
            status = "OK"
        else:
            status = "MISS"
        if use_qwen:
            print(
                f"#{c['cycle']:<5} {route:<30} "
                f"{t['sam3_wall_s']:>6.3f}s {t.get('qwen_wall_s', 0.0):>6.3f}s "
                f"{t['rgbd_localize_s']:>6.3f}s "
                f"{t['ik_plan_s']:>5.3f}s {t['motion_s']:>7.3f}s "
                f"{t['verify_s']:>6.3f}s {t['cycle_total_s']:>7.3f}s {status:<8}"
            )
        else:
            print(
                f"#{c['cycle']:<5} {route:<30} "
                f"{t['sam3_wall_s']:>6.3f}s {t['rgbd_localize_s']:>6.3f}s "
                f"{t['ik_plan_s']:>5.3f}s {t['motion_s']:>7.3f}s "
                f"{t['verify_s']:>6.3f}s {t['cycle_total_s']:>7.3f}s {status:<8}"
            )
    print("-" * len(hdr))
    bg_events = report.get("background_analysis_events") or []
    if bg_events:
        bg_new_total = sum(int(ev.get("new_items_added", 0)) for ev in bg_events)
        bg_qwen_total = sum(float(ev.get("qwen_wall_s", 0.0)) for ev in bg_events)
        print(
            f"Background async Qwen runs  : {len(bg_events)} run(s), "
            f"+{bg_new_total} new item(s) classified in background ({bg_qwen_total:.2f}s hidden)"
        )
    if report.get("final_return_s", 0.0) > 0.0:
        print(f"Final return to q_start     : {report['final_return_s']:.3f} s")
    print(
        f"Total wall time: {report['session_total_s']:.3f} s | "
        f"Items sorted: {report['items_sorted']} | Remaining: {report['items_remaining']}"
    )
    print("======================================================================\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["probe", "real"], default="probe")
    p.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/sorting"))
    p.add_argument("--sam3-url", type=str, default="http://192.168.55.1:8765")
    p.add_argument(
        "--camera-url",
        type=str,
        default=None,
        help=(
            "Optional Thor remote camera HTTP URL (default: auto-use local USB RealSense when "
            "detected, otherwise http://192.168.55.1:8766; pass '' to force local USB RealSense)."
        ),
    )
    p.add_argument(
        "--use-qwen",
        action="store_true",
        help="Enable Thor Qwen3.5-9B (:8767) open-vocabulary recognition & box routing (bypasses DEFAULT_SORT_RULES)",
    )
    p.add_argument("--qwen-url", type=str, default=DEFAULT_QWEN_SERVER_URL)
    p.add_argument(
        "--vlm-instruction",
        type=str,
        default="",
        help="Optional natural-language sorting instruction passed to Qwen3.5-9B when --use-qwen is active.",
    )
    p.add_argument(
        "--box-prompt",
        action="append",
        default=None,
        help="Repeatable box SAM 3 prompt override for --use-qwen: 'box_key:prompt1,prompt2'",
    )
    p.add_argument(
        "--box-desc",
        action="append",
        default=None,
        help="Repeatable box semantic description override for --use-qwen: 'box_key:description'",
    )
    p.add_argument("--use-graspgen", action="store_true", help="Enable Thor GraspGen 6-DoF grasp planning (:8768)")
    p.add_argument("--graspgen-url", type=str, default="http://192.168.55.1:8768")
    p.add_argument(
        "--min-lift-force-n",
        type=float,
        default=5.0,
        help="Abort transit & retry immediately if gripper |force_n| < threshold at lift (<=0 disables)",
    )
    p.add_argument(
        "--no-async-qwen",
        action="store_true",
        help="Disable background change-triggered SAM 3 + Qwen3.5-9B analysis during motion (use legacy synchronous scans).",
    )
    p.add_argument(
        "--continuous",
        action="store_true",
        help=(
            "Continuous watch mode: stay parked at OBSERVE_POSE_Q after clearing the table while "
            "the background analyzer monitors for newly placed items and resumes sorting automatically."
        ),
    )
    p.add_argument(
        "--idle-timeout-s",
        type=float,
        default=0.0,
        help="In --continuous mode, auto-exit after this many idle seconds on an empty table (<=0 = wait until Ctrl+C).",
    )
    p.add_argument(
        "--bg-poll-interval-s",
        type=float,
        default=0.20,
        help="Background Level-1 RGB-D change-detection poll interval (s).",
    )
    p.add_argument(
        "--bg-stable-s",
        type=float,
        default=0.35,
        help="Minimum settling duration (s) for a newly placed tabletop item before triggering background Qwen.",
    )
    p.add_argument(
        "--fast-chain",
        action="store_true",
        help=(
            "Trust lift gripper force check and skip mid-cycle SAM 3 verify between known static "
            "items (0.0 s verify pause between items; performs 1 final check at OBSERVE_POSE_Q after last item)."
        ),
    )
    p.add_argument(
        "--sort-rule",
        action="append",
        default=None,
        help="Repeatable rule: 'item1,item2 -> box_key:box_prompt1,box_prompt2'",
    )
    p.add_argument("--grip-max-lead-mm", type=float, default=3.5)
    p.add_argument("--grip-vel-mm-s", type=float, default=120.0)
    p.add_argument("--max-joint-speed", type=float, default=1.20)
    p.add_argument(
        "--return-speed",
        type=float,
        default=0.55,
        help="Independent slower joint speed (rad/s) for returning to the fixed end park pose.",
    )
    p.add_argument(
        "--speed-scale",
        type=float,
        default=0.60,
        help="Time scale for motion segment minimum durations and holds (<1.0 = faster).",
    )
    p.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Maximum sorting cycles (default: 30 in finite mode, 0 = unlimited in --continuous mode).",
    )
    p.add_argument("--max-consecutive-failures", type=int, default=5)
    p.add_argument(
        "--fixed-table-z",
        type=float,
        default=-0.0010,
        help="Calibrated physical white tabletop surface Z in base frame (m; probed 2026-12-10).",
    )
    p.add_argument(
        "--auto-table-z",
        action="store_true",
        help="Estimate tabletop Z dynamically from depth instead of using --fixed-table-z.",
    )
    p.add_argument(
        "--gravity-sag-m",
        type=float,
        default=0.0050,
        help="Effective downward tip gravity sag compensation under ARM_FOLLOW_KP (m).",
    )
    p.add_argument("--no-return-start", action="store_true")
    p.add_argument("--go", action="store_true", help="Required arming flag for --mode=real")
    args = p.parse_args()

    fixed_table_z = None if args.auto_table_z else float(args.fixed_table_z)
    gravity_sag_m = max(0.0, float(args.gravity_sag_m))
    # Hard safety floor enforces z_tip_cmd >= fixed_table_z + effective_gravity_sag_z(xy),
    # scaling from 25% of gravity_sag_m near base (r <= 0.16 m) to 100% at far reach (r >= 0.46 m),
    # matching TABLE_TIP_MARGIN_M = 0.002 m in LiteArmSafetyAndIk.
    safety_table_z = (
        fixed_table_z - 0.0020
        if fixed_table_z is not None
        else -0.02
    )
    safety_gravity_sag_m = gravity_sag_m if fixed_table_z is not None else 0.0

    # Only pass custom box descriptions if explicitly specified by the user; otherwise
    # leave None so Qwen3.5-9B receives pure RGB-D physical dimensions with ZERO item priors!
    custom_box_descriptions: dict[str, str] | None = (
        _parse_key_values(args.box_desc, split_values=False) if args.box_desc else None
    )

    if args.use_qwen:
        # Open-vocabulary mode: SAM 3 discovers physical objects class-agnostically and
        # Qwen3.5-9B autonomously recognizes & routes each object without DEFAULT_SORT_RULES.
        rules: list[str] = []
        item_to_box: dict[str, str] = {p: "" for p in DEFAULT_OPEN_VOCAB_ITEM_PROMPTS}
        if args.sort_rule:
            _, parsed_boxes = _parse_sort_rules(args.sort_rule)
            box_prompts_by_key = dict(parsed_boxes)
        else:
            box_prompts_by_key = dict(DEFAULT_BOX_PROMPTS)
        if args.box_prompt:
            box_prompts_by_key.update(_parse_key_values(args.box_prompt, split_values=True))
    else:
        rules = args.sort_rule if args.sort_rule else list(DEFAULT_SORT_RULES)
        item_to_box, box_prompts_by_key = _parse_sort_rules(rules)

    t_session0 = time.perf_counter()
    session_tag = time.strftime("%Y%m%d_%H%M%S")
    # Every run writes its artifacts into its own timestamped subdirectory.
    session_dir = args.out_dir / session_tag
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_hw0 = time.perf_counter()
    hw = probe_hardware_readonly(realsense_serial=None)
    print("[sort-live] Hardware probe:")
    print(json.dumps(hw, indent=2, ensure_ascii=False))

    ctrl = PickPlaceBoxController(
        config_dir=args.config_dir,
        skip_safety_setup=True,
        table_z_m=safety_table_z,
        gravity_sag_z_m=gravity_sag_m,
        safety_gravity_sag_z_m=safety_gravity_sag_m,
        motion_time_scale=float(args.speed_scale),
        max_joint_speed_rad_s=args.max_joint_speed,
        sam3_url=args.sam3_url,
        qwen_url=(args.qwen_url if args.use_qwen else None),
        graspgen_url=(args.graspgen_url if args.use_graspgen else None),
    )
    hard_floor_near = ctrl.safety.min_allowed_tip_z((0.0, GRAVITY_SAG_R_NEAR_M))
    hard_floor_far = ctrl.safety.min_allowed_tip_z((0.0, GRAVITY_SAG_R_FAR_M))
    print(
        f"[sort-live] Tabletop calibration: fixed_table_z={fixed_table_z}m, "
        f"gravity_sag={gravity_sag_m*1000:.1f}mm (radial), "
        f"hard_tip_floor={hard_floor_near:+.4f}..{hard_floor_far:+.4f}m | "
        f"speed: vmax={args.max_joint_speed:.2f}rad/s scale={ctrl.motion_time_scale:.2f} grip_v={args.grip_vel_mm_s:.0f}mm/s",
        flush=True,
    )
    health = ctrl.sam3_client.health()
    print(f"[sort-live] Thor SAM 3 healthy: {health}")
    if ctrl.qwen_client is not None:
        qwen_health = ctrl.qwen_client.health()
        print(f"[sort-live] Thor Qwen3.5-9B healthy: {qwen_health}")
        print(
            f"[sort-live] Open-vocab routing active (NO DEFAULT_SORT_RULES) | "
            f"boxes={list(box_prompts_by_key.keys())}"
            + (f" | instruction={args.vlm_instruction!r}" if args.vlm_instruction.strip() else ""),
            flush=True,
        )
    if ctrl.graspgen_client is not None:
        gg_health = ctrl.graspgen_client.health()
        print(f"[sort-live] Thor GraspGen healthy: {gg_health}")

    def _close_clients() -> None:
        if ctrl.sam3_client is not None:
            ctrl.sam3_client.close()
        if ctrl.qwen_client is not None:
            ctrl.qwen_client.close()
        if ctrl.graspgen_client is not None:
            ctrl.graspgen_client.close()

    if args.camera_url is None:
        cam_url_eff = "" if hw.get("realsense_devices") else "http://192.168.55.1:8766"
    else:
        cam_url_eff = str(args.camera_url).strip()

    if cam_url_eff:
        print(f"[sort-live] Using remote Thor camera at {cam_url_eff}", flush=True)
        cam: Any = RemoteThorCameraDevice(cam_url_eff)
    else:
        cam = RealSenseCameraDevice(config_dir=args.config_dir)
        print(f"[sort-live] Using local USB RealSense camera (config={args.config_dir})", flush=True)
    cam.connect()
    ctrl.cal.camera.validate_camera_match(live_serial=cam.camera_serial, live_k=cam.k_matrix)

    if args.mode == "probe":
        try:
            meas = cam.get_measurements()
            rgb = np.asarray(meas[OVERHEAD_CAM], dtype=np.uint8)
            dep = np.asarray(meas[OVERHEAD_CAM_DEPTH], dtype=np.float32)
        finally:
            cam.close()
        q_live = np.asarray(hw["litearm"]["q_rad"], dtype=np.float64) if hw["litearm"].get("connected") else None
        items, boxes, pstats = detect_items_and_boxes_rgbd_with_stats(
            rgb,
            dep,
            ctrl.cal.camera,
            sam3_client=ctrl.sam3_client,
            graspgen_client=None if ctrl.qwen_client is not None else ctrl.graspgen_client,
            box_prompts_by_key=box_prompts_by_key,
            item_prompt_to_box=item_to_box,
            require_sam3=True,
            safety=ctrl.safety,
            q_arm=q_live,
            fixed_table_z_m=fixed_table_z,
        )
        session_dir.mkdir(parents=True, exist_ok=True)
        if ctrl.qwen_client is not None:
            raw_n = len(items)
            probe_box_themes: dict[str, str] = {}
            items, qwen_s, som_rgb = classify_items_with_qwen(
                rgb,
                items,
                boxes,
                ctrl.qwen_client,
                box_descriptions=custom_box_descriptions,
                user_instruction=args.vlm_instruction or None,
                box_themes_out=probe_box_themes,
            )
            if som_rgb is not None:
                som_path = session_dir / f"som_vlm_probe_{session_tag}.png"
                cv2.imwrite(str(som_path), cv2.cvtColor(som_rgb, cv2.COLOR_RGB2BGR))
                print(
                    f"[sort-live] Qwen3.5-9B open-vocab classified {len(items)}/{raw_n} object(s) "
                    f"in {qwen_s:.3f}s (SoM saved: {som_path})",
                    flush=True,
                )
            if probe_box_themes:
                print(
                    f"[sort-live] Qwen3.5-9B autonomous box themes: {probe_box_themes}",
                    flush=True,
                )
            gg_probe_s = 0.0
            if ctrl.graspgen_client is not None and items:
                enriched: list[DetectedItem] = []
                for it in items:
                    it_gg, gg_dt = enrich_item_with_graspgen(
                        it, dep, ctrl.cal.camera, ctrl.graspgen_client
                    )
                    gg_probe_s += gg_dt
                    enriched.append(it_gg)
                items = enriched
            pstats = replace(
                pstats,
                qwen_wall_s=round(qwen_s, 4),
                graspgen_wall_s=round(pstats.graspgen_wall_s + gg_probe_s, 4),
                total_s=round(pstats.total_s + qwen_s + gg_probe_s, 4),
            )
        preview_path = session_dir / f"probe_{session_tag}.png"
        probe_title = "SORTING PROBE (sam3+qwen3.5)" if ctrl.qwen_client is not None else "SORTING PROBE (sam3)"
        cv2.imwrite(
            str(preview_path),
            _annotate_sorting_scene(rgb, items, boxes, ctrl.cal.camera, title=probe_title),
        )
        print(f"[sort-live] Detected {len(boxes)} box(es): {list(boxes.keys())}")
        for bk, bx in boxes.items():
            print(f"  BOX {bk:10s}: xy=({bx.center_base[0]:.3f},{bx.center_base[1]:.3f}) rim_z={bx.rim_z_m:.3f}m span={tuple(round(v,3) for v in bx.span_xy_m)}")
        print(
            f"[sort-live] Detected {len(items)} item(s) "
            f"(sam3={pstats.sam3_wall_s:.3f}s, qwen={pstats.qwen_wall_s:.3f}s, "
            f"graspgen={pstats.graspgen_wall_s:.3f}s, rgbd={pstats.rgbd_localize_s:.3f}s):"
        )
        all_ok = len(items) > 0
        q_in = q_live
        probe_placed_drops: dict[str, list[PlacedBoxDrop]] = {}
        probe_placed_z: dict[str, float] = {}
        for idx, it in enumerate(items):
            bx = boxes.get(it.target_box_key)
            vlm_info = (
                f" | VLM({it.vlm_category}, c={it.vlm_confidence:.2f})"
                if it.vlm_category
                else ""
            )
            gg_info = ""
            if it.graspgen_candidates:
                c0 = it.graspgen_candidates[0]
                gg_info = (
                    f" | GG({len(it.graspgen_candidates)} cands: "
                    f"conf={c0.confidence:.2f} tilt={c0.tilt_deg:.1f}deg "
                    f"pad={[round(float(v), 4) for v in c0.pad_pos_ref]})"
                )
            else:
                gg_info = f" | src={it.grasp_source}"
            print(
                f"  ITEM #{idx}: {it.label:18s} -> {it.target_box_key:10s} "
                f"xy=({it.center_base[0]:.3f},{it.center_base[1]:.3f}) "
                f"h={it.height_m*100:.1f}cm w=({it.width_minor_m*100:.1f}x{it.width_major_m*100:.1f})cm "
                f"yaw={np.rad2deg(it.grasp_yaw_rad):.1f}deg{vlm_info}{gg_info}"
            )
            if bx is None or q_live is None:
                print(f"    -> CANNOT PLAN (missing box {it.target_box_key!r} or arm)")
                all_ok = False
                continue
            reserve_thin = any(
                other.target_box_key == bx.label and is_long_lying_for_box(other, bx)
                for other in items[idx + 1 :]
            )
            t0 = time.perf_counter()
            try:
                plan = ctrl.plan_pick_and_place(
                    it,
                    bx,
                    q_start=q_in,
                    end_at_unfold=True,
                    placed_drops=probe_placed_drops.get(bx.label, ()),
                    reserve_strip_for_thin=reserve_thin,
                    placed_max_top_z_m=probe_placed_z.get(bx.label, 0.0),
                )
                probe_placed_drops.setdefault(bx.label, []).append(
                    PlacedBoxDrop(
                        xy=plan.drop_target_xy,
                        quadrants=plan.drop_quadrants,
                        is_thin=is_slender_thin_item(it),
                        footprint_xy=plan.drop_footprint_xy,
                    )
                )
                probe_placed_z[bx.label] = max(probe_placed_z.get(bx.label, 0.0), float(it.top_z_m))
                q_in = plan.q_post_place
                print(
                    f"    -> SAFE in {time.perf_counter()-t0:.3f}s! "
                    f"plan_src={plan.grasp_source}(conf={plan.grasp_confidence:.2f}) "
                    f"drop=({plan.drop_target_xy[0]:.3f},{plan.drop_target_xy[1]:.3f}) "
                    f"slot={plan.drop_slot_kind}(Q={[q + 1 for q in sorted(plan.drop_quadrants)]}) "
                    f"grip_closed={plan.grip_norm_closed:.2f} skip_entry={plan.skip_unfold_entry} skip_exit={plan.skip_unfold_exit}"
                )
            except Exception as exc:  # noqa: BLE001
                print(f"    -> PLAN FAIL: {exc}")
                all_ok = False
        print(f"[sort-live] Saved preview: {preview_path}")
        _close_clients()
        return 0 if all_ok else 1

    if not args.go:
        cam.close()
        _close_clients()
        print("[sort-live] Refusing live motor execution without --go.")
        return 2

    session_dir.mkdir(parents=True, exist_ok=True)
    follower = LiteArmRealFollowerDevice(
        safety=ctrl.safety,
        enable_motion=True,
        grip_kp=90.0,
        grip_kd=2.0,
        grip_max_vel_mm_s=float(args.grip_vel_mm_s),
        grip_max_lead_mm=float(args.grip_max_lead_mm),
    )
    try:
        follower.connect()
    except Exception:
        cam.close()
        _close_clients()
        raise
    hw_init_s = time.perf_counter() - t_hw0

    dl = create_real_device_layer(follower, control_period_seconds=CONTROL_PERIOD_S)
    all_frames: list[tuple[np.ndarray, str]] = []
    cycles_report: list[dict[str, Any]] = []
    items_sorted = 0
    items_remaining = 0
    consecutive_misses = 0
    unresolved_aborted_items: list[dict[str, Any]] = []
    final_return_s = 0.0
    moved_any = False
    last_table_z_m = float(fixed_table_z) if fixed_table_z is not None else 0.0
    known_boxes: dict[str, DetectedBox] = {}
    vlm_semantic_cache: list[dict[str, Any]] = []
    vlm_box_history: dict[str, list[str]] = {}
    vlm_box_themes: dict[str, str] = {}
    placed_drops_by_box: dict[str, list[PlacedBoxDrop]] = {}
    placed_max_z_by_box: dict[str, float] = {}
    cached_scan: tuple[np.ndarray, np.ndarray, list[DetectedItem], dict[str, DetectedBox], Any, float] | None = None
    session_error = ""

    async_bg_enabled = bool((args.use_qwen and not args.no_async_qwen) or args.continuous)
    max_items_limit = (
        int(args.max_items)
        if args.max_items is not None
        else (0 if args.continuous else 30)
    )
    world_state: SharedWorldState | None = SharedWorldState() if async_bg_enabled else None
    bg_analyzer: BackgroundSceneAnalyzer | None = None

    def _item_inside_boxes(it: DetectedItem, box_map: dict[str, DetectedBox]) -> bool:
        cx, cy = float(it.center_base[0]), float(it.center_base[1])
        for bx in box_map.values():
            if bx.mask_bool is not None:
                bh, bw = bx.mask_bool.shape[:2]
                if it.mask_bool is not None and it.mask_bool.shape == (bh, bw):
                    area = max(1, int(np.count_nonzero(it.mask_bool)))
                    if int(np.count_nonzero(it.mask_bool & bx.mask_bool)) >= int(0.40 * area):
                        return True
                    continue
                u = int(np.clip(round(it.centroid_uv[0]), 0, bw - 1))
                v = int(np.clip(round(it.centroid_uv[1]), 0, bh - 1))
                if bool(bx.mask_bool[v, u]):
                    return True
                continue
            if (
                abs(cx - float(bx.center_base[0])) < 0.54 * bx.span_xy_m[0]
                and abs(cy - float(bx.center_base[1])) < 0.54 * bx.span_xy_m[1]
            ):
                return True
        return False

    def _merge_boxes_and_filter(
        det_items: list[DetectedItem], det_boxes: dict[str, DetectedBox]
    ) -> tuple[list[DetectedItem], dict[str, DetectedBox]]:
        # Boxes remain stationary during a session; keep known box footprints so filled boxes
        # still exclude already-placed items even if SAM 3 temporarily misses a full box.
        merged_boxes = dict(known_boxes)
        merged_boxes.update(det_boxes)
        known_boxes.update(det_boxes)
        filtered = [it for it in det_items if not _item_inside_boxes(it, merged_boxes)]
        return filtered, merged_boxes

    def _scan_and_route(
        rgb_img: np.ndarray,
        dep_img: np.ndarray,
        q_arm_vec: np.ndarray,
        tag: str,
        *,
        allow_qwen: bool = True,
        skip_boxes_if_known: bool = False,
        cache_radius_m: float = 0.045,
        use_world_state: bool = False,
    ) -> tuple[list[DetectedItem], dict[str, DetectedBox], Any, list[dict[str, Any]], dict[str, list[str]], dict[str, str]]:
        # SAM 3 detection only; GraspGen runs lazily on ONLY the single next target item.
        if use_world_state and world_state is not None:
            cache_buf, hist_buf, themes_buf, boxes_snap = world_state.snapshot_cache_context()
            pre_cache_len = len(cache_buf)
            active_box_prompts = {} if (skip_boxes_if_known and boxes_snap) else box_prompts_by_key
        else:
            cache_buf = vlm_semantic_cache
            hist_buf = vlm_box_history
            themes_buf = vlm_box_themes
            boxes_snap = known_boxes
            pre_cache_len = len(cache_buf)
            active_box_prompts = {} if (skip_boxes_if_known and known_boxes) else box_prompts_by_key

        # On verify scans in open-vocab mode, use 5 fast core prompts (~0.9 s SAM 3)
        active_item_prompts = (
            {p: "" for p in ("small object", "object", "item", "pen", "bottle")}
            if (args.use_qwen and not allow_qwen)
            else item_to_box
        )
        det_items, det_boxes, stats = detect_items_and_boxes_rgbd_with_stats(
            rgb_img,
            dep_img,
            ctrl.cal.camera,
            sam3_client=ctrl.sam3_client,
            graspgen_client=None,
            box_prompts_by_key=active_box_prompts,
            item_prompt_to_box=active_item_prompts,
            require_sam3=True,
            safety=ctrl.safety,
            q_arm=q_arm_vec,
            fixed_table_z_m=fixed_table_z,
        )
        if use_world_state and world_state is not None:
            merged_boxes = dict(boxes_snap)
            merged_boxes.update(det_boxes)
            det_items = [it for it in det_items if not _item_inside_boxes(it, merged_boxes)]
            det_boxes = merged_boxes
        else:
            det_items, det_boxes = _merge_boxes_and_filter(det_items, det_boxes)

        if ctrl.qwen_client is not None and det_items:
            raw_n = len(det_items)
            det_items, qwen_s, som_rgb = classify_items_with_qwen(
                rgb_img,
                det_items,
                det_boxes,
                ctrl.qwen_client,
                box_descriptions=custom_box_descriptions,
                user_instruction=args.vlm_instruction or None,
                semantic_cache=cache_buf,
                box_history=hist_buf,
                box_themes_out=themes_buf,
                cache_radius_m=cache_radius_m,
                allow_vlm_call=allow_qwen,
            )
            if som_rgb is not None:
                som_path = session_dir / f"som_vlm_{session_tag}_{tag}.png"
                cv2.imwrite(str(som_path), cv2.cvtColor(som_rgb, cv2.COLOR_RGB2BGR))
                summary_str = ", ".join(
                    f"{it.label}[{it.vlm_category}]->{it.target_box_key}({it.vlm_confidence:.2f})"
                    for it in det_items
                )
                print(
                    f"[sort-live] Qwen3.5-9B ({tag}) classified {len(det_items)}/{raw_n} item(s) "
                    f"in {qwen_s:.3f}s: {summary_str or '(all skipped)'}",
                    flush=True,
                )
                if themes_buf:
                    print(
                        f"[sort-live] Qwen3.5-9B autonomous box themes: {themes_buf}",
                        flush=True,
                    )
            stats = replace(
                stats,
                qwen_wall_s=round(qwen_s, 4),
                total_s=round(stats.total_s + qwen_s, 4),
            )
        delta_cache = cache_buf[pre_cache_len:] if use_world_state else []
        return det_items, det_boxes, stats, delta_cache, hist_buf, themes_buf

    try:
        if async_bg_enabled and world_state is not None:
            print(
                f"[sort-live] Background async Qwen + Express mode ACTIVE "
                f"(continuous={bool(args.continuous)}, idle_timeout={args.idle_timeout_s:.1f}s, "
                f"poll={args.bg_poll_interval_s:.2f}s, settle={args.bg_stable_s:.2f}s)",
                flush=True,
            )
            # 1. Initial unobstructed full scan at session start
            meas_arm0 = follower.get_measurements()
            q_init_scan = np.array(
                [float(meas_arm0[JOINT_POSITION_KEYS[j]]) for j in ARM_JOINTS], dtype=np.float64
            )
            t_cap0 = time.perf_counter()
            ts_init_frame = time.monotonic()
            meas_cam0 = cam.get_measurements()
            rgb0 = np.asarray(meas_cam0[OVERHEAD_CAM], dtype=np.uint8)
            dep0 = np.asarray(meas_cam0[OVERHEAD_CAM_DEPTH], dtype=np.float32)
            init_capture_s = time.perf_counter() - t_cap0
            init_items, init_boxes, init_pstats, init_delta_cache, init_hist, init_themes = _scan_and_route(
                rgb0,
                dep0,
                q_init_scan,
                tag="c01_scan",
                allow_qwen=bool(ctrl.qwen_client is not None),
                skip_boxes_if_known=False,
                cache_radius_m=0.045,
                use_world_state=True,
            )
            world_state.seed_from_scan(
                rgb0,
                dep0,
                init_items,
                init_boxes,
                captured_at=ts_init_frame,
                tag="initial",
                new_cache_entries=init_delta_cache,
                new_box_history=init_hist,
                new_box_themes=init_themes,
            )
            pending_initial_timing: tuple[float, Any] | None = (init_capture_s, init_pstats)
            need_clear_check = False

            # 2. Launch dedicated background change-triggered SAM 3 + Qwen analyzer
            if init_items or args.continuous:
                owned_extra_closers: list[Any] = []
                if cam_url_eff:
                    bg_cam_client = SAM3RemoteClient(cam_url_eff, timeout_s=10.0)
                    owned_extra_closers.append(bg_cam_client.close)

                    def _bg_capture_rgbd() -> tuple[np.ndarray, np.ndarray]:
                        r_img, d_img = bg_cam_client.camera_frame(include_depth=True, jpeg_quality=88)
                        if d_img is None:
                            raise RuntimeError("Background Thor camera returned empty depth frame")
                        return r_img, d_img
                else:
                    def _bg_capture_rgbd() -> tuple[np.ndarray, np.ndarray]:
                        m = cam.get_measurements()
                        return (
                            np.asarray(m[OVERHEAD_CAM], dtype=np.uint8),
                            np.asarray(m[OVERHEAD_CAM_DEPTH], dtype=np.float32),
                        )

                bg_sam3_client = SAM3RemoteClient(args.sam3_url, timeout_s=15.0)
                bg_qwen_client = (
                    QwenVLMRemoteClient(args.qwen_url, timeout_s=90.0)
                    if ctrl.qwen_client is not None
                    else None
                )
                bg_graspgen_client = (
                    GraspGenRemoteClient(args.graspgen_url, timeout_s=15.0)
                    if ctrl.graspgen_client is not None
                    else None
                )
                bg_analyzer = BackgroundSceneAnalyzer(
                    state=world_state,
                    cal=ctrl.cal.camera,
                    safety=ctrl.safety,
                    capture_rgbd_fn=_bg_capture_rgbd,
                    get_q_arm_fn=lambda: follower.current_arm_target_q,
                    sam3_client=bg_sam3_client,
                    qwen_client=bg_qwen_client,
                    graspgen_client=bg_graspgen_client,
                    item_prompt_to_box=item_to_box,
                    box_prompts_by_key=box_prompts_by_key,
                    fixed_table_z_m=fixed_table_z,
                    custom_box_descriptions=custom_box_descriptions,
                    vlm_instruction=args.vlm_instruction or None,
                    session_dir=session_dir,
                    session_tag=session_tag,
                    session_t0=t_session0,
                    poll_interval_s=float(args.bg_poll_interval_s),
                    min_stable_s=float(args.bg_stable_s),
                    owns_clients=True,
                    owned_extra_closers=owned_extra_closers,
                )
                bg_analyzer.lock_initial_static_border(
                    rgb0, dep0, q_init_scan, known_boxes=init_boxes, known_items=init_items
                )
                bg_analyzer.start()

            cycle_idx = 0
            while max_items_limit <= 0 or cycle_idx < max_items_limit:
                cycle_idx += 1
                t_cyc0 = time.perf_counter()

                queued_entries, boxes = world_state.get_ready_items_snapshot()
                if not queued_entries:
                    # Move arm to clear OBSERVE_POSE_Q so overhead view is completely unobstructed
                    q_cur_idle = follower.current_arm_target_q
                    if moved_any and float(np.max(np.abs(q_cur_idle - OBSERVE_POSE_Q))) > 0.05:
                        print(
                            "[sort-live] Queue empty; moving to clear OBSERVE_POSE_Q to check for new/occluded items.",
                            flush=True,
                        )
                        ctrl.move_to_pose(
                            dl,
                            OBSERVE_POSE_Q,
                            grip_norm=1.0,
                            initial_q_cmd=q_cur_idle,
                            label="clear_observe",
                            platform_z_m=last_table_z_m + ctrl.gravity_sag_z_m,
                        )
                        time.sleep(max(0.10, 0.25 * ctrl.motion_time_scale))

                    if not args.continuous or bg_analyzer is None:
                        if bg_analyzer is not None and bg_analyzer.is_busy():
                            print(
                                "[sort-live] Waiting for in-flight background Qwen analysis to finish...",
                                flush=True,
                            )
                            bg_analyzer.wait_until_idle(timeout_s=12.0, stop_if_ready=True)
                    queued_entries, boxes = world_state.get_ready_items_snapshot()

                    if not queued_entries and need_clear_check and (not args.continuous or bg_analyzer is None):
                        # One unobstructed verification scan at OBSERVE_POSE_Q catches any item
                        # previously hidden behind the arm during the last drop.
                        t_vcap0 = time.perf_counter()
                        if bg_analyzer is not None:
                            with bg_analyzer.pause_for_main_scan():
                                q_clr = ctrl._read_q_arm(follower.get_measurements())
                                ts_clr = time.monotonic()
                                meas_clr = cam.get_measurements()
                                rgb_clr = np.asarray(meas_clr[OVERHEAD_CAM], dtype=np.uint8)
                                dep_clr = np.asarray(meas_clr[OVERHEAD_CAM_DEPTH], dtype=np.float32)
                                clr_items, clr_boxes, clr_pstats, clr_dcache, clr_hist, clr_themes = _scan_and_route(
                                    rgb_clr,
                                    dep_clr,
                                    q_clr,
                                    tag=f"c{cycle_idx:02d}_clear",
                                    allow_qwen=bool(ctrl.qwen_client is not None),
                                    skip_boxes_if_known=bool(world_state.known_boxes),
                                    cache_radius_m=0.055,
                                    use_world_state=True,
                                )
                        else:
                            q_clr = ctrl._read_q_arm(follower.get_measurements())
                            ts_clr = time.monotonic()
                            meas_clr = cam.get_measurements()
                            rgb_clr = np.asarray(meas_clr[OVERHEAD_CAM], dtype=np.uint8)
                            dep_clr = np.asarray(meas_clr[OVERHEAD_CAM_DEPTH], dtype=np.float32)
                            clr_items, clr_boxes, clr_pstats, clr_dcache, clr_hist, clr_themes = _scan_and_route(
                                rgb_clr,
                                dep_clr,
                                q_clr,
                                tag=f"c{cycle_idx:02d}_clear",
                                allow_qwen=bool(ctrl.qwen_client is not None),
                                skip_boxes_if_known=bool(world_state.known_boxes),
                                cache_radius_m=0.055,
                                use_world_state=True,
                            )
                        clear_cap_s = time.perf_counter() - t_vcap0
                        world_state.seed_from_scan(
                            rgb_clr,
                            dep_clr,
                            clr_items,
                            clr_boxes,
                            captured_at=ts_clr,
                            tag="clear_check",
                            new_cache_entries=clr_dcache,
                            new_box_history=clr_hist,
                            new_box_themes=clr_themes,
                        )
                        clear_path = session_dir / f"sort_{session_tag}_c{cycle_idx:02d}_clear.png"
                        cv2.imwrite(
                            str(clear_path),
                            _annotate_sorting_scene(
                                rgb_clr, clr_items, clr_boxes, ctrl.cal.camera, title=f"CLEAR CHECK #{cycle_idx}"
                            ),
                        )
                        all_frames.append((rgb_clr, f"CLEAR CHECK #{cycle_idx} ({len(clr_items)} left)"))
                        need_clear_check = False
                        if clr_items:
                            pending_initial_timing = (clear_cap_s, clr_pstats)
                        queued_entries, boxes = world_state.get_ready_items_snapshot()

                    if not queued_entries:
                        items_remaining = 0
                        if not args.continuous:
                            if unresolved_aborted_items:
                                print(
                                    f"[sort-live] WARNING Cycle #{cycle_idx}: 0 items remaining "
                                    f"(background analyzer idle), but {len(unresolved_aborted_items)} "
                                    f"previously aborted item(s) were never re-grasped: {unresolved_aborted_items}.",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[sort-live] Cycle #{cycle_idx}: tabletop sorted & cleared "
                                    "(0 items remaining; background analyzer idle).",
                                    flush=True,
                                )
                            break

                        # Mode A (--continuous): stand by at OBSERVE_POSE_Q until background analyzer discovers new item
                        print(
                            "[sort-live] Tabletop clear; standing by at OBSERVE_POSE_Q for new items "
                            + (
                                f"(idle timeout={args.idle_timeout_s:.1f}s, Ctrl+C to stop)..."
                                if args.idle_timeout_s > 0.0
                                else "(Ctrl+C to stop)..."
                            ),
                            flush=True,
                        )
                        idle_since = time.monotonic()
                        timed_out = False
                        try:
                            while True:
                                if world_state.wait_for_ready_or_timeout(0.5):
                                    break
                                if (
                                    args.idle_timeout_s > 0.0
                                    and (time.monotonic() - idle_since) >= float(args.idle_timeout_s)
                                    and (bg_analyzer is None or not bg_analyzer.is_analyzing())
                                ):
                                    print(
                                        f"[sort-live] Continuous mode idle timeout ({args.idle_timeout_s:.1f}s) reached.",
                                        flush=True,
                                    )
                                    timed_out = True
                                    break
                        except KeyboardInterrupt:
                            print("[sort-live] Continuous watch stopped cleanly by user (Ctrl+C).", flush=True)
                            timed_out = True
                        if timed_out:
                            break
                        queued_entries, boxes = world_state.get_ready_items_snapshot()
                        if not queued_entries:
                            continue
                        t_cyc0 = time.perf_counter()

                # Pick tall standing objects (>= 10 cm, e.g. bottles) before low flat items
                # so the forearm never sweeps into a standing bottle while descending for a pen.
                queued_entries = sorted(
                    queued_entries,
                    key=lambda e: (0 if float(e.item.height_m) >= 0.10 else 1, -float(e.item.score)),
                )
                items_remaining = len(queued_entries)
                items = [e.item for e in queued_entries]
                if pending_initial_timing is not None:
                    capture_s, pstats = pending_initial_timing
                    pending_initial_timing = None
                    reused_scan = False
                else:
                    capture_s = 0.0
                    pstats = None
                    reused_scan = True

                # Express planning: yield background thread briefly during IK/GraspGen so main
                # thread gets zero Python GIL / Thor GPU contention between consecutive picks.
                t_ik0 = time.perf_counter()
                gg_lazy_s = 0.0
                target_entry: QueuedSceneItem = queued_entries[0]
                target_item = target_entry.item
                target_box: DetectedBox | None = None
                plan = None
                plan_errors: list[str] = []
                if bg_analyzer is not None:
                    bg_analyzer.set_main_gpu_busy(True)
                try:
                    for idx_cand, entry in enumerate(queued_entries):
                        cand = entry.item
                        bx = boxes.get(cand.target_box_key)
                        if bx is None:
                            plan_errors.append(f"{cand.label}: missing box {cand.target_box_key!r}")
                            continue
                        if (
                            ctrl.graspgen_client is not None
                            and not cand.graspgen_candidates
                            and cand.grasp_source == "pca"
                        ):
                            cand, gg_dt = enrich_item_with_graspgen(
                                cand, entry.depth_m, ctrl.cal.camera, ctrl.graspgen_client
                            )
                            gg_lazy_s += gg_dt
                            entry.item = cand
                            items[idx_cand] = cand
                        reserve_thin = any(
                            i_other != idx_cand
                            and other.target_box_key == bx.label
                            and is_long_lying_for_box(other, bx)
                            for i_other, other in enumerate(items)
                        )
                        keep_unfold_chain = len(queued_entries) > 1
                        try:
                            plan = ctrl.plan_pick_and_place(
                                cand,
                                bx,
                                q_start=follower.current_arm_target_q,
                                q_return=None if keep_unfold_chain else OBSERVE_POSE_Q,
                                end_at_unfold=keep_unfold_chain,
                                placed_drops=placed_drops_by_box.get(bx.label, ()),
                                reserve_strip_for_thin=reserve_thin,
                                placed_max_top_z_m=placed_max_z_by_box.get(bx.label, 0.0),
                            )
                            target_entry = entry
                            target_item = cand
                            target_box = bx
                            break
                        except Exception as exc:  # noqa: BLE001
                            plan_errors.append(f"{cand.label}->{cand.target_box_key}: {exc}")
                finally:
                    if bg_analyzer is not None:
                        bg_analyzer.set_main_gpu_busy(False)
                ik_s = max(0.0, (time.perf_counter() - t_ik0) - gg_lazy_s)
                last_table_z_m = float(target_item.table_z_m)

                before_path = session_dir / f"sort_{session_tag}_c{cycle_idx:02d}_before.png"
                cv2.imwrite(
                    str(before_path),
                    _annotate_sorting_scene(
                        target_entry.rgb, items, boxes, ctrl.cal.camera, title=f"SORT #{cycle_idx} BEFORE ({target_entry.source_tag})"
                    ),
                )

                if plan is None or target_box is None:
                    err_msg = "; ".join(plan_errors)
                    print(f"[sort-live] Cycle #{cycle_idx} PLANNING FAILED: {err_msg}", flush=True)
                    session_error = err_msg
                    break

                fg_sam3_s = 0.0 if (reused_scan or pstats is None) else float(pstats.sam3_wall_s)
                fg_qwen_s = 0.0 if (reused_scan or pstats is None) else float(pstats.qwen_wall_s)
                fg_rgbd_s = 0.0 if (reused_scan or pstats is None) else float(pstats.rgbd_localize_s)
                print(
                    f"[sort-live] Cycle #{cycle_idx} (express:{target_entry.source_tag}): "
                    f"{target_item.label}"
                    + (f"[{target_item.vlm_category}]" if target_item.vlm_category else "")
                    + f" ({target_item.center_base[0]:.3f},{target_item.center_base[1]:.3f}) "
                    f"-> {target_box.label} ({plan.drop_target_xy[0]:.3f},{plan.drop_target_xy[1]:.3f}) "
                    f"[{plan.drop_slot_kind}:Q={[q + 1 for q in sorted(plan.drop_quadrants)]}] | "
                    f"grasp={plan.grasp_source}(c={plan.grasp_confidence:.2f}) "
                    f"sam3={fg_sam3_s:.3f}s "
                    + (f"qwen={fg_qwen_s:.3f}s " if ctrl.qwen_client is not None else "")
                    + f"gg={gg_lazy_s:.3f}s ik={ik_s:.3f}s",
                    flush=True,
                )

                pick_xy = (float(target_item.center_base[0]), float(target_item.center_base[1]))
                world_state.set_active_pick(pick_xy)

                cycle_frames: list[tuple[np.ndarray, str]] = []
                banner = f"C{cycle_idx}: {target_item.label} -> {target_box.label}"

                def _on_frame(_m: dict, lbl: str) -> None:
                    rgb_f = cam.get_latest_rgb_fast()
                    if rgb_f is not None:
                        tag_f = f"{banner} | {lbl}"
                        cycle_frames.append((rgb_f, tag_f))
                        all_frames.append((rgb_f, tag_f))

                grip_log: dict[str, dict[str, float]] = {}

                def _on_phase(phase: str) -> None:
                    tel = follower.latest_gripper_telemetry
                    grip_log[phase] = tel
                    print(f"[sort-live]   phase {phase:14s} gripper={tel}", flush=True)

                def _check_lift_force() -> str | None:
                    return check_lift_grasp_telemetry(
                        follower.latest_gripper_telemetry,
                        min_lift_force_n=float(args.min_lift_force_n),
                        is_compressible=plan.is_compressible,
                    )

                picked_marked_at_lift = False

                def _on_lift_confirmed() -> None:
                    nonlocal picked_marked_at_lift
                    if not picked_marked_at_lift:
                        # Release active_pick_xy & record picked-zone watermark the moment
                        # the object is physically lifted off the table so background Qwen
                        # can immediately detect a new item placed in the same spot during
                        # the remaining ~5 s box transit & drop!
                        world_state.mark_item_picked(pick_xy, keep_semantic_cache=False)
                        picked_marked_at_lift = True

                t_mot0 = time.perf_counter()
                if hasattr(cam, "start_video_stream"):
                    cam.start_video_stream()
                try:
                    res = ctrl.execute_plan(
                        dl,
                        plan,
                        stage="full",
                        frame_callback=_on_frame,
                        phase_callback=_on_phase,
                        lift_abort_check=_check_lift_force,
                        lift_confirmed_callback=_on_lift_confirmed,
                        gripper_telemetry_fn=lambda: follower.latest_gripper_telemetry,
                        initial_q_cmd=follower.current_arm_target_q,
                    )
                    moved_any = True
                except Exception as exc:  # noqa: BLE001
                    world_state.set_active_pick(None)
                    session_error = str(exc)
                    print(f"[sort-live] Cycle #{cycle_idx} EXECUTION ERROR: {exc}", flush=True)
                    break
                finally:
                    if hasattr(cam, "stop_video_stream"):
                        cam.stop_video_stream()
                motion_s = time.perf_counter() - t_mot0

                if res.get("status") == "aborted_empty_grasp":
                    print(
                        f"[sort-live] Cycle #{cycle_idx}: EMPTY GRASP intercepted at lift "
                        f"({res.get('reason')}); re-localizing cleanly at OBSERVE_POSE_Q!",
                        flush=True,
                    )
                    unresolved_aborted_items.append(
                        {
                            "cycle": cycle_idx,
                            "item_label": target_item.label,
                            "pick_xy_m": [round(pick_xy[0], 4), round(pick_xy[1], 4)],
                            "reason": str(res.get("reason", "")),
                        }
                    )
                    consecutive_misses += 1
                    cycle_total_s = time.perf_counter() - t_cyc0
                    cycles_report.append(
                        {
                            "cycle": cycle_idx,
                            "source_tag": target_entry.source_tag,
                            "item_label": target_item.label,
                            "vlm_category": target_item.vlm_category,
                            "vlm_confidence": round(float(target_item.vlm_confidence), 3),
                            "target_box": target_box.label,
                            "pick_xy_m": [round(pick_xy[0], 4), round(pick_xy[1], 4)],
                            "drop_xy_m": [round(float(plan.drop_target_xy[0]), 4), round(float(plan.drop_target_xy[1]), 4)],
                            "gripper_telemetry": grip_log,
                            "removed_from_pick_spot": False,
                            "items_remaining_after": world_state.ready_count(),
                            "execution_result": res,
                            "artifacts": {"before": str(before_path), "after": ""},
                            "timing_s": {
                                "capture_s": round(capture_s, 4),
                                "sam3_wall_s": round(fg_sam3_s, 4),
                                "qwen_wall_s": round(fg_qwen_s, 4),
                                "graspgen_wall_s": round(gg_lazy_s, 4),
                                "rgbd_localize_s": round(fg_rgbd_s, 4),
                                "ik_plan_s": round(ik_s, 4),
                                "motion_s": round(motion_s, 4),
                                "verify_s": 0.0,
                                "cycle_total_s": round(cycle_total_s, 4),
                            },
                        }
                    )
                    if consecutive_misses >= int(args.max_consecutive_failures):
                        world_state.set_active_pick(None)
                        break
                    q_cur_ab = follower.current_arm_target_q
                    if float(np.max(np.abs(q_cur_ab - OBSERVE_POSE_Q))) > 0.05:
                        ctrl.move_to_pose(
                            dl,
                            OBSERVE_POSE_Q,
                            grip_norm=1.0,
                            initial_q_cmd=q_cur_ab,
                            label="abort_observe",
                            platform_z_m=target_item.table_z_m + ctrl.gravity_sag_z_m,
                        )
                        time.sleep(max(0.10, 0.25 * ctrl.motion_time_scale))
                    # Drop stale queue entry (keep semantic cache briefly in case object shifted slightly)
                    world_state.mark_item_picked(pick_xy, keep_semantic_cache=True)
                    t_rcap0 = time.perf_counter()
                    if bg_analyzer is not None:
                        with bg_analyzer.pause_for_main_scan():
                            q_ab = ctrl._read_q_arm(follower.get_measurements())
                            ts_ab = time.monotonic()
                            meas_ab = cam.get_measurements()
                            rgb_ab = np.asarray(meas_ab[OVERHEAD_CAM], dtype=np.uint8)
                            dep_ab = np.asarray(meas_ab[OVERHEAD_CAM_DEPTH], dtype=np.float32)
                            ab_items, ab_boxes, ab_pstats, ab_dcache, ab_hist, ab_themes = _scan_and_route(
                                rgb_ab,
                                dep_ab,
                                q_ab,
                                tag=f"c{cycle_idx:02d}_abort_rescan",
                                allow_qwen=bool(ctrl.qwen_client is not None),
                                skip_boxes_if_known=bool(world_state.known_boxes),
                                cache_radius_m=0.10,
                                use_world_state=True,
                            )
                    else:
                        q_ab = ctrl._read_q_arm(follower.get_measurements())
                        ts_ab = time.monotonic()
                        meas_ab = cam.get_measurements()
                        rgb_ab = np.asarray(meas_ab[OVERHEAD_CAM], dtype=np.uint8)
                        dep_ab = np.asarray(meas_ab[OVERHEAD_CAM_DEPTH], dtype=np.float32)
                        ab_items, ab_boxes, ab_pstats, ab_dcache, ab_hist, ab_themes = _scan_and_route(
                            rgb_ab,
                            dep_ab,
                            q_ab,
                            tag=f"c{cycle_idx:02d}_abort_rescan",
                            allow_qwen=bool(ctrl.qwen_client is not None),
                            skip_boxes_if_known=bool(world_state.known_boxes),
                            cache_radius_m=0.10,
                            use_world_state=True,
                        )
                    ab_cap_s = time.perf_counter() - t_rcap0
                    world_state.seed_from_scan(
                        rgb_ab,
                        dep_ab,
                        ab_items,
                        ab_boxes,
                        captured_at=ts_ab,
                        tag="abort_rescan",
                        new_cache_entries=ab_dcache,
                        new_box_history=ab_hist,
                        new_box_themes=ab_themes,
                    )
                    pending_initial_timing = (ab_cap_s, ab_pstats)
                    need_clear_check = False
                    continue

                # Express Mode completion: trust lift force guard, evict picked XY from semantic cache,
                # record drop slot, and chain immediately (0.000 s pause) to next queued / bg item!
                items_sorted += 1
                consecutive_misses = 0
                unresolved_aborted_items = [
                    ab
                    for ab in unresolved_aborted_items
                    if float(np.hypot(ab["pick_xy_m"][0] - pick_xy[0], ab["pick_xy_m"][1] - pick_xy[1])) >= 0.12
                ]
                need_clear_check = True
                placed_drops_by_box.setdefault(target_box.label, []).append(
                    PlacedBoxDrop(
                        xy=plan.drop_target_xy,
                        quadrants=plan.drop_quadrants,
                        is_thin=is_slender_thin_item(target_item),
                        footprint_xy=plan.drop_footprint_xy,
                    )
                )
                placed_max_z_by_box[target_box.label] = max(
                    placed_max_z_by_box.get(target_box.label, 0.0),
                    float(target_item.top_z_m),
                )
                if not picked_marked_at_lift:
                    world_state.mark_item_picked(pick_xy, keep_semantic_cache=False)
                items_remaining = world_state.ready_count()
                cycle_total_s = time.perf_counter() - t_cyc0

                cycles_report.append(
                    {
                        "cycle": cycle_idx,
                        "source_tag": target_entry.source_tag,
                        "item_label": target_item.label,
                        "vlm_category": target_item.vlm_category,
                        "vlm_confidence": round(float(target_item.vlm_confidence), 3),
                        "target_box": target_box.label,
                        "pick_xy_m": [round(pick_xy[0], 4), round(pick_xy[1], 4)],
                        "drop_xy_m": [round(float(plan.drop_target_xy[0]), 4), round(float(plan.drop_target_xy[1]), 4)],
                        "gripper_telemetry": grip_log,
                        "removed_from_pick_spot": True,
                        "items_remaining_after": items_remaining,
                        "execution_result": res,
                        "artifacts": {"before": str(before_path), "after": ""},
                        "timing_s": {
                            "capture_s": round(capture_s, 4),
                            "sam3_wall_s": round(fg_sam3_s, 4),
                            "qwen_wall_s": round(fg_qwen_s, 4),
                            "graspgen_wall_s": round(gg_lazy_s, 4),
                            "rgbd_localize_s": round(fg_rgbd_s, 4),
                            "ik_plan_s": round(ik_s, 4),
                            "motion_s": round(motion_s, 4),
                            "verify_s": 0.0,
                            "cycle_total_s": round(cycle_total_s, 4),
                        },
                    }
                )
        else:
            for cycle_idx in range(1, max(1, int(max_items_limit or 8)) + 1):
                t_cyc0 = time.perf_counter()
                meas_arm = follower.get_measurements()
                q_live = np.array([float(meas_arm[JOINT_POSITION_KEYS[j]]) for j in ARM_JOINTS], dtype=np.float64)

                if cached_scan is not None:
                    rgb, dep, items, boxes, pstats, capture_s = cached_scan
                    cached_scan = None
                    reused_scan = True
                else:
                    reused_scan = False
                    t_cap0 = time.perf_counter()
                    meas_cam = cam.get_measurements()
                    rgb = np.asarray(meas_cam[OVERHEAD_CAM], dtype=np.uint8)
                    dep = np.asarray(meas_cam[OVERHEAD_CAM_DEPTH], dtype=np.float32)
                    capture_s = time.perf_counter() - t_cap0
                    is_initial_vlm_scan = (cycle_idx == 1) or (not vlm_semantic_cache)
                    items, boxes, pstats, _, _, _ = _scan_and_route(
                        rgb,
                        dep,
                        q_live,
                        tag=f"c{cycle_idx:02d}_scan",
                        allow_qwen=True,
                        skip_boxes_if_known=not is_initial_vlm_scan,
                        cache_radius_m=0.045 if is_initial_vlm_scan else 0.14,
                    )
                items, boxes = _merge_boxes_and_filter(items, boxes)

                items = sorted(
                    items,
                    key=lambda it: (0 if float(it.height_m) >= 0.10 else 1, -float(it.score)),
                )
                items_remaining = len(items)
                if not items:
                    drop_info = getattr(pstats, "item_drop_counts", None) if pstats is not None else None
                    if unresolved_aborted_items:
                        print(
                            f"[sort-live] WARNING Cycle #{cycle_idx}: 0 items detected on rescan, "
                            f"but {len(unresolved_aborted_items)} previously aborted item(s) were never re-grasped: "
                            f"{unresolved_aborted_items} (drop_counts={drop_info or {}}).",
                            flush=True,
                        )
                    else:
                        print(f"[sort-live] Cycle #{cycle_idx}: tabletop sorted & cleared (0 items remaining).")
                    break

                # Pick first plannable item whose target box was detected; enrich ONLY the
                # single candidate being planned with lazy GraspGen (~0.30 s instead of 0.35 s x N).
                t_ik0 = time.perf_counter()
                gg_lazy_s = 0.0
                target_item = items[0]
                target_box: DetectedBox | None = None
                plan = None
                plan_errors: list[str] = []
                for idx_cand, cand in enumerate(items):
                    bx = boxes.get(cand.target_box_key)
                    if bx is None:
                        plan_errors.append(f"{cand.label}: missing box {cand.target_box_key!r}")
                        continue
                    if (
                        ctrl.graspgen_client is not None
                        and not cand.graspgen_candidates
                        and cand.grasp_source == "pca"
                    ):
                        cand, gg_dt = enrich_item_with_graspgen(
                            cand, dep, ctrl.cal.camera, ctrl.graspgen_client
                        )
                        gg_lazy_s += gg_dt
                        items[idx_cand] = cand
                    reserve_thin = any(
                        i_other != idx_cand
                        and other.target_box_key == bx.label
                        and is_long_lying_for_box(other, bx)
                        for i_other, other in enumerate(items)
                    )
                    try:
                        plan = ctrl.plan_pick_and_place(
                            cand,
                            bx,
                            q_start=follower.current_arm_target_q,
                            end_at_unfold=True,
                            placed_drops=placed_drops_by_box.get(bx.label, ()),
                            reserve_strip_for_thin=reserve_thin,
                            placed_max_top_z_m=placed_max_z_by_box.get(bx.label, 0.0),
                        )
                        target_item = cand
                        target_box = bx
                        break
                    except Exception as exc:  # noqa: BLE001
                        plan_errors.append(f"{cand.label}->{cand.target_box_key}: {exc}")
                ik_s = max(0.0, (time.perf_counter() - t_ik0) - gg_lazy_s)
                last_table_z_m = float(target_item.table_z_m)

                before_path = session_dir / f"sort_{session_tag}_c{cycle_idx:02d}_before.png"
                cv2.imwrite(
                    str(before_path),
                    _annotate_sorting_scene(rgb, items, boxes, ctrl.cal.camera, title=f"SORT #{cycle_idx} BEFORE"),
                )

                if plan is None or target_box is None:
                    err_msg = "; ".join(plan_errors)
                    print(f"[sort-live] Cycle #{cycle_idx} PLANNING FAILED: {err_msg}", flush=True)
                    session_error = err_msg
                    break

                print(
                    f"[sort-live] Cycle #{cycle_idx}{' (cached)' if reused_scan else ''}: "
                    f"{target_item.label}"
                    + (f"[{target_item.vlm_category}]" if target_item.vlm_category else "")
                    + f" ({target_item.center_base[0]:.3f},{target_item.center_base[1]:.3f}) "
                    f"-> {target_box.label} ({plan.drop_target_xy[0]:.3f},{plan.drop_target_xy[1]:.3f}) "
                    f"[{plan.drop_slot_kind}:Q={[q + 1 for q in sorted(plan.drop_quadrants)]}] | "
                    f"grasp={plan.grasp_source}(c={plan.grasp_confidence:.2f}) "
                    f"sam3={0.0 if reused_scan else pstats.sam3_wall_s:.3f}s "
                    + (
                        f"qwen={0.0 if reused_scan else pstats.qwen_wall_s:.3f}s "
                        if ctrl.qwen_client is not None
                        else ""
                    )
                    + f"gg={gg_lazy_s:.3f}s ik={ik_s:.3f}s",
                    flush=True,
                )

                cycle_frames: list[tuple[np.ndarray, str]] = []
                banner = f"C{cycle_idx}: {target_item.label} -> {target_box.label}"

                def _on_frame(_m: dict, lbl: str) -> None:
                    rgb_f = cam.get_latest_rgb_fast()
                    if rgb_f is not None:
                        tag = f"{banner} | {lbl}"
                        cycle_frames.append((rgb_f, tag))
                        all_frames.append((rgb_f, tag))

                grip_log: dict[str, dict[str, float]] = {}

                def _on_phase(phase: str) -> None:
                    tel = follower.latest_gripper_telemetry
                    grip_log[phase] = tel
                    print(f"[sort-live]   phase {phase:14s} gripper={tel}", flush=True)

                def _check_lift_force() -> str | None:
                    return check_lift_grasp_telemetry(
                        follower.latest_gripper_telemetry,
                        min_lift_force_n=float(args.min_lift_force_n),
                        is_compressible=plan.is_compressible,
                    )

                t_mot0 = time.perf_counter()
                if hasattr(cam, "start_video_stream"):
                    cam.start_video_stream()
                try:
                    res = ctrl.execute_plan(
                        dl,
                        plan,
                        stage="full",
                        frame_callback=_on_frame,
                        phase_callback=_on_phase,
                        lift_abort_check=_check_lift_force,
                        gripper_telemetry_fn=lambda: follower.latest_gripper_telemetry,
                        initial_q_cmd=follower.current_arm_target_q,
                    )
                    moved_any = True
                except Exception as exc:  # noqa: BLE001
                    session_error = str(exc)
                    print(f"[sort-live] Cycle #{cycle_idx} EXECUTION ERROR: {exc}", flush=True)
                    break
                finally:
                    if hasattr(cam, "stop_video_stream"):
                        cam.stop_video_stream()
                motion_s = time.perf_counter() - t_mot0

                if res.get("status") == "aborted_empty_grasp":
                    print(
                        f"[sort-live] Cycle #{cycle_idx}: EMPTY GRASP intercepted at lift "
                        f"({res.get('reason')}); skipping box transit & retrying immediately!",
                        flush=True,
                    )
                    unresolved_aborted_items.append(
                        {
                            "cycle": cycle_idx,
                            "item_label": target_item.label,
                            "pick_xy_m": [
                                round(float(target_item.center_base[0]), 4),
                                round(float(target_item.center_base[1]), 4),
                            ],
                            "reason": str(res.get("reason", "")),
                        }
                    )
                    consecutive_misses += 1
                    cycle_total_s = time.perf_counter() - t_cyc0
                    cycles_report.append(
                        {
                            "cycle": cycle_idx,
                            "item_label": target_item.label,
                            "target_box": target_box.label,
                            "pick_xy_m": [round(float(target_item.center_base[0]), 4), round(float(target_item.center_base[1]), 4)],
                            "drop_xy_m": [round(float(plan.drop_target_xy[0]), 4), round(float(plan.drop_target_xy[1]), 4)],
                            "gripper_telemetry": grip_log,
                            "removed_from_pick_spot": False,
                            "items_remaining_after": items_remaining,
                            "execution_result": res,
                            "artifacts": {"before": str(before_path), "after": ""},
                            "timing_s": {
                                "capture_s": 0.0 if reused_scan else round(capture_s, 4),
                                "sam3_wall_s": 0.0 if reused_scan else round(pstats.sam3_wall_s, 4),
                                "qwen_wall_s": 0.0 if reused_scan else round(pstats.qwen_wall_s, 4),
                                "graspgen_wall_s": round(gg_lazy_s, 4),
                                "rgbd_localize_s": 0.0 if reused_scan else round(pstats.rgbd_localize_s, 4),
                                "ik_plan_s": round(ik_s, 4),
                                "motion_s": round(motion_s, 4),
                                "verify_s": 0.0,
                                "cycle_total_s": round(cycle_total_s, 4),
                            },
                        }
                    )
                    if consecutive_misses >= int(args.max_consecutive_failures):
                        break
                    q_cur_ab = follower.current_arm_target_q
                    if float(np.max(np.abs(q_cur_ab - OBSERVE_POSE_Q))) > 0.05:
                        ctrl.move_to_pose(
                            dl,
                            OBSERVE_POSE_Q,
                            grip_norm=1.0,
                            initial_q_cmd=q_cur_ab,
                            label="abort_observe",
                            platform_z_m=target_item.table_z_m + ctrl.gravity_sag_z_m,
                        )
                        time.sleep(max(0.10, 0.25 * ctrl.motion_time_scale))
                    cached_scan = None
                    continue

                orig_xy = target_item.center_base[:2]
                other_items = [
                    it for it in items if float(np.linalg.norm(it.center_base[:2] - orig_xy)) >= 0.04
                ]
                t_ver0 = time.perf_counter()
                if args.fast_chain and other_items:
                    verify_s = 0.0
                    removed = True
                    items_after = other_items
                    boxes_after = boxes
                    pstats_after = pstats
                    rgb_after = rgb
                    dep_after = dep
                    vcap_s = 0.0
                    items_remaining = len(items_after)
                    after_path_str = ""
                    items_sorted += 1
                    consecutive_misses = 0
                    placed_drops_by_box.setdefault(target_box.label, []).append(
                        PlacedBoxDrop(
                            xy=plan.drop_target_xy,
                            quadrants=plan.drop_quadrants,
                            is_thin=is_slender_thin_item(target_item),
                            footprint_xy=plan.drop_footprint_xy,
                        )
                    )
                    placed_max_z_by_box[target_box.label] = max(
                        placed_max_z_by_box.get(target_box.label, 0.0),
                        float(target_item.top_z_m),
                    )
                else:
                    q_after = ctrl._read_q_arm(follower.get_measurements())
                    height, width = dep.shape
                    retract_mask = ctrl.safety.build_robot_mask(
                        q_after,
                        0.2,
                        ctrl.cal.camera.k_mat,
                        ctrl.cal.camera.base_to_pixel,
                        width,
                        height,
                        radius_pad_m=0.008,
                    )
                    need_observe_pose = (not other_items) or any(
                        _overlaps_robot_mask(it, retract_mask) for it in other_items
                    )
                    if need_observe_pose and float(np.max(np.abs(q_after - OBSERVE_POSE_Q))) > 0.05:
                        q_cmd = follower.current_arm_target_q
                        reason_obs = (
                            "last item finished; moving to clear observe/park pose before final check"
                            if not other_items
                            else "retract pose occludes remaining item; moving to clear observe pose before 1-shot scan"
                        )
                        print(f"[sort-live] {reason_obs}.", flush=True)
                        ctrl.move_to_pose(
                            dl,
                            OBSERVE_POSE_Q,
                            initial_q_cmd=q_cmd,
                            label="verify_view",
                            platform_z_m=target_item.table_z_m + ctrl.gravity_sag_z_m,
                        )
                    time.sleep(max(0.10, 0.25 * ctrl.motion_time_scale))
                    q_after = ctrl._read_q_arm(follower.get_measurements())
                    t_vcap0 = time.perf_counter()
                    meas_after_cam = cam.get_measurements()
                    rgb_after = np.asarray(meas_after_cam[OVERHEAD_CAM], dtype=np.uint8)
                    dep_after = np.asarray(meas_after_cam[OVERHEAD_CAM_DEPTH], dtype=np.float32)
                    vcap_s = time.perf_counter() - t_vcap0
                    items_after, boxes_after, pstats_after, _, _, _ = _scan_and_route(
                        rgb_after,
                        dep_after,
                        q_after,
                        tag=f"c{cycle_idx:02d}_ver",
                        allow_qwen=False,
                        skip_boxes_if_known=True,
                        cache_radius_m=0.065,
                    )
                    verify_s = time.perf_counter() - t_ver0
                    items_remaining = len(items_after)

                    still_there = any(
                        float(np.linalg.norm(it.center_base[:2] - orig_xy)) < 0.06 for it in items_after
                    )
                    removed = not still_there
                    if removed:
                        items_sorted += 1
                        consecutive_misses = 0
                        unresolved_aborted_items = [
                            ab
                            for ab in unresolved_aborted_items
                            if float(
                                np.hypot(
                                    ab["pick_xy_m"][0] - float(orig_xy[0]),
                                    ab["pick_xy_m"][1] - float(orig_xy[1]),
                                )
                            )
                            >= 0.12
                        ]
                        placed_drops_by_box.setdefault(target_box.label, []).append(
                            PlacedBoxDrop(
                                xy=plan.drop_target_xy,
                                quadrants=plan.drop_quadrants,
                                is_thin=is_slender_thin_item(target_item),
                                footprint_xy=plan.drop_footprint_xy,
                            )
                        )
                        placed_max_z_by_box[target_box.label] = max(
                            placed_max_z_by_box.get(target_box.label, 0.0),
                            float(target_item.top_z_m),
                        )
                    else:
                        consecutive_misses += 1

                    after_path = session_dir / f"sort_{session_tag}_c{cycle_idx:02d}_after.png"
                    cv2.imwrite(
                        str(after_path),
                        _annotate_sorting_scene(
                            rgb_after, items_after, boxes_after, ctrl.cal.camera, title=f"SORT #{cycle_idx} AFTER"
                        ),
                    )
                    after_path_str = str(after_path)
                    all_frames.append((rgb_after, f"{banner} | verified"))

                cycle_total_s = time.perf_counter() - t_cyc0

                cycles_report.append(
                    {
                        "cycle": cycle_idx,
                        "item_label": target_item.label,
                        "vlm_category": target_item.vlm_category,
                        "vlm_confidence": round(float(target_item.vlm_confidence), 3),
                        "target_box": target_box.label,
                        "pick_xy_m": [round(float(target_item.center_base[0]), 4), round(float(target_item.center_base[1]), 4)],
                        "drop_xy_m": [round(float(plan.drop_target_xy[0]), 4), round(float(plan.drop_target_xy[1]), 4)],
                        "gripper_telemetry": grip_log,
                        "removed_from_pick_spot": removed,
                        "items_remaining_after": items_remaining,
                        "execution_result": res,
                        "artifacts": {"before": str(before_path), "after": after_path_str},
                        "timing_s": {
                            "capture_s": 0.0 if reused_scan else round(capture_s, 4),
                            "sam3_wall_s": 0.0 if reused_scan else round(pstats.sam3_wall_s, 4),
                            "qwen_wall_s": 0.0 if reused_scan else round(pstats.qwen_wall_s, 4),
                            "graspgen_wall_s": round(gg_lazy_s, 4),
                            "rgbd_localize_s": 0.0 if reused_scan else round(pstats.rgbd_localize_s, 4),
                            "ik_plan_s": round(ik_s, 4),
                            "motion_s": round(motion_s, 4),
                            "verify_s": round(verify_s, 4),
                            "cycle_total_s": round(cycle_total_s, 4),
                        },
                    }
                )

                if items_remaining == 0 or consecutive_misses >= int(args.max_consecutive_failures):
                    if items_remaining == 0 and unresolved_aborted_items:
                        drop_info = getattr(pstats_after, "item_drop_counts", None) if pstats_after is not None else None
                        print(
                            f"[sort-live] WARNING Cycle #{cycle_idx}: 0 items remaining after verification, "
                            f"but {len(unresolved_aborted_items)} previously aborted item(s) were never re-grasped: "
                            f"{unresolved_aborted_items} (drop_counts={drop_info or {}}).",
                            flush=True,
                        )
                    break
                cached_scan = (rgb_after, dep_after, items_after, boxes_after, pstats_after, vcap_s)

        if moved_any and not args.no_return_start and not session_error:
            q_cur_end = follower.current_arm_target_q
            if float(np.max(np.abs(q_cur_end - FINAL_PARK_POSE_Q))) <= 0.03:
                print("[sort-live] Arm already at fixed safe park pose; skipping redundant return move.", flush=True)
                rgb_end = cam.get_latest_rgb_fast()
                if rgb_end is not None:
                    for _ in range(8):
                        all_frames.append((rgb_end, "SORTING COMPLETE"))
            else:
                print(
                    f"[sort-live] All items sorted; returning arm gently ({args.return_speed:.2f} rad/s) "
                    "to fixed safe park pose...",
                    flush=True,
                )
                t_ret0 = time.perf_counter()
                if hasattr(cam, "start_video_stream"):
                    cam.start_video_stream()
                try:
                    ctrl.move_to_pose(
                        dl,
                        FINAL_PARK_POSE_Q,
                        grip_norm=1.0,
                        initial_q_cmd=q_cur_end,
                        label="final_return_home",
                        platform_z_m=last_table_z_m + ctrl.gravity_sag_z_m,
                        max_joint_speed_rad_s=float(args.return_speed),
                        min_duration_s=1.5,
                    )
                    rgb_end = cam.get_latest_rgb_fast()
                    if rgb_end is not None:
                        for _ in range(8):
                            all_frames.append((rgb_end, "SORTING COMPLETE"))
                finally:
                    if hasattr(cam, "stop_video_stream"):
                        cam.stop_video_stream()
                final_return_s = time.perf_counter() - t_ret0
    except RuntimeError as exc:
        session_error = str(exc)
        print(f"[sort-live] Session stopped: {exc}", flush=True)
    except KeyboardInterrupt:
        session_error = "KeyboardInterrupt"
    finally:
        if bg_analyzer is not None:
            bg_analyzer.stop()
        follower.close()
        cam.close()
        _close_clients()

        raw_mp4, h264_mp4, sheet_path = _save_video_and_sheet(
            all_frames, session_dir, f"sorting_{session_tag}_full"
        )
        session_total_s = time.perf_counter() - t_session0
        final_box_themes = (
            dict(world_state.box_themes) if world_state is not None else dict(vlm_box_themes)
        )
        bg_events_list = (
            [ev.to_dict() for ev in world_state.bg_events] if world_state is not None else []
        )
        report = {
            "session_tag": session_tag,
            "use_qwen": bool(args.use_qwen),
            "async_qwen": bool(async_bg_enabled),
            "continuous": bool(args.continuous),
            "idle_timeout_s": float(args.idle_timeout_s),
            "use_graspgen": bool(args.use_graspgen),
            "fast_chain": bool(args.fast_chain),
            "vlm_instruction": str(args.vlm_instruction or ""),
            "box_descriptions": custom_box_descriptions or {},
            "vlm_autonomous_box_themes": final_box_themes,
            "rules": rules,
            "fixed_table_z_m": fixed_table_z,
            "gravity_sag_z_m": gravity_sag_m,
            "hard_tip_floor_near_m": round(float(hard_floor_near), 4),
            "hard_tip_floor_m": round(float(hard_floor_far), 4),
            "max_joint_speed_rad_s": float(args.max_joint_speed),
            "return_speed_rad_s": float(args.return_speed),
            "speed_scale": float(ctrl.motion_time_scale),
            "grip_vel_mm_s": float(args.grip_vel_mm_s),
            "grip_max_lead_mm": float(args.grip_max_lead_mm),
            "gemini_runtime_intervention_s": 0.0,
            "hardware_init_s": round(hw_init_s, 4),
            "final_return_s": round(final_return_s, 4),
            "session_total_s": round(session_total_s, 4),
            "items_sorted": items_sorted,
            "items_remaining": items_remaining,
            "unresolved_aborted_items": unresolved_aborted_items,
            "session_error": session_error,
            "video_mp4": raw_mp4 or None,
            "video_h264_mp4": h264_mp4,
            "sheet_png": sheet_path,
            "background_analysis_events": bg_events_list,
            "cycles": cycles_report,
        }
        report_path = session_dir / f"sorting_report_{session_tag}.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _print_timing_table(report)
        print(f"[sort-live] Saved report : {report_path}")
        if h264_mp4:
            print(f"[sort-live] Saved H.264  : {h264_mp4}")
        elif raw_mp4:
            print(f"[sort-live] Saved MP4    : {raw_mp4}")
    return 1 if session_error else 0


if __name__ == "__main__":
    sys.exit(main())
