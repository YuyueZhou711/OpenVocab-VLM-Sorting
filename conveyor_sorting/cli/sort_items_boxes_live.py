"""Autonomous multi-box semantic sorting runner (Thor SAM 3 + D405 + LiteArm + LiteGrip).

Routes detected tabletop items into designated color/type boxes (e.g., pens -> white box,
plastic cups -> brown cardboard box) with elevated retract waypoints between cycles,
continuous camera-view H.264 MP4 recording, and per-phase timing reports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np

from litearm_sim2real.constants import (
    ARM_JOINTS,
    CONTROL_PERIOD_S,
    D405_CONFIG_DIR,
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
    detect_items_and_boxes_rgbd_with_stats,
    enrich_item_with_graspgen,
)
from litearm_sim2real.real_devices import (
    LiteArmRealFollowerDevice,
    RealSenseCameraDevice,
    RemoteThorCameraDevice,
    create_real_device_layer,
    probe_hardware_readonly,
)

DEFAULT_SORT_RULES = [
    "marker pen,pen,ballpoint pen,pencil,box cutter,blue utility knife -> white_box:white box",
    "paper cup,white cup,small cup,cup,bottle,drink bottle,plastic bottle,small container -> brown_box:cardboard box,brown cardboard box",
]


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
        cv2.putText(
            vis,
            f"#{idx} {it.label} -> {it.target_box_key} ({it.center_base[0]:.3f},{it.center_base[1]:.3f}) "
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
    print("\n================ AUTONOMOUS MULTI-BOX SORTING SUMMARY ================")
    print("Runtime Gemini intervention : 0.000 s (100% standalone SAM 3 + control)")
    print(f"Hardware connect & warmup   : {report['hardware_init_s']:.3f} s")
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
        print(
            f"#{c['cycle']:<5} {route:<30} "
            f"{t['sam3_wall_s']:>6.3f}s {t['rgbd_localize_s']:>6.3f}s "
            f"{t['ik_plan_s']:>5.3f}s {t['motion_s']:>7.3f}s "
            f"{t['verify_s']:>6.3f}s {t['cycle_total_s']:>7.3f}s {status:<8}"
        )
    print("-" * len(hdr))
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
    p.add_argument("--config-dir", type=Path, default=D405_CONFIG_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/sorting"))
    p.add_argument("--sam3-url", type=str, default="http://192.168.55.1:8765")
    p.add_argument("--camera-url", type=str, default="http://192.168.55.1:8766")
    p.add_argument("--use-graspgen", action="store_true", help="Enable Thor GraspGen 6-DoF grasp planning (:8768)")
    p.add_argument("--graspgen-url", type=str, default="http://192.168.55.1:8768")
    p.add_argument(
        "--min-lift-force-n",
        type=float,
        default=5.0,
        help="Abort transit & retry immediately if gripper |force_n| < threshold at lift (<=0 disables)",
    )
    p.add_argument(
        "--sort-rule",
        action="append",
        default=None,
        help="Repeatable rule: 'item1,item2 -> box_key:box_prompt1,box_prompt2'",
    )
    p.add_argument("--grip-max-lead-mm", type=float, default=3.5)
    p.add_argument("--grip-vel-mm-s", type=float, default=55.0)
    p.add_argument("--max-joint-speed", type=float, default=0.65)
    p.add_argument(
        "--return-speed",
        type=float,
        default=0.55,
        help="Independent slower joint speed (rad/s) for returning to the fixed end park pose.",
    )
    p.add_argument(
        "--speed-scale",
        type=float,
        default=1.0,
        help="Time scale for motion segment minimum durations and holds (<1.0 = faster).",
    )
    p.add_argument("--max-items", type=int, default=8)
    p.add_argument("--max-consecutive-failures", type=int, default=2)
    p.add_argument(
        "--fixed-table-z",
        type=float,
        default=-0.0031,
        help="Calibrated physical tabletop/mouse-pad surface Z in base frame (m).",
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
    # Hard safety floor enforces z_tip_cmd >= fixed_table_z + gravity_sag_m (+0.0068 m default),
    # matching TABLE_TIP_MARGIN_M = 0.002 m in LiteArmSafetyAndIk.
    safety_table_z = (
        fixed_table_z + gravity_sag_m - 0.0020
        if fixed_table_z is not None
        else -0.02
    )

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
        motion_time_scale=float(args.speed_scale),
        max_joint_speed_rad_s=args.max_joint_speed,
        sam3_url=args.sam3_url,
        graspgen_url=(args.graspgen_url if args.use_graspgen else None),
    )
    print(
        f"[sort-live] Tabletop calibration: fixed_table_z={fixed_table_z}m, "
        f"gravity_sag={gravity_sag_m*1000:.1f}mm, "
        f"hard_tip_floor={ctrl.safety.table_z_m + ctrl.safety.tip_table_margin_m:+.4f}m | "
        f"speed: vmax={args.max_joint_speed:.2f}rad/s scale={ctrl.motion_time_scale:.2f} grip_v={args.grip_vel_mm_s:.0f}mm/s",
        flush=True,
    )
    health = ctrl.sam3_client.health()
    print(f"[sort-live] Thor SAM 3 healthy: {health}")
    if ctrl.graspgen_client is not None:
        gg_health = ctrl.graspgen_client.health()
        print(f"[sort-live] Thor GraspGen healthy: {gg_health}")

    if args.camera_url.strip():
        cam: Any = RemoteThorCameraDevice(args.camera_url.strip())
    else:
        cam = RealSenseCameraDevice(config_dir=args.config_dir)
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
            graspgen_client=ctrl.graspgen_client,
            box_prompts_by_key=box_prompts_by_key,
            item_prompt_to_box=item_to_box,
            require_sam3=True,
            safety=ctrl.safety,
            q_arm=q_live,
            fixed_table_z_m=fixed_table_z,
        )
        session_dir.mkdir(parents=True, exist_ok=True)
        preview_path = session_dir / f"probe_{session_tag}.png"
        cv2.imwrite(
            str(preview_path),
            _annotate_sorting_scene(rgb, items, boxes, ctrl.cal.camera, title="SORTING PROBE (sam3)"),
        )
        print(f"[sort-live] Detected {len(boxes)} box(es): {list(boxes.keys())}")
        for bk, bx in boxes.items():
            print(f"  BOX {bk:10s}: xy=({bx.center_base[0]:.3f},{bx.center_base[1]:.3f}) rim_z={bx.rim_z_m:.3f}m span={tuple(round(v,3) for v in bx.span_xy_m)}")
        print(
            f"[sort-live] Detected {len(items)} item(s) "
            f"(sam3={pstats.sam3_wall_s:.3f}s, graspgen={pstats.graspgen_wall_s:.3f}s, rgbd={pstats.rgbd_localize_s:.3f}s):"
        )
        all_ok = len(items) > 0
        q_in = q_live
        probe_placed_xy: dict[str, list[tuple[float, float]]] = {}
        probe_placed_z: dict[str, float] = {}
        for idx, it in enumerate(items):
            bx = boxes.get(it.target_box_key)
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
                f"yaw={np.rad2deg(it.grasp_yaw_rad):.1f}deg{gg_info}"
            )
            if bx is None or q_live is None:
                print(f"    -> CANNOT PLAN (missing box {it.target_box_key!r} or arm)")
                all_ok = False
                continue
            t0 = time.perf_counter()
            try:
                plan = ctrl.plan_pick_and_place(
                    it,
                    bx,
                    q_start=q_in,
                    end_at_unfold=True,
                    placed_drop_xy=probe_placed_xy.get(bx.label, ()),
                    placed_max_top_z_m=probe_placed_z.get(bx.label, 0.0),
                )
                probe_placed_xy.setdefault(bx.label, []).append(plan.drop_target_xy)
                probe_placed_z[bx.label] = max(probe_placed_z.get(bx.label, 0.0), float(it.top_z_m))
                q_in = plan.q_post_place
                print(
                    f"    -> SAFE in {time.perf_counter()-t0:.3f}s! "
                    f"plan_src={plan.grasp_source}(conf={plan.grasp_confidence:.2f}) "
                    f"drop=({plan.drop_target_xy[0]:.3f},{plan.drop_target_xy[1]:.3f}) "
                    f"grip_closed={plan.grip_norm_closed:.2f} skip_entry={plan.skip_unfold_entry} skip_exit={plan.skip_unfold_exit}"
                )
            except Exception as exc:  # noqa: BLE001
                print(f"    -> PLAN FAIL: {exc}")
                all_ok = False
        print(f"[sort-live] Saved preview: {preview_path}")
        ctrl.sam3_client.close()
        return 0 if all_ok else 1

    if not args.go:
        cam.close()
        ctrl.sam3_client.close()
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
        ctrl.sam3_client.close()
        raise
    hw_init_s = time.perf_counter() - t_hw0

    dl = create_real_device_layer(follower, control_period_seconds=CONTROL_PERIOD_S)
    q_initial = follower.current_arm_target_q.copy()
    all_frames: list[tuple[np.ndarray, str]] = []
    cycles_report: list[dict[str, Any]] = []
    items_sorted = 0
    items_remaining = 0
    consecutive_misses = 0
    final_return_s = 0.0
    moved_any = False
    known_boxes: dict[str, DetectedBox] = {}
    placed_drops_by_box: dict[str, list[tuple[float, float]]] = {}
    placed_max_z_by_box: dict[str, float] = {}
    cached_scan: tuple[np.ndarray, list[DetectedItem], dict[str, DetectedBox], Any, float] | None = None
    session_error = ""

    def _merge_boxes_and_filter(
        det_items: list[DetectedItem], det_boxes: dict[str, DetectedBox]
    ) -> tuple[list[DetectedItem], dict[str, DetectedBox]]:
        # Boxes remain stationary during a session; keep known box footprints so filled boxes
        # still exclude already-placed items even if SAM 3 temporarily misses a full box.
        merged_boxes = dict(known_boxes)
        merged_boxes.update(det_boxes)
        known_boxes.update(det_boxes)
        filtered: list[DetectedItem] = []
        for it in det_items:
            cx, cy = float(it.center_base[0]), float(it.center_base[1])
            inside = any(
                abs(cx - float(bx.center_base[0])) < 0.54 * bx.span_xy_m[0]
                and abs(cy - float(bx.center_base[1])) < 0.54 * bx.span_xy_m[1]
                for bx in merged_boxes.values()
            )
            if not inside:
                filtered.append(it)
        return filtered, merged_boxes

    try:
        for cycle_idx in range(1, max(1, int(args.max_items)) + 1):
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
                # SAM 3 detection only during scene scan; GraspGen is called lazily below
                # on ONLY the single next target item right before planning.
                items, boxes, pstats = detect_items_and_boxes_rgbd_with_stats(
                    rgb,
                    dep,
                    ctrl.cal.camera,
                    sam3_client=ctrl.sam3_client,
                    graspgen_client=None,
                    box_prompts_by_key=box_prompts_by_key,
                    item_prompt_to_box=item_to_box,
                    require_sam3=True,
                    safety=ctrl.safety,
                    q_arm=q_live,
                    fixed_table_z_m=fixed_table_z,
                )
            items, boxes = _merge_boxes_and_filter(items, boxes)

            items_remaining = len(items)
            if not items:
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
                if ctrl.graspgen_client is not None and not cand.graspgen_candidates:
                    cand, gg_dt = enrich_item_with_graspgen(
                        cand, dep, ctrl.cal.camera, ctrl.graspgen_client
                    )
                    gg_lazy_s += gg_dt
                    items[idx_cand] = cand
                try:
                    plan = ctrl.plan_pick_and_place(
                        cand,
                        bx,
                        q_start=follower.current_arm_target_q,
                        end_at_unfold=True,
                        placed_drop_xy=placed_drops_by_box.get(bx.label, ()),
                        placed_max_top_z_m=placed_max_z_by_box.get(bx.label, 0.0),
                    )
                    target_item = cand
                    target_box = bx
                    break
                except Exception as exc:  # noqa: BLE001
                    plan_errors.append(f"{cand.label}->{cand.target_box_key}: {exc}")
            ik_s = max(0.0, (time.perf_counter() - t_ik0) - gg_lazy_s)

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
                f"{target_item.label} ({target_item.center_base[0]:.3f},{target_item.center_base[1]:.3f}) "
                f"-> {target_box.label} ({plan.drop_target_xy[0]:.3f},{plan.drop_target_xy[1]:.3f}) | "
                f"grasp={plan.grasp_source}(c={plan.grasp_confidence:.2f}) "
                f"sam3={0.0 if reused_scan else pstats.sam3_wall_s:.3f}s "
                f"gg={gg_lazy_s:.3f}s ik={ik_s:.3f}s",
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
                min_f = float(args.min_lift_force_n)
                if min_f <= 0.0:
                    return None
                tel = follower.latest_gripper_telemetry
                f_n = float(tel.get("force_n", 0.0))
                pos_mm = float(tel.get("position_mm", 0.0))
                if abs(f_n) < min_f:
                    return f"force_n={f_n:.2f}N < {min_f:.1f}N (pos={pos_mm:.1f}mm)"
                return None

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
                cached_scan = None
                continue

            # A folded-back arm can hide a prior pick location from the D405.
            # Only change viewpoint when an absent detection overlaps the robot mask.
            # Verify scan uses SAM 3 ONLY (graspgen_client=None); GraspGen runs lazily on next target.
            t_ver0 = time.perf_counter()
            for at_retract in (True, False):
                time.sleep(max(0.12, 0.35 * ctrl.motion_time_scale))
                q_after = ctrl._read_q_arm(follower.get_measurements())
                t_vcap0 = time.perf_counter()
                meas_after_cam = cam.get_measurements()
                rgb_after = np.asarray(meas_after_cam[OVERHEAD_CAM], dtype=np.uint8)
                dep_after = np.asarray(meas_after_cam[OVERHEAD_CAM_DEPTH], dtype=np.float32)
                vcap_s = time.perf_counter() - t_vcap0
                items_after, boxes_after, pstats_after = detect_items_and_boxes_rgbd_with_stats(
                    rgb_after, dep_after, ctrl.cal.camera,
                    sam3_client=ctrl.sam3_client,
                    graspgen_client=None,
                    box_prompts_by_key=box_prompts_by_key,
                    item_prompt_to_box=item_to_box,
                    require_sam3=True, safety=ctrl.safety, q_arm=q_after,
                    fixed_table_z_m=fixed_table_z,
                )
                items_after, boxes_after = _merge_boxes_and_filter(items_after, boxes_after)
                missing = [
                    it for it in items if not any(
                        np.linalg.norm(it.center_base[:2] - seen.center_base[:2]) < 0.06
                        for seen in items_after
                    )
                ]
                if not missing:
                    break
                height, width = dep_after.shape
                mask = ctrl.safety.build_robot_mask(
                    q_after, 0.2, ctrl.cal.camera.k_mat, ctrl.cal.camera.base_to_pixel,
                    width, height, radius_pad_m=0.008,
                )
                if not any(_overlaps_robot_mask(it, mask) for it in missing):
                    break
                if not at_retract:
                    print(
                        "[sort-live] Warning: a missing item edge still grazes OBSERVE_POSE_Q "
                        "robot mask halo; proceeding since arm is already at clear observe pose.",
                        flush=True,
                    )
                    break
                q_cmd = follower.current_arm_target_q
                print("[sort-live] Retract pose occludes a previous item; moving to verify.", flush=True)
                ctrl.move_to_pose(
                    dl, OBSERVE_POSE_Q, initial_q_cmd=q_cmd, label="verify_view",
                    platform_z_m=target_item.table_z_m + ctrl.gravity_sag_z_m,
                )
            verify_s = time.perf_counter() - t_ver0
            items_remaining = len(items_after)

            orig_xy = target_item.center_base[:2]
            still_there = any(
                float(np.linalg.norm(it.center_base[:2] - orig_xy)) < 0.06 for it in items_after
            )
            removed = not still_there
            if removed:
                items_sorted += 1
                consecutive_misses = 0
                placed_drops_by_box.setdefault(target_box.label, []).append(plan.drop_target_xy)
                placed_max_z_by_box[target_box.label] = max(
                    placed_max_z_by_box.get(target_box.label, 0.0),
                    float(target_item.top_z_m),
                )
            else:
                consecutive_misses += 1

            cycle_total_s = time.perf_counter() - t_cyc0
            after_path = session_dir / f"sort_{session_tag}_c{cycle_idx:02d}_after.png"
            cv2.imwrite(
                str(after_path),
                _annotate_sorting_scene(
                    rgb_after, items_after, boxes_after, ctrl.cal.camera, title=f"SORT #{cycle_idx} AFTER"
                ),
            )
            all_frames.append((rgb_after, f"{banner} | verified"))

            cycles_report.append(
                {
                    "cycle": cycle_idx,
                    "item_label": target_item.label,
                    "target_box": target_box.label,
                    "pick_xy_m": [round(float(target_item.center_base[0]), 4), round(float(target_item.center_base[1]), 4)],
                    "drop_xy_m": [round(float(plan.drop_target_xy[0]), 4), round(float(plan.drop_target_xy[1]), 4)],
                    "gripper_telemetry": grip_log,
                    "removed_from_pick_spot": removed,
                    "items_remaining_after": items_remaining,
                    "execution_result": res,
                    "artifacts": {"before": str(before_path), "after": str(after_path)},
                    "timing_s": {
                        "capture_s": 0.0 if reused_scan else round(capture_s, 4),
                        "sam3_wall_s": 0.0 if reused_scan else round(pstats.sam3_wall_s, 4),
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
                break
            cached_scan = (rgb_after, dep_after, items_after, boxes_after, pstats_after, vcap_s)

        if moved_any and not args.no_return_start and not session_error:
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
                    initial_q_cmd=follower.current_arm_target_q,
                    label="final_return_home",
                    platform_z_m=target_item.table_z_m + ctrl.gravity_sag_z_m,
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
        follower.close()
        cam.close()
        ctrl.sam3_client.close()

        raw_mp4, h264_mp4, sheet_path = _save_video_and_sheet(
            all_frames, session_dir, f"sorting_{session_tag}_full"
        )
        session_total_s = time.perf_counter() - t_session0
        report = {
            "session_tag": session_tag,
            "rules": rules,
            "fixed_table_z_m": fixed_table_z,
            "gravity_sag_z_m": gravity_sag_m,
            "hard_tip_floor_m": round(float(ctrl.safety.table_z_m + ctrl.safety.tip_table_margin_m), 4),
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
            "session_error": session_error,
            "video_mp4": raw_mp4 or None,
            "video_h264_mp4": h264_mp4,
            "sheet_png": sheet_path,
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
