"""Autonomous standalone SAM 3 / RGB-D pick-and-place-in-box runner (zero Gemini runtime).

Runs completely standalone in a terminal using RealSense D405 + LiteArm + LiteGrip
and optional Jetson Thor SAM 3 server:
  - True 50 Hz arm/gripper DeviceLayer decoupled from RGB-D frame copies
  - `--loop` continuous tabletop clearing until empty (or `--max-items`)
  - Exact per-phase timing breakdown (camera, SAM 3, RGB-D, IK, motion, verify)
    printed as a summary table and saved to `timing_report_*.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import cv2
import numpy as np

from litearm_sim2real.constants import (
    ARM_JOINTS,
    CONTROL_PERIOD_S,
    DEFAULT_CONFIG_DIR,
    JOINT_POSITION_KEYS,
    OVERHEAD_CAM,
    OVERHEAD_CAM_DEPTH,
)
from litearm_sim2real.pick_place_box import (
    OBSERVE_POSE_Q,
    DetectedBox,
    DetectedItem,
    PickPlaceBoxController,
    detect_items_and_box_rgbd_with_stats,
)
from litearm_sim2real.real_devices import (
    LiteArmRealFollowerDevice,
    RealSenseCameraDevice,
    RemoteThorCameraDevice,
    create_real_device_layer,
    probe_hardware_readonly,
)


def _annotate_scene(
    rgb: np.ndarray, items: list[DetectedItem], box: DetectedBox | None, title: str = ""
) -> np.ndarray:
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if title:
        cv2.putText(vis, title, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    for idx, it in enumerate(items):
        uv = (int(round(it.centroid_uv[0])), int(round(it.centroid_uv[1])))
        cv2.circle(vis, uv, 10, (0, 255, 0), 3)
        cv2.putText(
            vis,
            f"#{idx} {it.label} ({it.center_base[0]:.3f},{it.center_base[1]:.3f}) "
            f"h={it.height_m*100:.1f}cm w={it.width_minor_m*100:.1f}cm",
            (max(10, uv[0] - 160), max(28, uv[1] - 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )
    if box is not None:
        buv = (int(round(box.centroid_uv[0])), int(round(box.centroid_uv[1])))
        cv2.drawMarker(vis, buv, (255, 180, 0), cv2.MARKER_DIAMOND, 24, 3)
        cv2.putText(
            vis,
            f"BOX ({box.center_base[0]:.3f},{box.center_base[1]:.3f}) rim_z={box.rim_z_m:.3f}m",
            (max(10, buv[0] - 140), max(28, buv[1] - 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 180, 0),
            2,
        )
    return vis


def _save_rollout_artifacts(
    frames: list[tuple[np.ndarray, str]], out_dir: Path, stem: str
) -> tuple[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_path = out_dir / f"{stem}.mp4"
    sheet_path = out_dir / f"{stem}_sheet.png"
    if not frames:
        return "", ""

    h, w = frames[0][0].shape[:2]
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    annotated: list[np.ndarray] = []
    for rgb, lbl in frames:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, lbl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        writer.write(bgr)
        annotated.append(bgr)
    writer.release()

    idxs = sorted({int(x) for x in np.linspace(0, len(annotated) - 1, min(6, len(annotated)))})
    tiles = [cv2.resize(annotated[i], (480, 270)) for i in idxs]
    while len(tiles) < 6:
        tiles.append(tiles[-1].copy())
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
    cv2.imwrite(str(sheet_path), sheet)
    return str(vid_path), str(sheet_path)


def _print_timing_table(report: dict[str, Any]) -> None:
    print("\n================ AUTONOMOUS PICK-PLACE TIMING SUMMARY ================")
    print(f"Runtime Gemini intervention : 0.000 s (100% standalone control code)")
    print(f"Hardware connect & warmup   : {report['hardware_init_s']:.3f} s")
    hdr = (
        f"{'Cycle':<6} {'Backend':<19} {'Capture':>8} {'SAM3':>8} "
        f"{'RGB-D':>8} {'IK':>7} {'Motion':>8} {'Verify':>8} {'Total':>8} {'Status':<10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for c in report["cycles"]:
        t = c["timing_s"]
        if c.get("error"):
            status = "ERROR"
        else:
            status = "OK" if c.get("removed_from_pick_spot", True) else "RETRY/MISS"
        print(
            f"#{c['cycle']:<5} {c['perception_backend']:<19} "
            f"{t['capture_s']:>7.3f}s {t['sam3_wall_s']:>7.3f}s "
            f"{t['rgbd_localize_s']:>7.3f}s {t['ik_plan_s']:>6.3f}s "
            f"{t['motion_s']:>7.3f}s {t['verify_s']:>7.3f}s {t['cycle_total_s']:>7.3f}s {status:<10}"
        )
    print("-" * len(hdr))
    if report.get("final_return_s", 0.0) > 0.0:
        print(f"Final return to q_start     : {report['final_return_s']:.3f} s (once at session end)")
    print(
        f"Total wall time: {report['session_total_s']:.3f} s | "
        f"Cycles completed: {len(report['cycles'])} | "
        f"Items placed: {report['items_placed']} | "
        f"Items remaining: {report['items_remaining']}"
    )
    print("======================================================================\n")


def _apply_box_override(
    box: DetectedBox | None,
    items: list[DetectedItem],
    ctrl: PickPlaceBoxController,
    box_xy: Sequence[float] | None,
    box_rim_z: float | None,
) -> DetectedBox | None:
    if box_xy is None:
        return box
    z_tbl = items[0].table_z_m if items else ctrl.nominal_table_z_m
    rim_z = float(box_rim_z if box_rim_z is not None else (box.rim_z_m if box else z_tbl + 0.12))
    uv_b = ctrl.cal.camera.base_to_pixel(np.array([box_xy[0], box_xy[1], z_tbl]))
    return DetectedBox(
        center_base=np.array([box_xy[0], box_xy[1], z_tbl], dtype=np.float64),
        rim_z_m=rim_z,
        span_xy_m=box.span_xy_m if box else (0.18, 0.18),
        centroid_uv=(float(uv_b[0]), float(uv_b[1])),
        score=1.0,
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["probe", "real"], default="probe")
    p.add_argument("--stage", choices=["hover", "full"], default="full")
    p.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/pick_place_box"))
    p.add_argument("--sam3-url", type=str, default="", help="Thor SAM 3 server URL (e.g. http://192.168.55.1:8765)")
    p.add_argument(
        "--camera-url",
        type=str,
        default="",
        help="Optional Thor remote RealSense URL (defaults to --sam3-url when no local RealSense is connected)",
    )
    p.add_argument("--require-sam3", action="store_true", help="Abort if SAM 3 is unreachable (no local RGB-D fallback)")
    p.add_argument("--prompt", type=str, default="orange cup,paper cup,cup,tape,bottle,snack,small object")
    p.add_argument("--box-prompt", type=str, default="cardboard box,open box")
    p.add_argument("--box-xy", type=float, nargs=2, default=None, help="Optional drop-box center XY override (m)")
    p.add_argument("--box-rim-z", type=float, default=None, help="Optional drop-box rim Z override (m)")
    p.add_argument("--grip-max-lead-mm", type=float, default=3.5, help="LiteGrip compliant MIT max lead (mm)")
    p.add_argument("--max-joint-speed", type=float, default=0.65, help="Max joint interpolation speed (rad/s)")
    p.add_argument("--loop", action="store_true", help="Continuously clear all detected items until tabletop is empty")
    p.add_argument(
        "--return-every-cycle",
        action="store_true",
        help="Return all the way to initial q_start after every item (default in --loop is fast high q_observe)",
    )
    p.add_argument(
        "--no-return-start",
        action="store_true",
        help="Do not fold back to initial q_start after --loop finishes",
    )
    p.add_argument("--max-items", type=int, default=10, help="Max items per --loop session (ignored without --loop)")
    p.add_argument("--max-consecutive-failures", type=int, default=2, help="Stop --loop after K consecutive misses")
    p.add_argument("--no-video", action="store_true", help="Skip MP4 rollout video encoding for faster cycle time")
    p.add_argument("--go", action="store_true", help="Required arming flag for --mode=real")
    args = p.parse_args()

    t_session0 = time.perf_counter()
    session_tag = time.strftime("%Y%m%d_%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    item_prompts = tuple(s.strip() for s in args.prompt.split(",") if s.strip())
    box_prompts = tuple(s.strip() for s in args.box_prompt.split(",") if s.strip())

    t_hw0 = time.perf_counter()
    hw = probe_hardware_readonly(realsense_serial=None)
    print("[pick-box] Hardware probe:")
    print(json.dumps(hw, indent=2, ensure_ascii=False))

    ctrl = PickPlaceBoxController(
        config_dir=args.config_dir,
        skip_safety_setup=True,
        max_joint_speed_rad_s=args.max_joint_speed,
        sam3_url=args.sam3_url or None,
    )
    if args.sam3_url and ctrl.sam3_client is not None:
        try:
            health = ctrl.sam3_client.health()
            print(f"[pick-box] Thor SAM 3 healthy: {health}")
        except Exception as exc:  # noqa: BLE001
            if args.require_sam3:
                print(f"[pick-box] ERROR: Thor SAM 3 health check failed (--require-sam3): {exc}")
                return 1
            print(f"[pick-box] WARNING: Thor SAM 3 unreachable ({exc}); will fall back to local RGB-D.")

    cam_url = args.camera_url.strip()
    if not cam_url and not hw.get("realsense_devices") and args.sam3_url.strip():
        cam_url = args.sam3_url.strip()
    if cam_url:
        print(f"[pick-box] Using remote Thor RealSense camera at {cam_url}")
        cam: Any = RemoteThorCameraDevice(cam_url)
    else:
        cam = RealSenseCameraDevice(config_dir=args.config_dir)
    cam.connect()
    ctrl.cal.camera.validate_camera_match(
        live_serial=cam.camera_serial,
        live_k=cam.k_matrix,
        max_k_diff_px=60.0 if bool(args.camera_url or cam_url) else 5.0,
    )

    # Probe mode: single capture + perception + IK check + timing report
    if args.mode == "probe":
        try:
            t_cap0 = time.perf_counter()
            meas = cam.get_measurements()
            rgb = np.asarray(meas[OVERHEAD_CAM], dtype=np.uint8)
            dep = np.asarray(meas[OVERHEAD_CAM_DEPTH], dtype=np.float32)
            capture_s = time.perf_counter() - t_cap0
        finally:
            cam.close()
        hw_init_s = time.perf_counter() - t_hw0

        q_live = np.asarray(hw["litearm"]["q_rad"], dtype=np.float64) if hw["litearm"].get("connected") else None
        items, box, pstats = detect_items_and_box_rgbd_with_stats(
            rgb,
            dep,
            ctrl.cal.camera,
            sam3_client=ctrl.sam3_client,
            require_sam3=args.require_sam3,
            item_prompts=item_prompts,
            box_prompts=box_prompts,
            safety=ctrl.safety,
            q_arm=q_live,
        )
        box = _apply_box_override(box, items, ctrl, args.box_xy, args.box_rim_z)
        preview_path = args.out_dir / "probe_preview.png"
        cv2.imwrite(str(preview_path), _annotate_scene(rgb, items, box, title=f"PROBE ({pstats.backend})"))
        print(
            f"[pick-box] Detected {len(items)} item(s), box={box}, "
            f"backend={pstats.backend}, sam3={pstats.sam3_wall_s:.3f}s, rgbd={pstats.rgbd_localize_s:.3f}s"
        )
        print(f"[pick-box] Saved preview: {preview_path}")
        if not items or box is None or q_live is None:
            return 1
        t_ik0 = time.perf_counter()
        plan = None
        picked_item = items[0]
        for cand in items:
            try:
                plan = ctrl.plan_pick_and_place(
                    cand,
                    box,
                    q_start=q_live,
                    q_return=OBSERVE_POSE_Q if (args.loop and not args.return_every_cycle) else None,
                )
                picked_item = cand
                break
            except Exception as exc:  # noqa: BLE001
                print(f"[pick-box] Skipping unreachable item {cand.label} ({cand.center_base[0]:.3f},{cand.center_base[1]:.3f}): {exc}")
        ik_s = time.perf_counter() - t_ik0
        if plan is None:
            return 1
        print(
            f"[pick-box] Trajectory SAFE in {ik_s:.3f}s! "
            f"pick={picked_item.label}({picked_item.center_base[0]:.3f},{picked_item.center_base[1]:.3f}) -> "
            f"drop=({plan.drop_target_xy[0]:.3f},{plan.drop_target_xy[1]:.3f}) "
            f"grip_closed={plan.grip_norm_closed:.2f} (hw_init={hw_init_s:.2f}s, cap={capture_s:.3f}s)"
        )
        return 0

    if not args.go:
        cam.close()
        print("[pick-box] Refusing live motor execution without --go.")
        return 2

    # Connect arm + gripper ONCE for the entire session; DeviceLayer only wraps `follower`
    # so the 50 Hz servo loop never copies 6.5 MB RGB+Depth frames!
    follower = LiteArmRealFollowerDevice(
        safety=ctrl.safety,
        enable_motion=True,
        grip_kp=90.0,
        grip_kd=2.0,
        grip_max_vel_mm_s=55.0,
        grip_max_lead_mm=float(args.grip_max_lead_mm),
    )
    try:
        follower.connect()
    except Exception:
        cam.close()
        raise
    hw_init_s = time.perf_counter() - t_hw0

    # Decoupled 50 Hz real-time DeviceLayer (follower only; camera sampled separately at 10 Hz for video)
    dl = create_real_device_layer(follower, control_period_seconds=CONTROL_PERIOD_S)
    q_initial = follower.current_arm_target_q.copy()
    use_fast_observe = bool(args.loop and not args.return_every_cycle)
    max_cycles = max(1, int(args.max_items)) if args.loop else 1
    cycles_report: list[dict[str, Any]] = []
    items_placed = 0
    items_remaining = 0
    consecutive_misses = 0
    final_return_s = 0.0
    moved_any = False
    # Cache settled post-drop scan in `--loop` mode so Cycle #k+1 reuses Cycle #k's SAM 3 scan
    cached_scan: tuple[np.ndarray, list[DetectedItem], DetectedBox | None, Any, float] | None = None
    session_error = ""

    try:
        for cycle_idx in range(1, max_cycles + 1):
            t_cyc0 = time.perf_counter()

            # 1. Read current arm joints and acquire fresh (or cached post-verify) perception
            meas_arm = follower.get_measurements()
            q_live = np.array([float(meas_arm[JOINT_POSITION_KEYS[j]]) for j in ARM_JOINTS], dtype=np.float64)
            if cached_scan is not None:
                rgb, items, box, pstats, capture_s = cached_scan
                cached_scan = None
                reused_scan = True
            else:
                reused_scan = False
                t_cap0 = time.perf_counter()
                meas_cam = cam.get_measurements()
                rgb = np.asarray(meas_cam[OVERHEAD_CAM], dtype=np.uint8)
                dep = np.asarray(meas_cam[OVERHEAD_CAM_DEPTH], dtype=np.float32)
                capture_s = time.perf_counter() - t_cap0

                items, box, pstats = detect_items_and_box_rgbd_with_stats(
                    rgb,
                    dep,
                    ctrl.cal.camera,
                    sam3_client=ctrl.sam3_client,
                    require_sam3=args.require_sam3,
                    item_prompts=item_prompts,
                    box_prompts=box_prompts,
                    safety=ctrl.safety,
                    q_arm=q_live,
                )
            box = _apply_box_override(box, items, ctrl, args.box_xy, args.box_rim_z)
            items_remaining = len(items)

            if not items:
                print(f"[pick-box] Cycle #{cycle_idx}: tabletop cleared (0 items remaining).")
                break
            if box is None:
                print(f"[pick-box] Cycle #{cycle_idx}: drop box not detected; stopping.")
                break

            before_path = args.out_dir / f"cycle_{session_tag}_{cycle_idx:02d}_before.png"
            cv2.imwrite(
                str(before_path),
                _annotate_scene(rgb, items, box, title=f"CYCLE #{cycle_idx} BEFORE ({pstats.backend})"),
            )

            # 2. Solve trajectory (try all detected items in priority order if the first is unreachable)
            q_return_target = OBSERVE_POSE_Q if use_fast_observe else None
            t_ik0 = time.perf_counter()
            target_item = items[0]
            plan = None
            plan_errors: list[str] = []
            for cand_item in items:
                try:
                    plan = ctrl.plan_pick_and_place(
                        cand_item, box, q_start=q_live, q_return=q_return_target
                    )
                    target_item = cand_item
                    break
                except Exception as exc:  # noqa: BLE001
                    plan_errors.append(
                        f"{cand_item.label}@({cand_item.center_base[0]:.3f},{cand_item.center_base[1]:.3f}): {exc}"
                    )
            ik_s = time.perf_counter() - t_ik0

            if plan is None:
                err_msg = "; ".join(plan_errors)
                print(f"[pick-box] Cycle #{cycle_idx} PLANNING FAILED: {err_msg}", flush=True)
                cycles_report.append(
                    {
                        "cycle": cycle_idx,
                        "item_label": target_item.label,
                        "pick_xy_m": [round(float(target_item.center_base[0]), 4), round(float(target_item.center_base[1]), 4)],
                        "drop_xy_m": [round(float(box.center_base[0]), 4), round(float(box.center_base[1]), 4)],
                        "perception_backend": pstats.backend,
                        "error": err_msg,
                        "removed_from_pick_spot": False,
                        "items_remaining_after": items_remaining,
                        "artifacts": {"before": str(before_path)},
                        "timing_s": {
                            "gemini_thinking_s": 0.0,
                            "capture_s": 0.0 if reused_scan else round(capture_s, 4),
                            "sam3_wall_s": 0.0 if reused_scan else round(pstats.sam3_wall_s, 4),
                            "rgbd_localize_s": 0.0 if reused_scan else round(pstats.rgbd_localize_s, 4),
                            "ik_plan_s": round(ik_s, 4),
                            "motion_s": 0.0,
                            "verify_s": 0.0,
                            "cycle_total_s": round(time.perf_counter() - t_cyc0, 4),
                            "artifact_save_s": 0.0,
                        },
                    }
                )
                break

            post_mode = "q_observe" if use_fast_observe else "q_start"
            print(
                f"[pick-box] Cycle #{cycle_idx} ({pstats.backend}{' cached' if reused_scan else ''}): "
                f"item={target_item.label} ({target_item.center_base[0]:.3f},{target_item.center_base[1]:.3f}) "
                f"-> box=({plan.drop_target_xy[0]:.3f},{plan.drop_target_xy[1]:.3f}) -> {post_mode} | "
                f"sam3={0.0 if reused_scan else pstats.sam3_wall_s:.3f}s "
                f"rgbd={0.0 if reused_scan else pstats.rgbd_localize_s:.3f}s ik={ik_s:.3f}s",
                flush=True,
            )

            # 3. Execute motion at true 50 Hz; lightweight 10 Hz RGB-only video callback
            frames: list[tuple[np.ndarray, str]] = []

            def _on_frame(_m: dict, lbl: str) -> None:
                if args.no_video:
                    return
                rgb_f = cam.get_latest_rgb_fast()
                if rgb_f is not None:
                    frames.append((rgb_f, lbl))

            grip_log: dict[str, dict[str, float]] = {}

            def _on_phase(phase: str) -> None:
                tel = follower.latest_gripper_telemetry
                grip_log[phase] = tel
                print(f"[pick-box]   phase {phase:14s} gripper={tel}", flush=True)

            t_mot0 = time.perf_counter()
            if not args.no_video and hasattr(cam, "start_video_stream"):
                cam.start_video_stream()
            try:
                res = ctrl.execute_plan(
                    dl,
                    plan,
                    stage=args.stage,
                    frame_callback=_on_frame,
                    phase_callback=_on_phase,
                    gripper_telemetry_fn=lambda: follower.latest_gripper_telemetry,
                    initial_q_cmd=follower.current_arm_target_q,
                )
                moved_any = True
            except Exception as exc:  # noqa: BLE001
                motion_s = time.perf_counter() - t_mot0
                print(f"[pick-box] Cycle #{cycle_idx} EXECUTION ERROR: {exc}", flush=True)
                cycles_report.append(
                    {
                        "cycle": cycle_idx,
                        "item_label": target_item.label,
                        "pick_xy_m": [round(float(target_item.center_base[0]), 4), round(float(target_item.center_base[1]), 4)],
                        "drop_xy_m": [round(float(plan.drop_target_xy[0]), 4), round(float(plan.drop_target_xy[1]), 4)],
                        "perception_backend": pstats.backend,
                        "error": str(exc),
                        "gripper_telemetry": grip_log,
                        "removed_from_pick_spot": False,
                        "items_remaining_after": items_remaining,
                        "artifacts": {"before": str(before_path)},
                        "timing_s": {
                            "gemini_thinking_s": 0.0,
                            "capture_s": 0.0 if reused_scan else round(capture_s, 4),
                            "sam3_wall_s": 0.0 if reused_scan else round(pstats.sam3_wall_s, 4),
                            "rgbd_localize_s": 0.0 if reused_scan else round(pstats.rgbd_localize_s, 4),
                            "ik_plan_s": round(ik_s, 4),
                            "motion_s": round(motion_s, 4),
                            "verify_s": 0.0,
                            "cycle_total_s": round(time.perf_counter() - t_cyc0, 4),
                            "artifact_save_s": 0.0,
                        },
                    }
                )
                session_error = str(exc)
                break
            finally:
                if hasattr(cam, "stop_video_stream"):
                    cam.stop_video_stream()
            motion_s = time.perf_counter() - t_mot0

            # 4. Settled physical verification after release (also serves as next cycle's scan!)
            t_ver0 = time.perf_counter()
            time.sleep(0.35)
            meas_after_arm = follower.get_measurements()
            q_after = np.array([float(meas_after_arm[JOINT_POSITION_KEYS[j]]) for j in ARM_JOINTS], dtype=np.float64)
            t_vcap0 = time.perf_counter()
            meas_after_cam = cam.get_measurements()
            rgb_after = np.asarray(meas_after_cam[OVERHEAD_CAM], dtype=np.uint8)
            dep_after = np.asarray(meas_after_cam[OVERHEAD_CAM_DEPTH], dtype=np.float32)
            vcap_s = time.perf_counter() - t_vcap0
            items_after, box_after, pstats_after = detect_items_and_box_rgbd_with_stats(
                rgb_after,
                dep_after,
                ctrl.cal.camera,
                sam3_client=ctrl.sam3_client,
                require_sam3=args.require_sam3,
                item_prompts=item_prompts,
                box_prompts=box_prompts,
                safety=ctrl.safety,
                q_arm=q_after,
            )
            verify_s = time.perf_counter() - t_ver0
            items_remaining = len(items_after)

            orig_xy = target_item.center_base[:2]
            still_at_orig = any(
                float(np.linalg.norm(it.center_base[:2] - orig_xy)) < 0.06 for it in items_after
            )
            removed = not still_at_orig
            bu, bv = int(round(box.centroid_uv[0])), int(round(box.centroid_uv[1]))
            y1, y2 = max(0, bv - 70), min(rgb.shape[0], bv + 70)
            x1, x2 = max(0, bu - 70), min(rgb.shape[1], bu + 70)
            box_rgb_delta = float(
                np.mean(np.abs(rgb_after[y1:y2, x1:x2].astype(np.float32) - rgb[y1:y2, x1:x2].astype(np.float32)))
            )

            cycle_total_s = time.perf_counter() - t_cyc0

            # 5. Save artifacts (excluded from core control cycle_total_s, logged separately)
            t_art0 = time.perf_counter()
            stem = f"rollout_{session_tag}_c{cycle_idx:02d}"
            vid_path, sheet_path = (
                ("", "") if args.no_video else _save_rollout_artifacts(frames, args.out_dir, stem)
            )
            after_path = args.out_dir / f"{stem}_after.png"
            cv2.imwrite(
                str(after_path),
                _annotate_scene(rgb_after, items_after, box_after, title=f"CYCLE #{cycle_idx} AFTER"),
            )
            artifact_save_s = time.perf_counter() - t_art0

            if removed:
                items_placed += 1
                consecutive_misses = 0
            else:
                consecutive_misses += 1

            cycles_report.append(
                {
                    "cycle": cycle_idx,
                    "item_label": target_item.label,
                    "pick_xy_m": [round(float(target_item.center_base[0]), 4), round(float(target_item.center_base[1]), 4)],
                    "drop_xy_m": [round(float(plan.drop_target_xy[0]), 4), round(float(plan.drop_target_xy[1]), 4)],
                    "perception_backend": pstats.backend,
                    "reused_prev_verify_scan": reused_scan,
                    "sam3_server_timing_ms": pstats.sam3_server_timing_ms,
                    "sam3_error": pstats.sam3_error,
                    "gripper_telemetry": grip_log,
                    "removed_from_pick_spot": removed,
                    "items_remaining_after": items_remaining,
                    "box_interior_rgb_delta": round(box_rgb_delta, 2),
                    "execution_result": res,
                    "artifacts": {
                        "before": str(before_path),
                        "after": str(after_path),
                        "sheet": sheet_path,
                        "video": vid_path,
                    },
                    "timing_s": {
                        "gemini_thinking_s": 0.0,
                        "capture_s": 0.0 if reused_scan else round(capture_s, 4),
                        "sam3_wall_s": 0.0 if reused_scan else round(pstats.sam3_wall_s, 4),
                        "rgbd_localize_s": 0.0 if reused_scan else round(pstats.rgbd_localize_s, 4),
                        "ik_plan_s": round(ik_s, 4),
                        "motion_s": round(motion_s, 4),
                        "verify_s": round(verify_s, 4),
                        "cycle_total_s": round(cycle_total_s, 4),
                        "artifact_save_s": round(artifact_save_s, 4),
                    },
                }
            )

            if not args.loop or items_remaining == 0:
                break
            if consecutive_misses >= int(args.max_consecutive_failures):
                print(
                    f"[pick-box] Stopping --loop after {consecutive_misses} consecutive failed pick(s)."
                )
                break
            # Reuse this settled post-drop scan directly as the next cycle's perception!
            cached_scan = (rgb_after, items_after, box_after, pstats_after, vcap_s)

        # In fast `--loop` mode, return to `q_initial` ONCE at the very end when tabletop is cleared
        if use_fast_observe and moved_any and not args.no_return_start and not session_error:
            print("[pick-box] Tabletop loop finished; returning arm once to initial pose...", flush=True)
            t_ret0 = time.perf_counter()
            ctrl.move_to_pose(
                dl,
                q_initial,
                grip_norm=1.0,
                initial_q_cmd=follower.current_arm_target_q,
                label="final_return_start",
            )
            final_return_s = time.perf_counter() - t_ret0
    except KeyboardInterrupt:
        session_error = "KeyboardInterrupt"
        print("\n[pick-box] Interrupted by user (Ctrl+C); saving report and closing safely...", flush=True)
    finally:
        follower.close()
        cam.close()
        if ctrl.sam3_client is not None:
            ctrl.sam3_client.close()

        session_total_s = time.perf_counter() - t_session0
        report = {
            "session_tag": session_tag,
            "mode": args.mode,
            "stage": args.stage,
            "loop": bool(args.loop),
            "fast_observe_chaining": use_fast_observe,
            "sam3_url": args.sam3_url,
            "require_sam3": bool(args.require_sam3),
            "grip_max_lead_mm": float(args.grip_max_lead_mm),
            "max_joint_speed_rad_s": float(args.max_joint_speed),
            "gemini_runtime_intervention_s": 0.0,
            "hardware_init_s": round(hw_init_s, 4),
            "final_return_s": round(final_return_s, 4),
            "session_total_s": round(session_total_s, 4),
            "items_placed": items_placed,
            "items_remaining": items_remaining,
            "session_error": session_error,
            "cycles": cycles_report,
        }
        report_path = args.out_dir / f"timing_report_{session_tag}.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _print_timing_table(report)
        print(f"[pick-box] Saved timing report: {report_path}")
    return 1 if session_error else 0


if __name__ == "__main__":
    sys.exit(main())
