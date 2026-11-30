"""Staged verification script for LiteArm moving-belt perception and single-cookie pick-and-place."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from conveyor_sorting.simulation.scene_builder import CookieSpec, SceneConfig, build_sorting_scene
from conveyor_sorting.control.litearm_controller import LiteArmCookieSorter, load_controller_params
from conveyor_sorting.perception.rgb import camera_intrinsics, camera_world_pose_opencv, detect_cookies_on_belt


def run_stage_1_perception(cfg: SceneConfig) -> bool:
    print("=== Stage 1: Overhead RGB Perception & Robot Mask Verification ===")
    spec, cfg = build_sorting_scene(cfg)
    model = spec.compile()
    data = mujoco.MjData(model)
    sorter = LiteArmCookieSorter(model, data, cfg)
    sorter.reset_to_park()
    for _ in range(int(round(0.40 / sorter.dt))):
        sorter._step_sim(sorter.q_park, sorter.finger_open)

    cam_id = sorter.over_cam_id
    sorter.over_renderer.update_scene(data, camera="overhead_camera")
    rgb = sorter.over_renderer.render()
    t_wc = camera_world_pose_opencv(data, cam_id)
    rmask = sorter.ik.build_robot_mask_from_fk(
        data.qpos[sorter.arm_qpos],
        float(data.qpos[sorter.grip_r_qadr]),
        sorter.over_k,
        t_wc,
        sorter.over_w,
        sorter.over_h,
        radius_pad_m=float(sorter.params["perception"]["robot_mask_pad_m"]),
    )
    dets = detect_cookies_on_belt(
        rgb,
        sorter.over_k,
        t_wc,
        belt_x_range=(cfg.conveyor_x - 0.075, cfg.conveyor_x + 0.075),
        belt_y_range=(-cfg.conveyor_half_len_y + 0.03, cfg.conveyor_half_len_y - 0.03),
        z_plane_m=cfg.conveyor_top_z + cfg.cookie_h * 0.5,
        robot_mask=rmask,
        thresholds=sorter.thresh,
    )

    print(f"Detected {len(dets)} cookies vs GT {len(cfg.cookies)}, tracker vy_est={sorter.tracker.belt_vy_mps:.4f} (true={cfg.belt_speed_y:.4f})")
    max_err_mm = 0.0
    matched = 0
    for ck in cfg.cookies:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ck.name)
        gt = data.xpos[bid][:2]
        best = min(dets, key=lambda d: np.hypot(d.x_m - gt[0], d.y_m - gt[1])) if dets else None
        if best is None:
            print(f"  MISS {ck.name}")
            continue
        err_mm = float(np.hypot(best.x_m - gt[0], best.y_m - gt[1]) * 1000.0)
        max_err_mm = max(max_err_mm, err_mm)
        ok_cls = (best.kind == ck.kind)
        if err_mm < 15.0 and ok_cls:
            matched += 1
        print(f"  {ck.name:16s} gt=({gt[0]:.3f},{gt[1]:+.3f},{ck.kind:6s}) det=({best.x_m:.3f},{best.y_m:+.3f},{best.kind:6s}) err={err_mm:.1f}mm")

    ok = (matched == len(cfg.cookies))
    print(f"Stage 1 result: {'PASS' if ok else 'FAIL'} ({matched}/{len(cfg.cookies)} matched, max_err={max_err_mm:.1f}mm)")
    return ok


def run_stage_2_single_cookie(video_path: Path | None = None) -> bool:
    print("\n=== Stage 2: Single Moving Cookie Pick, Place & Settle Verification ===")
    cfg = SceneConfig(
        robot="litearm",
        belt_speed_y=-0.050,
        cookies=(CookieSpec("cookie_orange_0", "orange", 0.36, 0.14, 0.08),),
    )
    spec, cfg = build_sorting_scene(cfg)
    model = spec.compile()
    data = mujoco.MjData(model)
    sorter = LiteArmCookieSorter(model, data, cfg)

    writer = None
    main_r = None
    if video_path is not None:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        main_r = mujoco.Renderer(model, height=720, width=1280)
        writer = imageio.get_writer(str(video_path), fps=30, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=1)

    next_t = [0.0]

    def on_step(d: mujoco.MjData) -> None:
        if writer is None or main_r is None:
            return
        t = float(d.time)
        if t + 1e-9 >= next_t[0]:
            next_t[0] += 1.0 / 30.0
            main_r.update_scene(d, camera="main_camera")
            writer.append_data(main_r.render())

    try:
        res = sorter.run_episode(max_time_s=15.0, frame_cb=on_step)
    finally:
        if writer is not None:
            writer.close()

    print(f"Stage 2 result: {'PASS' if res.success else 'FAIL'} | placed={res.placed_cookies}/{res.total_cookies} | t={res.sim_duration_s:.2f}s | vy_est={res.belt_vy_est_mps:.4f} | details={res.details}")
    return res.success


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["1", "2", "all"], default="all")
    parser.add_argument("--video", type=Path, default=None)
    args = parser.parse_args()

    ok = True
    if args.stage in ("1", "all"):
        ok = run_stage_1_perception(SceneConfig(robot="litearm", belt_speed_y=-0.050)) and ok
    if args.stage in ("2", "all"):
        ok = run_stage_2_single_cookie(args.video) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
