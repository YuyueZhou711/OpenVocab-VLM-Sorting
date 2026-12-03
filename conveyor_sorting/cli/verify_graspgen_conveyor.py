"""Staged MuJoCo conveyor simulation verification for Thor SAM 3 + GraspGen 6-DoF sorting.

Follows the @[plugin:robotics] `iteration` staged verification contract:
  - Stage 1: Stationary randomized multi-item conveyor sorting (multi-seed),
             verifying GraspGen 6-DoF grasp selection, physical zone placement,
             front-up orientation, and visual grasp-pose overlay.
  - Stage 2: Moving conveyor 4-zone sorting (vy = -0.045 m/s) with dynamic
             6-DoF GraspGen belt-tracking interception, 180-deg flip, video,
             and contact sheet.
  - Strict physical verification after release and settle (`in_expected_zone`,
    `final_nz`, and non-zero GraspGen execution provenance).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from conveyor_sorting.cli.verify_multi_item_controller import _evaluate_physical_placements
from conveyor_sorting.cli.verify_multi_item_moving import _build_moving_scene
from conveyor_sorting.cli.verify_sam3_conveyor import _spec_for
from conveyor_sorting.control.multi_item_controller import MultiItemSortingController
from conveyor_sorting.paths import OUTPUTS_DIR
from conveyor_sorting.perception.graspgen_client import (
    DEFAULT_GRASPGEN_SERVER_URL,
    FRANKA_PANDA_GRIPPER_DEPTH_M,
    GraspGenRemoteClient,
)
from conveyor_sorting.perception.rgb import camera_intrinsics, camera_world_pose_opencv
from conveyor_sorting.simulation.multi_item_scene import (
    MultiItemSortingScene,
    load_scene_items_config,
)


def _project_world_pt(
    p_w: np.ndarray, t_cw: np.ndarray, k_mat: np.ndarray
) -> tuple[int, int] | None:
    pc = t_cw[:3, :3] @ p_w + t_cw[:3, 3]
    if pc[2] <= 0.02:
        return None
    u = int(round(k_mat[0, 0] * pc[0] / pc[2] + k_mat[0, 2]))
    v = int(round(k_mat[1, 1] * pc[1] / pc[2] + k_mat[1, 2]))
    return (u, v)


def _draw_litegrip_candidate(
    vis_bgr: np.ndarray,
    pad_pos: np.ndarray,
    approach: np.ndarray,
    jaw_axis: np.ndarray,
    t_cw: np.ndarray,
    k_mat: np.ndarray,
    label: str = "",
) -> None:
    """Projects a LiteGrip parallel-jaw wireframe (80 mm opening) onto overhead RGB."""
    half_w = 0.040
    wrist_back = 0.075
    tip_fwd = 0.0158
    pts_w = [
        pad_pos - wrist_back * approach,  # 0: wrist center
        pad_pos - 0.032 * approach,       # 1: palm bar center
        pad_pos - 0.032 * approach - half_w * jaw_axis,  # 2: left base
        pad_pos - 0.032 * approach + half_w * jaw_axis,  # 3: right base
        pad_pos + tip_fwd * approach - half_w * jaw_axis,  # 4: left tip
        pad_pos + tip_fwd * approach + half_w * jaw_axis,  # 5: right tip
        pad_pos,  # 6: pad center
    ]
    uv = [_project_world_pt(p, t_cw, k_mat) for p in pts_w]
    if any(p is None for p in uv):
        return
    for i, j in ((0, 1), (2, 3), (2, 4), (3, 5)):
        cv2.line(vis_bgr, uv[i], uv[j], (0, 255, 0), 3, cv2.LINE_AA)
    cv2.circle(vis_bgr, uv[6], 5, (0, 0, 255), -1)
    if label:
        cv2.putText(
            vis_bgr,
            label,
            (max(8, uv[6][0] - 60), max(22, uv[6][1] - 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )


def _render_grasp_overlay(
    ctrl: MultiItemSortingController,
    dets: list,
    out_path: Path,
) -> None:
    ctrl.over_renderer.update_scene(ctrl.data, camera="overhead_camera")
    rgb = ctrl.over_renderer.render().copy()
    vis_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    t_wc = camera_world_pose_opencv(ctrl.data, ctrl.over_cam_id)
    t_cw = np.linalg.inv(t_wc)
    for d in dets:
        if d.mask_bool is not None:
            cm = np.zeros_like(vis_bgr)
            cm[d.mask_bool] = (255, 160, 0)
            vis_bgr = cv2.addWeighted(vis_bgr, 1.0, cm, 0.28, 0)
        if d.grasp_candidates:
            c0 = d.grasp_candidates[0]
            _draw_litegrip_candidate(
                vis_bgr,
                c0.pad_pos_ref,
                c0.approach_vec_ref,
                c0.jaw_axis_ref,
                t_cw,
                ctrl.over_k,
                label=f"{d.label_id or 'item'} g={c0.confidence:.2f} t={c0.tilt_deg:.0f}deg",
            )
    cv2.imwrite(str(out_path), vis_bgr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graspgen-url", default=DEFAULT_GRASPGEN_SERVER_URL)
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "graspgen_conveyor")
    parser.add_argument("--skip-moving", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg_data = load_scene_items_config()

    # Stage 0: Verify Thor GraspGen server health
    gg_client = GraspGenRemoteClient(args.graspgen_url, timeout_s=20.0)
    gg_health = gg_client.health()
    print(f"[Stage 0] Thor GraspGen healthy: {gg_health}", flush=True)

    asymmetric_items = {
        "boxed_drink",
        "brownie_box",
        "choco_tin",
        "cookie_brown",
        "cookie_orange",
        "pork_can",
        "protein_bar",
    }
    report: dict = {"graspgen_health": gg_health, "stationary_trials": []}

    # Stage 1: Stationary randomized multi-item conveyor trials
    scene = MultiItemSortingScene(robot="litearm", belt_speed_y=0.0)
    for idx_t, (tag, seed, n_items, force_front) in enumerate(
        [
            ("seed_42", 42, None, None),
            ("seed_77", 77, None, None),
        ]
    ):
        st = scene.reset(seed=seed, num_items=n_items, force_front_up=force_front)
        ctrl = MultiItemSortingController(
            st.model,
            st.data,
            st.cfg,
            cfg_data=cfg_data,
            use_graspgen=True,
            graspgen_client=gg_client,
        )
        # Save visual GraspGen pose overlay on initial scene of first trial
        if idx_t == 0:
            ctrl._step_sim(ctrl.q_park, ctrl.finger_open)
            init_dets = ctrl._observe_belt(classify=True)
            overlay_path = args.out_dir / "graspgen_stationary_overlay.png"
            _render_grasp_overlay(ctrl, init_dets, overlay_path)
            report["stationary_overlay"] = str(overlay_path)
            print(f"[Stage 1] Saved GraspGen overlay to {overlay_path}", flush=True)

        res = ctrl.run_episode()
        phys = _evaluate_physical_placements(st.model, st.data, st.placements, cfg_data)
        gg_used = sum(1 for x in ctrl.graspgen_logs if x.get("source") == "graspgen")
        gg_fb = sum(1 for x in ctrl.graspgen_logs if x.get("source") != "graspgen")
        trial_rec = {
            "trial": tag,
            "items": [p.item_type for p in st.placements],
            "front_up": [p.front_up for p in st.placements],
            "final_nz": [x["final_nz"] for x in phys],
            "in_expected_zone": [x["in_expected_zone"] for x in phys],
            "direct": res.direct_sorted_count,
            "flipped": res.flipped_sorted_count,
            "exceptions": res.exception_count,
            "graspgen_used": gg_used,
            "graspgen_fallback": gg_fb,
            "graspgen_logs": ctrl.graspgen_logs,
            "duration_s": round(res.sim_duration_s, 2),
        }
        report["stationary_trials"].append(trial_rec)
        print(
            f"[Stage 1] {tag:10s} | items={trial_rec['items']} "
            f"ok={all(trial_rec['in_expected_zone'])} "
            f"direct={res.direct_sorted_count} flipped={res.flipped_sorted_count} "
            f"graspgen={gg_used}/{gg_used + gg_fb} nz={trial_rec['final_nz']}",
            flush=True,
        )
        assert all(x["in_expected_zone"] for x in phys), (
            f"{tag} failed physical zone check: {phys} | logs={ctrl.graspgen_logs}"
        )
        assert res.exception_count == 0, f"{tag} unexpected exceptions: {res.exceptions}"
        assert gg_used > 0, f"{tag} expected GraspGen picks > 0, got logs={ctrl.graspgen_logs}"
        for x in phys:
            if x["item_type"] in asymmetric_items:
                assert x["final_nz"] > 0.70, f"{tag} asymmetric item not front-up! {x}"

    # Stage 2: Moving-conveyor 4-zone episode with live GraspGen 6-DoF belt tracking
    if not args.skip_moving:
        p_mv = (
            _spec_for(cfg_data, "protein_bar", 0.06, yaw=-0.35, front_up=True, x_m=0.355, name_prefix="gmv0"),
            _spec_for(cfg_data, "cookie_orange", 0.22, yaw=0.48, front_up=False, x_m=0.345, name_prefix="gmv1"),
            _spec_for(cfg_data, "choco_tin", 0.38, yaw=-0.62, front_up=True, x_m=0.365, name_prefix="gmv2"),
            _spec_for(cfg_data, "pork_can", 0.54, yaw=0.40, front_up=True, x_m=0.350, name_prefix="gmv3"),
        )
        vy = -0.045
        m_m, d_m, c_m = _build_moving_scene(
            cfg_data, p_mv, belt_speed_y=vy, conveyor_half_len_y=0.72, seed=404
        )
        ctrl_m = MultiItemSortingController(
            m_m,
            d_m,
            c_m,
            cfg_data=cfg_data,
            use_graspgen=True,
            graspgen_client=gg_client,
        )
        frames: list[np.ndarray] = []
        r_vid = mujoco.Renderer(m_m, height=720, width=1280)
        last_cap = [-1.0]

        def on_step(d: mujoco.MjData) -> None:
            if float(d.time) - last_cap[0] >= 1.0 / 30.0 - 1e-9:
                last_cap[0] = float(d.time)
                r_vid.update_scene(d, camera="main_camera")
                frames.append(r_vid.render())

        res_m = ctrl_m.run_episode(frame_cb=on_step)
        r_vid.close()
        phys_m = _evaluate_physical_placements(m_m, d_m, p_mv, cfg_data)

        vid_path = args.out_dir / "graspgen_moving_4zones.mp4"
        imageio.mimsave(str(vid_path), frames, fps=30, macro_block_size=1)
        idxs = np.linspace(0, len(frames) - 1, 8, dtype=int)
        cs = Image.new("RGB", (4 * 640, 2 * 360), (20, 20, 24))
        draw = ImageDraw.Draw(cs)
        for k, fi in enumerate(idxs):
            im = Image.fromarray(frames[fi]).resize((640, 360), Image.Resampling.BILINEAR)
            x0, y0 = (k % 4) * 640, (k // 4) * 360
            cs.paste(im, (x0, y0))
            draw.text((x0 + 10, y0 + 10), f"t={fi / 30.0:.1f}s", fill=(255, 240, 120))
        sheet_path = args.out_dir / "graspgen_moving_4zones_contact_sheet.png"
        cs.save(sheet_path)

        gg_used_m = sum(1 for x in ctrl_m.graspgen_logs if x.get("source") == "graspgen")
        gg_fb_m = sum(1 for x in ctrl_m.graspgen_logs if x.get("source") != "graspgen")
        report["moving_4zones"] = {
            "vy_est": round(float(ctrl_m.belt_vy_est), 4),
            "direct": res_m.direct_sorted_count,
            "flipped": res_m.flipped_sorted_count,
            "exceptions": res_m.exception_count,
            "graspgen_used": gg_used_m,
            "graspgen_fallback": gg_fb_m,
            "graspgen_logs": ctrl_m.graspgen_logs,
            "video": str(vid_path),
            "sheet": str(sheet_path),
            "phys": phys_m,
        }
        print(
            f"[Stage 2] moving_4zones | vy_est={ctrl_m.belt_vy_est:.4f} "
            f"direct={res_m.direct_sorted_count} flipped={res_m.flipped_sorted_count} "
            f"graspgen={gg_used_m}/{gg_used_m + gg_fb_m} "
            f"zones={[x['in_zones'] for x in phys_m]} nz={[x['final_nz'] for x in phys_m]}",
            flush=True,
        )
        assert abs(ctrl_m.belt_vy_est - vy) < 0.008, f"Bad vy est: {ctrl_m.belt_vy_est} vs {vy}"
        assert all(x["in_expected_zone"] for x in phys_m), (
            f"Moving 4-zone failed: {phys_m} | logs={ctrl_m.graspgen_logs}"
        )
        assert len({tuple(x["in_zones"]) for x in phys_m}) == 4, f"Expected 4 distinct zones: {phys_m}"
        assert gg_used_m > 0, f"Expected GraspGen picks > 0 on moving belt, logs={ctrl_m.graspgen_logs}"
        assert all(x["final_nz"] > 0.85 for x in phys_m), f"Not all front-up: {phys_m}"

    report_path = args.out_dir / "graspgen_conveyor_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL PASS] Report saved to {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
