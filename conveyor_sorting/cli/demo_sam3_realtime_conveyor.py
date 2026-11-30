"""Real-time non-freezing Jetson Thor SAM 3 moving conveyor sorting demo.

Unlike frozen-sim demos, MuJoCo physics and 30 fps video recording keep running
continuously during every live Jetson Thor SAM 3 HTTP inference call — matching
real wall-clock inference latency 1:1 with zero pause/freeze.

Conveyor belt speed is set to half speed (vy = -0.0225 m/s) so all 4 mixed items
(3 front-up direct_sort + 1 back-up flipped_and_sorted) glide smoothly down the
belt while SAM 3 runs live on Thor, and every item lands front-up (final_nz > 0.85)
in its target sorting bin.
"""

from __future__ import annotations

import json
import os
import time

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
from conveyor_sorting.simulation.multi_item_scene import load_scene_items_config


def _draw_hud(
    rgb: np.ndarray,
    *,
    sim_t: float,
    vy_cmd: float,
    vy_est: float,
    is_inferring: bool,
    phase: str,
    total_infer_s: float,
    infer_calls: int,
) -> np.ndarray:
    """Draws a clean non-intrusive real-time status HUD onto a 1280x720 RGB frame."""
    frame = rgb.copy()
    # Semi-transparent dark banner at top-left
    overlay = frame.copy()
    cv2.rectangle(overlay, (14, 14), (660, 108), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, frame)

    border_col = (255, 190, 40) if is_inferring else (70, 215, 130)
    cv2.rectangle(frame, (14, 14), (660, 108), border_col, 2)

    line1 = f"REAL-TIME 1:1 SIM  t = {sim_t:5.2f}s  |  Belt vy = {vy_cmd:+.4f} m/s (est {vy_est:+.4f})"
    if is_inferring:
        status = f"LIVE THOR SAM 3 INFERENCE ({phase}) - BELT CONTINUOUSLY MOVING"
    else:
        status = f"ROBOT ACTIVE: {phase}  |  SAM3 calls={infer_calls} ({total_infer_s:.1f}s)"
    cv2.putText(frame, line1, (26, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 244, 248), 1, cv2.LINE_AA)
    cv2.putText(frame, status, (26, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.56, border_col, 2, cv2.LINE_AA)
    return frame


def main() -> int:
    cfg_data = load_scene_items_config()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Half of the original -0.045 m/s belt speed -> -0.0225 m/s
    vy = -0.0225
    # 4 distinct-zone items: 3 front-up (direct_sort) + 1 back-up (cookie_orange -> flip 180 -> sort)
    # Spaced 16 cm apart starting slightly upstream (+0.14..+0.62) so item 0 enters pick zone right after speed probe.
    placements = (
        _spec_for(cfg_data, "protein_bar", 0.12, yaw=-0.35, front_up=True, x_m=0.355, name_prefix="rt0"),
        _spec_for(cfg_data, "cookie_orange", 0.28, yaw=0.48, front_up=False, x_m=0.345, name_prefix="rt1"),
        _spec_for(cfg_data, "choco_tin", 0.64, yaw=-0.62, front_up=True, x_m=0.365, name_prefix="rt2"),
        _spec_for(cfg_data, "pork_can", 0.78, yaw=0.40, front_up=True, x_m=0.350, name_prefix="rt3"),
    )

    m, d, c = _build_moving_scene(
        cfg_data,
        placements,
        belt_speed_y=vy,
        conveyor_half_len_y=0.86,
        seed=404,
    )
    ctrl = MultiItemSortingController(
        m,
        d,
        c,
        cfg_data=cfg_data,
        realtime_perception=True,
    )

    vid_path = OUTPUTS_DIR / "sam3_moving_4zones_realtime.mp4"
    writer = imageio.get_writer(str(vid_path), fps=30, macro_block_size=1)
    r_vid = mujoco.Renderer(m, height=720, width=1280)
    last_cap = [-1.0]
    frame_count = [0]
    keyframe_samples: list[tuple[float, np.ndarray]] = []
    next_kf_t = [0.0]

    def on_step(data_cur: mujoco.MjData) -> None:
        t_cur = float(data_cur.time)
        if t_cur - last_cap[0] >= 1.0 / 30.0 - 1e-9:
            last_cap[0] = t_cur
            r_vid.update_scene(data_cur, camera="main_camera")
            rgb = r_vid.render()
            done_infer_s = sum(log["wall_s"] for log in ctrl.perception_call_logs)
            frame = _draw_hud(
                rgb,
                sim_t=t_cur,
                vy_cmd=vy,
                vy_est=ctrl.belt_vy_est,
                is_inferring=ctrl.is_inferring,
                phase=ctrl.current_phase,
                total_infer_s=done_infer_s,
                infer_calls=len(ctrl.perception_call_logs),
            )
            writer.append_data(frame)
            frame_count[0] += 1
            if t_cur >= next_kf_t[0]:
                keyframe_samples.append((t_cur, frame.copy()))
                next_kf_t[0] = t_cur + 2.5

    t_wall_start = time.perf_counter()
    try:
        res = ctrl.run_episode(frame_cb=on_step)
    finally:
        r_vid.close()
        writer.close()
    total_wall_s = time.perf_counter() - t_wall_start
    phys = _evaluate_physical_placements(m, d, placements, cfg_data)

    # Save 12-panel contact sheet covering the entire real-time video
    sheet_path = OUTPUTS_DIR / "sam3_moving_4zones_realtime_contact_sheet.png"
    if keyframe_samples:
        pick_idxs = np.linspace(0, len(keyframe_samples) - 1, min(12, len(keyframe_samples)), dtype=int)
        cols, rows = 4, 3
        cw, ch = 480, 270
        cs = Image.new("RGB", (cols * cw, rows * ch), (20, 20, 24))
        for k, si in enumerate(pick_idxs):
            _, fr = keyframe_samples[int(si)]
            im = Image.fromarray(fr).resize((cw, ch), Image.Resampling.BILINEAR)
            cs.paste(im, ((k % cols) * cw, (k // cols) * ch))
        cs.save(sheet_path)

    total_infer_wall_s = sum(log["wall_s"] for log in ctrl.perception_call_logs)
    total_infer_sim_s = sum(log["sim_dt_s"] for log in ctrl.perception_call_logs)
    report = {
        "belt_speed_y_cmd": vy,
        "belt_speed_y_est": round(float(ctrl.belt_vy_est), 4),
        "video_path": str(vid_path),
        "contact_sheet_path": str(sheet_path),
        "video_frames": frame_count[0],
        "video_duration_s": round(frame_count[0] / 30.0, 2),
        "sim_duration_s": round(res.sim_duration_s, 2),
        "episode_wall_s": round(total_wall_s, 2),
        "sam3_calls": len(ctrl.perception_call_logs),
        "sam3_total_wall_s": round(total_infer_wall_s, 2),
        "sam3_total_sim_advanced_s": round(total_infer_sim_s, 2),
        "sam3_call_logs": ctrl.perception_call_logs,
        "direct_sorted": res.direct_sorted_count,
        "flipped_sorted": res.flipped_sorted_count,
        "exceptions": res.exceptions,
        "phys": phys,
    }
    out_json = OUTPUTS_DIR / "sam3_realtime_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[REALTIME] video={vid_path} ({report['video_duration_s']}s, {frame_count[0]} frames) | "
        f"SAM3={len(ctrl.perception_call_logs)} calls, wall={total_infer_wall_s:.2f}s, "
        f"sim_advanced_during_sam3={total_infer_sim_s:.2f}s | "
        f"vy_est={ctrl.belt_vy_est:+.4f} direct={res.direct_sorted_count} flipped={res.flipped_sorted_count} "
        f"nz={[x['final_nz'] for x in phys]}",
        flush=True,
    )

    assert abs(ctrl.belt_vy_est - vy) < 0.005, f"Bad vy est: {ctrl.belt_vy_est} vs {vy}"
    assert all(x["in_expected_zone"] for x in phys), f"Realtime sorting failed: {phys} | exc={res.exceptions}"
    assert len({tuple(x["in_zones"]) for x in phys}) == 4, f"Expected 4 distinct zones: {phys}"
    assert res.direct_sorted_count == 3 and res.flipped_sorted_count == 1, (
        f"Expected 3 direct + 1 flipped: direct={res.direct_sorted_count} flipped={res.flipped_sorted_count}"
    )
    assert all(x["final_nz"] > 0.85 for x in phys), f"Not all items front-up: {phys}"
    assert abs(total_infer_sim_s - total_infer_wall_s) < 0.25, (
        f"Sim did not advance 1:1 with SAM3 wall time: sim={total_infer_sim_s} vs wall={total_infer_wall_s}"
    )
    print(f"REAL-TIME SAM 3 DEMO PASSED -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
