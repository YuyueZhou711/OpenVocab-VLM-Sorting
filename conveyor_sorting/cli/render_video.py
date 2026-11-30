"""Renders the Photo-2-styled 1080p real-time (1x) simulation video with Wrist Camera View PiP."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from conveyor_sorting.paths import OUTPUTS_DIR
from conveyor_sorting.simulation.scene_builder import CookieSpec, SceneConfig, build_sorting_scene
from conveyor_sorting.control.litearm_controller import LiteArmCookieSorter


def _make_cookie_batch(num_cookies: int) -> tuple[CookieSpec, ...]:
    if num_cookies <= 4:
        return SceneConfig(robot="litearm").cookies[:num_cookies]
    if num_cookies == 6:
        return (
            CookieSpec("cookie_orange_0", "orange", 0.355, 0.04, 0.03),
            CookieSpec("cookie_brown_0", "brown", 0.365, 0.14, -0.04),
            CookieSpec("cookie_brown_1", "brown", 0.352, 0.24, 0.05),
            CookieSpec("cookie_orange_1", "orange", 0.366, 0.34, -0.03),
            CookieSpec("cookie_orange_2", "orange", 0.356, 0.44, 0.04),
            CookieSpec("cookie_brown_2", "brown", 0.364, 0.53, -0.02),
        )
    rng = np.random.default_rng(2026)
    out: list[CookieSpec] = []
    counts = {"orange": 0, "brown": 0}
    y_step = 0.105
    y0 = 0.02
    for i in range(num_cookies):
        kind = "orange" if (i % 3 != 1) else "brown"
        if i % 2 == 1:
            kind = "brown" if i % 4 == 1 else "orange"
        idx = counts[kind]
        counts[kind] += 1
        out.append(
            CookieSpec(
                f"cookie_{kind}_{idx}",
                kind,
                float(0.36 + rng.uniform(-0.010, 0.010)),
                float(y0 + i * y_step),
                float(rng.uniform(-0.08, 0.08)),
            )
        )
    return tuple(out)


def _aces_filmic(x: np.ndarray) -> np.ndarray:
    """ACES-fit filmic tone curve operating on linear-ish normalized [0,1] RGB."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def apply_dof_composite(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    focus_m: float = 0.72,
    focal_range_m: float = 0.28,
    max_blur_sigma: float = 1.6,
) -> np.ndarray:
    """Applies subtle physical-style depth-of-field blur based on MuJoCo depth buffer (metres)."""
    # Keep background/floor softly blurred while keeping boxes + conveyor pick zone tack-sharp
    dist = np.abs(depth_m - focus_m)
    coc = np.clip((dist - 0.14) / max(focal_range_m, 1e-4), 0.0, 1.0)
    # Ignore invalid infinity depths or clamp gracefully
    coc = np.where(np.isfinite(depth_m) & (depth_m > 0.05), coc, 0.85)
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=max_blur_sigma, sigmaY=max_blur_sigma)
    alpha = (coc * 0.65)[:, :, None].astype(np.float32)
    out = rgb.astype(np.float32) * (1.0 - alpha) + blurred.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_film_grade(
    rgb: np.ndarray,
    gains: tuple[float, float, float] = (0.98, 1.01, 1.05),
    saturation: float = 1.03,
    contrast: float = 1.03,
    vignette_strength: float = 0.13,
    grain_sigma: float = 0.6,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Applies gentle ACES-like filmic curve, palette gains, S-curve contrast, vignette, and micro-grain BEFORE HUD."""
    img = rgb.astype(np.float32) / 255.0

    # Gentle hybrid S-curve + soft highlight roll-off (preserves calibrated diffuse values without crushing)
    gain_arr = np.array(gains, dtype=np.float32).reshape(1, 1, 3)
    img = np.clip(img * gain_arr, 0.0, 1.4)
    filmic = _aces_filmic(img * 1.18)
    img = 0.80 * np.clip(img, 0.0, 1.0) + 0.20 * filmic

    # Mild S-curve contrast around mid-gray
    img = np.clip(0.5 + (img - 0.5) * contrast, 0.0, 1.0)

    # Saturation boost in luma-preserving space
    luma = (0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2])[:, :, None]
    img = np.clip(luma + (img - luma) * saturation, 0.0, 1.0)

    # Soft studio vignette
    if vignette_strength > 0.0:
        h, w = img.shape[:2]
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        r2 = np.clip((xs * xs + ys * ys) * 0.5, 0.0, 1.0)
        vig = (1.0 - vignette_strength * (r2 ** 1.4))[:, :, None]
        img *= vig

    out = img * 255.0
    if grain_sigma > 0.0:
        r_gen = rng if rng is not None else np.random.default_rng(1234)
        grain = r_gen.normal(0.0, grain_sigma, size=(img.shape[0], img.shape[1], 1)).astype(np.float32)
        out += grain

    return np.clip(out, 0, 255).astype(np.uint8)


def add_hud_overlay(
    main_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    sim_time_s: float,
    placed_orange: int,
    placed_brown: int,
) -> np.ndarray:
    """Composites main view + bottom-left Wrist Camera View PiP + 1x badge + 03 · MUJOCO SIMULATION."""
    frame = main_rgb.copy()
    h, w = frame.shape[:2]  # 1080, 1920

    # Scale Wrist Camera View PiP relative to 1080p frame: 288x171 at 1920x1080 (1/2 of original 576x342)
    scale = h / 1080.0
    pip_w = int(round(288 * scale))
    pip_h = int(round(171 * scale))
    hdr_h = max(18, int(round(22 * scale)))
    margin = max(10, int(round(18 * scale)))
    x0, y1 = margin, h - margin
    y0 = y1 - (pip_h + hdr_h)

    # Outer dark border
    cv2.rectangle(frame, (x0 - 2, y0 - 2), (x0 + pip_w + 2, y1 + 2), (140, 145, 155), thickness=2)
    # Dark header bar "Wrist Camera View"
    cv2.rectangle(frame, (x0, y0), (x0 + pip_w, y0 + hdr_h), (26, 28, 34), thickness=-1)
    cv2.putText(
        frame,
        "Wrist Camera View",
        (x0 + max(6, int(round(8 * scale))), y0 + hdr_h - max(5, int(round(6 * scale)))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44 * scale,
        (235, 238, 242),
        1,
        cv2.LINE_AA,
    )
    # Wrist camera RGB resized into inset body
    wrist_resized = cv2.resize(wrist_rgb, (pip_w, pip_h), interpolation=cv2.INTER_AREA)
    frame[y0 + hdr_h : y1, x0 : x0 + pip_w] = wrist_resized

    # 2. Top-right blue "1x" speed badge
    bx0, by0, bx1, by1 = w - 128, 16, w - 16, 92
    cv2.rectangle(frame, (bx0, by0), (bx1, by1), (26, 115, 224), thickness=-1)
    cv2.putText(
        frame,
        "1x",
        (bx0 + 25, by0 + 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.75,
        (255, 255, 255),
        4,
        cv2.LINE_AA,
    )

    # 3. Bottom-right dark translucent banner "03 · MUJOCO SIMULATION"
    banner_w = 588
    banner_h = 68
    rx0, ry0 = w - banner_w - 18, h - banner_h - 18
    rx1, ry1 = w - 18, h - 18
    roi = frame[ry0:ry1, rx0:rx1].astype(np.float32)
    dark = np.zeros_like(roi)
    dark[:] = (22, 24, 30)
    frame[ry0:ry1, rx0:rx1] = np.clip(roi * 0.35 + dark * 0.65, 0, 255).astype(np.uint8)
    cv2.putText(
        frame,
        "03",
        (rx0 + 22, ry0 + 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (242, 244, 248),
        3,
        cv2.LINE_AA,
    )
    # Center dot matching Photo 2
    cv2.circle(frame, (rx0 + 82, ry0 + 35), 4, (242, 244, 248), -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        "MUJOCO SIMULATION",
        (rx0 + 102, ry0 + 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (242, 244, 248),
        3,
        cv2.LINE_AA,
    )

    return frame


def _render_frame_rgb_with_opts(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    camera: str,
    target_w: int,
    target_h: int,
    supersample: int,
    use_dof: bool,
) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render()
    if use_dof:
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=camera)
        depth_m = renderer.render()
        renderer.disable_depth_rendering()
        rgb = apply_dof_composite(rgb, depth_m)
    if supersample > 1 and (rgb.shape[1] != target_w or rgb.shape[0] != target_h):
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return rgb


def render_sorting_video(
    out_mp4: str | Path | None = None,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
    supersample: int = 2,
    use_dof: bool = True,
    motion_blur: bool = False,
    camera: str = "main_camera",
    robot: str = "yam",
    params_path: str | Path | None = None,
    num_cookies: int | None = None,
) -> Path:
    default_name = "litearm_cookie_sorting.mp4" if robot == "litearm" else "yam_pro_cookie_sorting.mp4"
    out_path = (
        Path(out_mp4)
        if out_mp4 is not None
        else OUTPUTS_DIR / default_name
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eff_cookies = 8 if (num_cookies is None and robot == "litearm") else (num_cookies or 4)
    cookies = _make_cookie_batch(eff_cookies) if robot == "litearm" else SceneConfig().cookies
    half_len = max(0.56, max(c.init_y for c in cookies) + 0.065)
    cfg = SceneConfig(
        robot=robot,
        conveyor_half_len_y=half_len,
        belt_speed_y=-0.048 if eff_cookies >= 6 else -0.050,
        cookies=cookies,
    )
    spec, cfg = build_sorting_scene(cfg)
    render_w = width * max(1, int(supersample))
    render_h = height * max(1, int(supersample))
    if spec.visual.global_.offwidth < render_w:
        spec.visual.global_.offwidth = render_w
    if spec.visual.global_.offheight < render_h:
        spec.visual.global_.offheight = render_h
    model = spec.compile()
    data = mujoco.MjData(model)

    main_r = mujoco.Renderer(model, height=render_h, width=render_w)
    wrist_r = mujoco.Renderer(model, height=171, width=288)

    if robot == "litearm":
        sorter = LiteArmCookieSorter(model, data, cfg, params=params_path)
        wrist_cam_name = "litearm_hand"
    else:
        from conveyor_sorting.control.yam_controller import MovingBeltSorter

        sorter = MovingBeltSorter(model, data, cfg)
        wrist_cam_name = "yam_wrist_camera"
    frame_period = 1.0 / float(fps)
    half_period = frame_period * 0.5
    next_frame_t = [0.0]
    writer = imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=1,
    )

    frames_written = [0]
    contact_samples: list[np.ndarray] = []
    sample_times = [0.6, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.5] if eff_cookies >= 7 else (
        [0.6, 2.2, 4.4, 6.8, 9.2, 11.8, 14.4, 17.4] if eff_cookies >= 6 else [0.4, 1.3, 2.3, 4.2, 6.2, 8.6, 10.6, 13.0]
    )
    sample_idx = [0]
    subframe_buf: list[np.ndarray] = []
    next_subframe_t = [0.0]
    grain_rng = np.random.default_rng(2026)
    t_start_wall = time.perf_counter()

    def on_step(d: mujoco.MjData) -> None:
        t_cur = float(d.time)
        if motion_blur:
            if t_cur + 1e-9 >= next_subframe_t[0]:
                next_subframe_t[0] += half_period
                sub_rgb = _render_frame_rgb_with_opts(
                    main_r, d, camera, width, height, supersample, use_dof
                )
                subframe_buf.append(sub_rgb)
                if len(subframe_buf) < 2:
                    return
                main_rgb = (
                    0.5 * subframe_buf[0].astype(np.float32) + 0.5 * subframe_buf[1].astype(np.float32)
                ).astype(np.uint8)
                subframe_buf.clear()
                next_frame_t[0] += frame_period
            else:
                return
        else:
            if t_cur + 1e-9 < next_frame_t[0]:
                return
            next_frame_t[0] += frame_period
            main_rgb = _render_frame_rgb_with_opts(
                main_r, d, camera, width, height, supersample, use_dof
            )

        # Apply filmic grade to main view BEFORE HUD so badges and PiP stay crisp
        main_graded = apply_film_grade(main_rgb, rng=grain_rng)

        wrist_r.update_scene(d, camera=wrist_cam_name)
        wrist_rgb = wrist_r.render()
        if robot == "litearm":
            n_orange = sorter.placed_by_kind.get("orange", 0)
            n_brown = sorter.placed_by_kind.get("brown", 0)
        else:
            n_orange = sorter.placed_counts["orange"]
            n_brown = sorter.placed_counts["brown"]
        comp = add_hud_overlay(
            main_graded,
            wrist_rgb,
            t_cur,
            n_orange,
            n_brown,
        )
        writer.append_data(comp)
        frames_written[0] += 1
        if sample_idx[0] < len(sample_times) and t_cur >= sample_times[sample_idx[0]]:
            thumb = cv2.resize(cv2.cvtColor(comp, cv2.COLOR_RGB2BGR), (640, 360), interpolation=cv2.INTER_AREA)
            cv2.putText(thumb, f"t={t_cur:.1f}s", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            contact_samples.append(thumb)
            sample_idx[0] += 1

    try:
        res = sorter.run_episode(max_time_s=max(26.0, 4.0 * len(cookies) + 6.0), frame_cb=on_step)
    finally:
        writer.close()

    elapsed_s = time.perf_counter() - t_start_wall
    if contact_samples:
        while len(contact_samples) < 8:
            contact_samples.append(np.zeros_like(contact_samples[0]))
        grid = np.vstack([
            np.hstack(contact_samples[0:4]),
            np.hstack(contact_samples[4:8]),
        ])
        sheet_name = "litearm_video_contact_sheet.png" if robot == "litearm" else "video_contact_sheet.png"
        sheet_path = out_path.parent / sheet_name
        cv2.imwrite(str(sheet_path), grid)
        print(f"Saved contact sheet -> {sheet_path}")

    print(
        f"Rendered {frames_written[0]} frames ({res.sim_duration_s:.2f}s @ {fps}fps, "
        f"supersample={supersample}x, dof={use_dof}, motion_blur={motion_blur}) in {elapsed_s:.1f}s "
        f"-> {out_path} | success={res.success} ({res.placed_cookies}/{res.total_cookies})"
    )
    if not res.success:
        raise RuntimeError(f"Video episode failed verification: {res.details}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, default=None, help="Output MP4 path")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--supersample", type=int, choices=[1, 2], default=2)
    parser.add_argument("--dof", dest="dof", action="store_true", default=True)
    parser.add_argument("--no-dof", dest="dof", action="store_false")
    parser.add_argument("--motion-blur", action="store_true", default=False)
    parser.add_argument("--camera", type=str, default="main_camera")
    parser.add_argument("--robot", choices=["yam", "litearm"], default="yam")
    parser.add_argument("--params", type=str, default=None, help="Path to litearm_controller_params.yaml")
    parser.add_argument("--num-cookies", type=int, default=None, help="Number of cookies on belt (default: 6 for litearm, 4 for yam)")
    args = parser.parse_args()
    render_sorting_video(
        out_mp4=args.output,
        fps=args.fps,
        width=args.width,
        height=args.height,
        supersample=args.supersample,
        use_dof=args.dof,
        motion_blur=args.motion_blur,
        camera=args.camera,
        robot=args.robot,
        params_path=args.params,
        num_cookies=args.num_cookies,
    )


if __name__ == "__main__":
    main()
