"""Probe, configure, and verify a new RealSense camera (e.g. D405) from scratch.

Persists factory intrinsics, lens distortion, stream geometry, depth scale,
and visual preset into `<config-dir>/camera_config.json`, initializes an
explicitly uncalibrated `<config-dir>/calib_extrinsics.json` stub (preventing
accidental reuse of stale D435i extrinsics), and saves a 4-panel verification
sheet (RGB, undistorted RGB, raw depth, filtered depth).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

from litearm_sim2real.config_cal import save_camera_config
from litearm_sim2real.constants import (
    CAM_FPS,
    CAM_H,
    CAM_VISUAL_PRESET_DEFAULT,
    CAM_W,
    DEFAULT_CONFIG_DIR,
    OVERHEAD_CAM,
    OVERHEAD_CAM_DEPTH,
    TIP_TCP_OFFSET_Z_M,
)
from litearm_sim2real.real_devices import RealSenseCameraDevice, probe_hardware_readonly


def _colorize_depth(depth_m: np.ndarray, d_min: float = 0.25, d_max: float = 1.05) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 2.0)
    norm = np.clip((depth_m - d_min) / max(1e-3, d_max - d_min), 0.0, 1.0)
    cm = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    cm[~valid] = 0
    return cm


def _write_extrinsics_stub(
    config_dir: Path,
    cam_cfg_dict: dict[str, Any],
    *,
    reset_extrinsics: bool = False,
) -> tuple[Path, str]:
    ext_path = config_dir / "calib_extrinsics.json"
    if ext_path.exists() and not reset_extrinsics:
        existing = json.loads(ext_path.read_text(encoding="utf-8"))
        same_cam = existing.get("camera_serial") == cam_cfg_dict["camera_serial"]
        if same_cam and existing.get("extrinsics_calibrated"):
            # Keep valid extrinsics for the same camera; only refresh intrinsic metadata
            existing["K"] = cam_cfg_dict["K"]
            existing["dist_coeffs"] = cam_cfg_dict["dist_coeffs"]
            existing["distortion_model"] = cam_cfg_dict["distortion_model"]
            existing["depth_scale"] = cam_cfg_dict["depth_scale"]
            existing["image_width"] = cam_cfg_dict["image_width"]
            existing["image_height"] = cam_cfg_dict["image_height"]
            ext_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
            return ext_path, "preserved_matching_calibrated_extrinsics"

    stub = {
        "camera_model": cam_cfg_dict["camera_model"],
        "camera_serial": cam_cfg_dict["camera_serial"],
        "image_width": cam_cfg_dict["image_width"],
        "image_height": cam_cfg_dict["image_height"],
        "depth_scale": cam_cfg_dict["depth_scale"],
        "K": cam_cfg_dict["K"],
        "dist_coeffs": cam_cfg_dict["dist_coeffs"],
        "distortion_model": cam_cfg_dict["distortion_model"],
        "extrinsics_calibrated": False,
        "R_base_cam": None,
        "p_base_cam": None,
        "offset_m": [0.0, 0.0, 0.0],
        "xy_correction": None,
        "depth_z_bias_m": 0.0,
        "tcp_offset": TIP_TCP_OFFSET_Z_M,
        "configured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": (
            "Fresh camera profile initialized without extrinsics. "
            "Do NOT reuse legacy D435i calibration; run hand-eye calibration after connecting LiteArm."
        ),
    }
    ext_path.write_text(json.dumps(stub, indent=2) + "\n", encoding="utf-8")
    return ext_path, "initialized_uncalibrated_stub"


def _build_verify_sheet(
    rgb: np.ndarray,
    dep_raw: np.ndarray,
    dep_filt: np.ndarray,
    k_mat: np.ndarray,
    dist: np.ndarray,
    title_prefix: str,
) -> np.ndarray:
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgr_und = cv2.undistort(bgr, k_mat, dist)

    # Annotate raw RGB with principal point & quadrant guide grid
    p_rgb = bgr.copy()
    cx, cy = int(round(k_mat[0, 2])), int(round(k_mat[1, 2]))
    for frac in (0.25, 0.5, 0.75):
        cv2.line(p_rgb, (int(w * frac), 0), (int(w * frac), h), (220, 220, 220), 1)
        cv2.line(p_rgb, (0, int(h * frac)), (w, int(h * frac)), (220, 220, 220), 1)
    cv2.drawMarker(p_rgb, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(
        p_rgb,
        f"{title_prefix} RGB {w}x{h} (cx={k_mat[0,2]:.1f}, cy={k_mat[1,2]:.1f})",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
    )

    # Annotate undistorted RGB
    pts = np.array([[[100.0, 100.0]], [[w - 100.0, h - 100.0]]], dtype=np.float64)
    und = cv2.undistortPoints(pts, k_mat, dist, P=k_mat).reshape(-1, 2)
    corner_shift = float(np.mean(np.linalg.norm(und - pts.reshape(-1, 2), axis=1)))
    p_und = bgr_und.copy()
    cv2.putText(
        p_und,
        f"Undistorted RGB (fx={k_mat[0,0]:.1f}, corner shift={corner_shift:.2f}px)",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )

    def _depth_panel(dep: np.ndarray, label: str) -> np.ndarray:
        cm = _colorize_depth(dep)
        valid = np.isfinite(dep) & (dep > 0.05) & (dep < 2.0)
        med = float(np.median(dep[valid])) if np.any(valid) else 0.0
        center_patch = dep[h // 2 - 20 : h // 2 + 20, w // 2 - 20 : w // 2 + 20]
        vc = center_patch[(center_patch > 0.05) & (center_patch < 2.0)]
        c_med = float(np.median(vc)) if vc.size else 0.0
        cv2.putText(
            cm,
            f"{label}: valid={valid.mean()*100:.1f}% med={med:.3f}m center={c_med:.3f}m",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
        )
        return cm

    p_draw = _depth_panel(dep_raw, "Raw Depth")
    p_dflt = _depth_panel(dep_filt, "Filtered Depth (Spatial+Temporal)")

    tw, th = 640, 360
    top = np.hstack([cv2.resize(p_rgb, (tw, th)), cv2.resize(p_und, (tw, th))])
    bot = np.hstack([cv2.resize(p_draw, (tw, th)), cv2.resize(p_dflt, (tw, th))])
    return np.vstack([top, bot])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--serial",
        type=str,
        default="",
        help="Target RealSense serial (empty = auto-select first connected camera)",
    )
    parser.add_argument("--width", type=int, default=CAM_W)
    parser.add_argument("--height", type=int, default=CAM_H)
    parser.add_argument("--fps", type=int, default=CAM_FPS)
    parser.add_argument("--preset", type=str, default=CAM_VISUAL_PRESET_DEFAULT)
    parser.add_argument("--no-filters", action="store_true", help="Disable spatial+temporal depth filters")
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/camera_setup"))
    parser.add_argument(
        "--reset-extrinsics",
        action="store_true",
        help="Force reset calib_extrinsics.json to uncalibrated stub even if serial matches",
    )
    parser.add_argument("--sam3-url", type=str, default="", help="Optional Thor SAM 3 server URL to check")
    args = parser.parse_args()

    hw = probe_hardware_readonly(realsense_serial=args.serial or None)
    print("[camera-cfg] Hardware probe summary:")
    print(json.dumps(hw, indent=2, ensure_ascii=False))

    cam = RealSenseCameraDevice(
        serial=args.serial or None,
        width=args.width,
        height=args.height,
        fps=args.fps,
        visual_preset=args.preset,
        enable_depth_filters=not args.no_filters,
    )
    cam.connect()
    try:
        # Let temporal filter accumulate a few live frames
        time.sleep(0.4)
        meas = cam.get_measurements()
        rgb = np.asarray(meas[OVERHEAD_CAM], dtype=np.uint8)
        dep_filt = np.asarray(meas[OVERHEAD_CAM_DEPTH], dtype=np.float32)
        dep_raw = cam.get_latest_raw_depth()
        cfg = cam.build_stream_config()

        cfg_path = save_camera_config(cfg, args.config_dir)
        ext_path, ext_status = _write_extrinsics_stub(
            args.config_dir, cfg.to_dict(), reset_extrinsics=args.reset_extrinsics
        )

        args.out_dir.mkdir(parents=True, exist_ok=True)
        sheet = _build_verify_sheet(
            rgb,
            dep_raw,
            dep_filt,
            cfg.k_mat,
            cfg.dist_coeffs,
            f"{cfg.camera_model} ({cfg.camera_serial})",
        )
        sheet_path = args.out_dir / "d405_verify_sheet.png"
        cv2.imwrite(str(sheet_path), sheet)
        cv2.imwrite(str(args.out_dir / "d405_rgb_latest.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        valid_raw = (dep_raw > 0.05) & (dep_raw < 2.0)
        valid_flt = (dep_filt > 0.05) & (dep_filt < 2.0)
        summary = {
            "camera_config_path": str(cfg_path),
            "extrinsics_path": str(ext_path),
            "extrinsics_status": ext_status,
            "verify_sheet_path": str(sheet_path),
            "camera_model": cfg.camera_model,
            "camera_serial": cfg.camera_serial,
            "resolution": f"{cfg.image_width}x{cfg.image_height}@{cfg.fps}fps",
            "depth_scale_m": cfg.depth_scale,
            "intrinsics_fx_fy_cx_cy": [round(cfg.fx, 3), round(cfg.fy, 3), round(cfg.cx, 3), round(cfg.cy, 3)],
            "dist_coeffs": [round(float(x), 6) for x in cfg.dist_coeffs],
            "raw_depth_valid_pct": round(float(valid_raw.mean() * 100.0), 2),
            "filtered_depth_valid_pct": round(float(valid_flt.mean() * 100.0), 2),
            "filtered_depth_p10_p50_p90_m": (
                [round(float(x), 4) for x in np.percentile(dep_filt[valid_flt], [10, 50, 90])]
                if np.any(valid_flt)
                else []
            ),
        }
        if args.sam3_url:
            from conveyor_sorting.perception.sam3_client import SAM3RemoteClient

            try:
                client = SAM3RemoteClient(args.sam3_url, timeout_s=5.0)
                summary["sam3_health"] = client.health()
                client.close()
            except Exception as exc:  # noqa: BLE001
                summary["sam3_error"] = str(exc)

        print("[camera-cfg] Configuration complete:")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        cam.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
