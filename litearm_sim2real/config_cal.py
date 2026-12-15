"""Hardware calibration loader and distortion-aware camera/base projections.

Supports both legacy D435i configs (`hardware_config/config/`) and fresh
RealSense D405 configs (`hardware_config/d405/`), including Brown-Conrady
lens distortion (matching `librealsense2` `inverse_brown_conrady` within
0.01 px via OpenCV `undistortPoints` / `projectPoints`) and strict camera
identity guards so stale extrinsics from another camera cannot be loaded
silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from litearm_sim2real.constants import (
    CAM_FPS,
    CAM_H,
    CAM_VISUAL_PRESET_DEFAULT,
    CAM_W,
    DEFAULT_CONFIG_DIR,
    PAD_TCP_OFFSET_Z_M,
    PARK_Q,
    TIP_TCP_OFFSET_Z_M,
)

# Legacy D435i default depth bias; fresh D405 configs default to 0.0 until calibrated.
DEFAULT_REAL_DEPTH_Z_BIAS_M = 0.0


@dataclass(frozen=True)
class CameraStreamConfig:
    """Intrinsic and streaming configuration persisted in `camera_config.json`."""

    camera_model: str
    camera_serial: str
    firmware_version: str
    usb_type: str
    image_width: int
    image_height: int
    fps: int
    depth_scale: float
    k_mat: np.ndarray
    dist_coeffs: np.ndarray
    distortion_model: str = "inverse_brown_conrady"
    stereo_baseline_mm: float | None = None
    visual_preset: str = CAM_VISUAL_PRESET_DEFAULT
    enable_depth_filters: bool = True
    configured_at: str = ""

    @property
    def fx(self) -> float:
        return float(self.k_mat[0, 0])

    @property
    def fy(self) -> float:
        return float(self.k_mat[1, 1])

    @property
    def cx(self) -> float:
        return float(self.k_mat[0, 2])

    @property
    def cy(self) -> float:
        return float(self.k_mat[1, 2])

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_model": self.camera_model,
            "camera_serial": self.camera_serial,
            "firmware_version": self.firmware_version,
            "usb_type": self.usb_type,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "fps": int(self.fps),
            "depth_scale": float(self.depth_scale),
            "K": np.asarray(self.k_mat, dtype=np.float64).tolist(),
            "dist_coeffs": np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1).tolist(),
            "distortion_model": self.distortion_model,
            "stereo_baseline_mm": (
                None if self.stereo_baseline_mm is None else float(self.stereo_baseline_mm)
            ),
            "visual_preset": self.visual_preset,
            "enable_depth_filters": bool(self.enable_depth_filters),
            "configured_at": self.configured_at,
        }


def load_camera_config(config_dir: str | Path = DEFAULT_CONFIG_DIR) -> CameraStreamConfig:
    """Loads `camera_config.json` from `config_dir`."""
    path = Path(config_dir) / "camera_config.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Camera config not found at {path}. Run `python -m conveyor_sorting.cli.configure_camera` first."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    k_mat = np.asarray(raw["K"], dtype=np.float64).reshape(3, 3)
    dist = np.asarray(raw.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)
    return CameraStreamConfig(
        camera_model=str(raw.get("camera_model", "")),
        camera_serial=str(raw.get("camera_serial", "")),
        firmware_version=str(raw.get("firmware_version", "")),
        usb_type=str(raw.get("usb_type", "")),
        image_width=int(raw.get("image_width", CAM_W)),
        image_height=int(raw.get("image_height", CAM_H)),
        fps=int(raw.get("fps", CAM_FPS)),
        depth_scale=float(raw.get("depth_scale", 0.0001)),
        k_mat=k_mat,
        dist_coeffs=dist,
        distortion_model=str(raw.get("distortion_model", "inverse_brown_conrady")),
        stereo_baseline_mm=(
            None if raw.get("stereo_baseline_mm") is None else float(raw["stereo_baseline_mm"])
        ),
        visual_preset=str(raw.get("visual_preset", CAM_VISUAL_PRESET_DEFAULT)),
        enable_depth_filters=bool(raw.get("enable_depth_filters", True)),
        configured_at=str(raw.get("configured_at", "")),
    )


def save_camera_config(cfg: CameraStreamConfig, config_dir: str | Path = DEFAULT_CONFIG_DIR) -> Path:
    """Persists `camera_config.json` into `config_dir`."""
    cdir = Path(config_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    out_path = cdir / "camera_config.json"
    out_path.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out_path


def _refine_handeye_with_distortion(
    data: dict[str, Any],
    k_mat: np.ndarray,
    dist_coeffs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Re-solves T_base_cam from HandEye Studio's raw capture manifest using real lens distortion."""
    source = data.get("source") or {}
    manifest_raw = source.get("manifest")
    bcfg = data.get("board") or {}
    if not manifest_raw or bcfg.get("board_type") != "charuco":
        return None
    manifest_path = Path(str(manifest_raw))
    if not manifest_path.exists():
        return None

    cap = json.loads(manifest_path.read_text(encoding="utf-8"))
    cap_dir = manifest_path.parent
    used_indices = {int(p["sample_index"]) for p in data.get("poses", [])}
    if not used_indices:
        return None

    dict_name = str(bcfg.get("dictionary", "DICT_4X4_50"))
    adict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    board = cv2.aruco.CharucoBoard(
        (int(bcfg["squares_x"]), int(bcfg["squares_y"])),
        float(bcfg["square_length_m"]),
        float(bcfg["marker_length_m"]),
        adict,
    )
    if bcfg.get("legacy_pattern"):
        board.setLegacyPattern(True)
    detector = cv2.aruco.CharucoDetector(board)

    a_list, b_list, obs_list, reprojs = [], [], [], []
    for item in cap.get("captures", []):
        if int(item["index"]) not in used_indices:
            continue
        img_path = cap_dir / str(item["image"])
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        ch_c, ch_ids, _, _ = detector.detectBoard(img)
        if ch_c is None or len(ch_c) < 6:
            continue
        obj_pts, img_pts = board.matchImagePoints(ch_c, ch_ids)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, k_mat, dist_coeffs)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, k_mat, dist_coeffs)
        reprojs.append(
            float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts.reshape(-1, 2)) ** 2, axis=1))))
        )
        r_cb, _ = cv2.Rodrigues(rvec)
        t_cb = np.eye(4, dtype=np.float64)
        t_cb[:3, :3] = r_cb
        t_cb[:3, 3] = tvec.reshape(3)
        a_list.append(np.asarray(item["T_base_flange"], dtype=np.float64))
        b_list.append(np.linalg.inv(t_cb))
        obs_list.append(t_cb)

    if len(a_list) < 5:
        return None

    method_name = str(data.get("selected_method") or "PARK").upper()
    method_map = {
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    }
    mflag = method_map.get(method_name, cv2.CALIB_HAND_EYE_PARK)
    r_x, t_x = cv2.calibrateHandEye(
        [t[:3, :3] for t in a_list],
        [t[:3, 3].reshape(3, 1) for t in a_list],
        [t[:3, :3] for t in b_list],
        [t[:3, 3].reshape(3, 1) for t in b_list],
        method=mflag,
    )
    x_mat = np.eye(4, dtype=np.float64)
    x_mat[:3, :3] = r_x
    x_mat[:3, 3] = t_x.reshape(3)
    zs = [a @ x_mat @ b for a, b in zip(a_list, b_list)]
    r_sum = np.sum([z[:3, :3] for z in zs], axis=0)
    u_svd, _, vt_svd = np.linalg.svd(r_sum)
    r_mean = u_svd @ vt_svd
    if np.linalg.det(r_mean) < 0:
        u_svd[:, -1] *= -1.0
        r_mean = u_svd @ vt_svd
    t_mean = np.mean([z[:3, 3] for z in zs], axis=0)
    z_mean = np.eye(4, dtype=np.float64)
    z_mean[:3, :3] = r_mean
    z_mean[:3, 3] = t_mean
    z_inv = np.linalg.inv(z_mean)
    res_mm = [
        float(np.linalg.norm((z_inv @ a @ x_mat)[:3, 3] - obs[:3, 3]) * 1000.0)
        for a, obs in zip(a_list, obs_list)
    ]
    info = {
        "refined_with_distortion": True,
        "method": method_name,
        "n_samples": len(a_list),
        "board_reproj_px": float(np.mean(reprojs)),
        "median_translation_mm": float(np.median(res_mm)),
        "max_translation_mm": float(np.max(res_mm)),
    }
    return r_mean, t_mean, info


def import_handeye_studio_result(
    export_path: str | Path,
    config_dir: str | Path = DEFAULT_CONFIG_DIR,
    *,
    depth_z_bias_m: float = 0.0,
    max_k_diff_px: float = 15.0,
    refine_with_distortion: bool = True,
) -> Path:
    """Imports an eye-to-hand export (JSON/YAML) from HandEye Studio into `calib_extrinsics.json`.

    Validates that `mode == 'eye_to_hand'`, extracts `transforms.T_base_cam.matrix`
    along with intrinsic matrix `K` and `distortion_coefficients`, checks consistency
    with `camera_config.json` when present, optionally re-solves PnP+hand-eye with
    D405 lens distortion when HandEye Studio exported zero distortion, and writes
    `calib_extrinsics.json` with `extrinsics_calibrated=True`.
    """
    import yaml

    src = Path(export_path)
    if not src.exists():
        raise FileNotFoundError(f"HandEye Studio export file not found: {src}")
    data: dict[str, Any] = yaml.safe_load(src.read_text(encoding="utf-8"))
    if str(data.get("mode", "")).strip() != "eye_to_hand":
        raise ValueError(
            f"Expected mode='eye_to_hand' in {src}, got {data.get('mode')!r}"
        )

    transforms = data.get("transforms", {})
    if "T_base_cam" not in transforms or "matrix" not in transforms["T_base_cam"]:
        raise KeyError(f"Missing transforms.T_base_cam.matrix in {src}")
    t_base_cam = np.asarray(transforms["T_base_cam"]["matrix"], dtype=np.float64)
    if t_base_cam.shape != (4, 4):
        raise ValueError(f"Expected 4x4 T_base_cam, got {t_base_cam.shape}")

    r_bc = t_base_cam[:3, :3]
    p_bc = t_base_cam[:3, 3]

    cam_block = data.get("camera", {})
    k_export = np.asarray(cam_block["intrinsic_matrix"], dtype=np.float64).reshape(3, 3)
    dist_export = np.asarray(
        cam_block.get("distortion_coefficients", [0.0, 0.0, 0.0, 0.0, 0.0]),
        dtype=np.float64,
    ).reshape(-1)
    width = int(cam_block.get("width", CAM_W))
    height = int(cam_block.get("height", CAM_H))

    cdir = Path(config_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cam_cfg_path = cdir / "camera_config.json"
    cam_cfg: dict[str, Any] = (
        json.loads(cam_cfg_path.read_text(encoding="utf-8")) if cam_cfg_path.exists() else {}
    )
    k_eff = k_export
    dist_eff = dist_export
    if cam_cfg:
        k_cfg = np.asarray(cam_cfg["K"], dtype=np.float64).reshape(3, 3)
        k_diff = float(np.max(np.abs(k_export - k_cfg)))
        if k_diff > float(max_k_diff_px):
            raise RuntimeError(
                f"HandEye Studio K differs from {cam_cfg_path} by {k_diff:.2f} px (> {max_k_diff_px} px)."
            )
        if int(cam_cfg.get("image_width", width)) != width or int(cam_cfg.get("image_height", height)) != height:
            raise RuntimeError(
                f"Resolution mismatch: HandEye Studio {width}x{height} vs camera_config {cam_cfg.get('image_width')}x{cam_cfg.get('image_height')}"
            )
        # Prefer exact float64 K & dist_coeffs from camera_config.json when refining
        dist_cfg = np.asarray(cam_cfg.get("dist_coeffs", [0.0] * 5), dtype=np.float64).reshape(-1)
        if (
            refine_with_distortion
            and not np.any(np.abs(dist_export) > 1e-12)
            and np.any(np.abs(dist_cfg) > 1e-12)
        ):
            refined = _refine_handeye_with_distortion(data, k_cfg, dist_cfg)
            if refined is not None:
                r_bc, p_bc, ref_info = refined
                k_eff = k_cfg
                dist_eff = dist_cfg
            else:
                ref_info = {"refined_with_distortion": False}
        else:
            ref_info = {"refined_with_distortion": False}
    else:
        ref_info = {"refined_with_distortion": False}

    ext_path = cdir / "calib_extrinsics.json"
    ext: dict[str, Any] = (
        json.loads(ext_path.read_text(encoding="utf-8")) if ext_path.exists() else {}
    )
    metrics = data.get("metrics", {})
    ext.update(
        {
            "camera_model": cam_cfg.get("camera_model", ext.get("camera_model", "")),
            "camera_serial": cam_cfg.get("camera_serial", ext.get("camera_serial", "")),
            "image_width": width,
            "image_height": height,
            "depth_scale": float(cam_cfg.get("depth_scale", ext.get("depth_scale", 0.0001))),
            "K": k_eff.tolist(),
            "dist_coeffs": dist_eff.tolist(),
            "distortion_model": cam_cfg.get("distortion_model", ext.get("distortion_model", "inverse_brown_conrady")),
            "extrinsics_calibrated": True,
            "R_base_cam": r_bc.tolist(),
            "p_base_cam": p_bc.tolist(),
            "offset_m": [0.0, 0.0, 0.0],
            "xy_correction": None,
            "depth_z_bias_m": float(depth_z_bias_m),
            "tcp_offset": float(ext.get("tcp_offset", TIP_TCP_OFFSET_Z_M)),
            "reproj_px": ref_info.get("board_reproj_px", metrics.get("median_translation_mm")),
            "handeye_studio_source": str(src.resolve()),
            "handeye_studio_method": data.get("selected_method"),
            "handeye_studio_metrics": metrics,
            "distortion_refinement": ref_info,
            "finished": data.get("created_at", ""),
        }
    )
    ext_path.write_text(json.dumps(ext, indent=2) + "\n", encoding="utf-8")
    return ext_path


@dataclass(frozen=True)
class MountPlane:
    """Half-space camera-mount exclusion plane: normal @ (p - point) >= margin."""

    normal: np.ndarray
    point: np.ndarray

    def signed_distance(self, pts_base: np.ndarray) -> np.ndarray:
        """Signed clearance in meters (>0 is on the robot-safe side)."""
        arr = np.asarray(pts_base, dtype=np.float64)
        return (arr - self.point) @ self.normal


@dataclass(frozen=True)
class CameraCalibration:
    """Calibrated pinhole + lens distortion + extrinsic + optional XY correction."""

    k_mat: np.ndarray
    k_inv: np.ndarray
    r_base_cam: np.ndarray
    p_base_cam: np.ndarray
    xy_matrix: np.ndarray
    xy_matrix_inv: np.ndarray
    xy_shift: np.ndarray
    depth_z_bias_m: float
    image_width: int = 1280
    image_height: int = 720
    scale_applied: bool = True
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=np.float64))
    camera_model: str = ""
    camera_serial: str = ""
    depth_scale: float = 0.001
    extrinsics_calibrated: bool = True
    _grid_lut_cache: dict[tuple[int, int, int, str], tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, repr=False, compare=False, hash=False
    )

    @property
    def fx(self) -> float:
        return float(self.k_mat[0, 0])

    @property
    def fy(self) -> float:
        return float(self.k_mat[1, 1])

    @property
    def cx(self) -> float:
        return float(self.k_mat[0, 2])

    @property
    def cy(self) -> float:
        return float(self.k_mat[1, 2])

    @property
    def has_distortion(self) -> bool:
        return bool(self.dist_coeffs is not None and np.any(np.abs(self.dist_coeffs) > 1e-12))

    @property
    def t_base_cam_raw(self) -> np.ndarray:
        """4x4 raw OpenCV camera-to-base matrix from PnP extrinsics."""
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] = self.r_base_cam
        t[:3, 3] = self.p_base_cam
        return t

    def validate_camera_match(
        self,
        *,
        live_serial: str | None = None,
        live_k: np.ndarray | None = None,
        max_k_diff_px: float = 15.0,
    ) -> None:
        """Raises RuntimeError if calibration does not match the connected live camera."""
        if not self.extrinsics_calibrated:
            raise RuntimeError(
                "Camera extrinsics are NOT calibrated yet (`extrinsics_calibrated=false`). "
                "Do not run manipulation until hand-eye calibration is completed for this camera/environment."
            )
        if live_serial and self.camera_serial and live_serial != self.camera_serial:
            raise RuntimeError(
                f"Camera serial mismatch: calibration is for {self.camera_serial!r} "
                f"({self.camera_model}), but live camera is {live_serial!r}. "
                "Recalibrate extrinsics before running."
            )
        if live_k is not None:
            diff = float(np.max(np.abs(np.asarray(live_k, dtype=np.float64) - self.k_mat)))
            if diff > float(max_k_diff_px):
                raise RuntimeError(
                    f"Camera intrinsics K mismatch (max delta={diff:.2f} px > {max_k_diff_px:.1f} px): "
                    f"calibration fx={self.fx:.1f} vs live fx={float(live_k[0, 0]):.1f}. "
                    "Calibration belongs to a different camera or resolution!"
                )

    def _pixels_to_norm_xy(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Converts pixel coordinates (u, v) to undistorted normalized camera coordinates."""
        if not self.has_distortion:
            return (u - self.cx) / self.fx, (v - self.cy) / self.fy
        shape = u.shape
        uv_flat = np.stack([u.reshape(-1), v.reshape(-1)], axis=-1).astype(np.float64)
        und = cv2.undistortPoints(uv_flat.reshape(-1, 1, 2), self.k_mat, self.dist_coeffs)
        und_xy = und.reshape(-1, 2)
        return und_xy[:, 0].reshape(shape), und_xy[:, 1].reshape(shape)

    def apply_xy_correction(self, xy: np.ndarray) -> np.ndarray:
        """Applies measured scale+rotation+shift similarity in base XY."""
        arr = np.asarray(xy, dtype=np.float64)
        if not self.scale_applied:
            return arr.copy()
        if arr.ndim == 1:
            return self.xy_matrix @ arr[:2] + self.xy_shift
        return arr[..., :2] @ self.xy_matrix.T + self.xy_shift

    def invert_xy_correction(self, xy_base: np.ndarray) -> np.ndarray:
        """Maps true base XY back into raw pre-correction PnP XY."""
        arr = np.asarray(xy_base, dtype=np.float64)
        if not self.scale_applied:
            return arr.copy()
        if arr.ndim == 1:
            return self.xy_matrix_inv @ (arr[:2] - self.xy_shift)
        return (arr[..., :2] - self.xy_shift) @ self.xy_matrix_inv.T

    def pixel_depth_to_base(
        self, u: np.ndarray | float, v: np.ndarray | float, depth_m: np.ndarray | float
    ) -> np.ndarray:
        """Projects pixel (u, v) + aligned metric depth(s) into base XYZ (m)."""
        u_arr = np.asarray(u, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        z_cam = np.asarray(depth_m, dtype=np.float64) + float(self.depth_z_bias_m)
        xn, yn = self._pixels_to_norm_xy(u_arr, v_arr)
        x_cam = xn * z_cam
        y_cam = yn * z_cam
        p_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
        p_raw = p_cam @ self.r_base_cam.T + self.p_base_cam
        out = p_raw.copy()
        out[..., :2] = self.apply_xy_correction(p_raw[..., :2])
        return out

    def get_base_ray_lut(
        self, height: int, width: int, *, stride: int = 1, dtype: Any = np.float64
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns cached `(p0_base[3], ray_base[h_s, w_s, 3])` for fast per-frame projection.

        For any pixel depth grid `dep = depth_m[::s, ::s]`:
            `pts_base = p0_base + ray_base * (dep + depth_z_bias_m)[..., None]`
        matches `pixel_depth_to_base` identically while avoiding per-frame `cv2.undistortPoints`.
        """
        dt = np.dtype(dtype)
        s = max(1, int(stride))
        key = (int(height), int(width), s, dt.name)
        cached = self._grid_lut_cache.get(key)
        if cached is not None:
            return cached
        us = np.arange(0, int(width), s, dtype=np.float64)
        vs = np.arange(0, int(height), s, dtype=np.float64)
        u_g, v_g = np.meshgrid(us, vs)
        z0 = np.full_like(u_g, -float(self.depth_z_bias_m))
        z1 = np.full_like(u_g, 1.0 - float(self.depth_z_bias_m))
        p0_grid = self.pixel_depth_to_base(u_g, v_g, z0)
        p1_grid = self.pixel_depth_to_base(u_g, v_g, z1)
        p0 = np.asarray(p0_grid[0, 0], dtype=dt)
        ray = np.asarray(p1_grid - p0_grid, dtype=dt)
        val = (p0, ray)
        self._grid_lut_cache[key] = val
        return val

    def project_depth_grid_to_base(
        self, depth_m: np.ndarray, *, stride: int = 1, dtype: Any = np.float64
    ) -> np.ndarray:
        """Fast LUT-backed full or strided depth-image projection into base XYZ (m)."""
        h, w = depth_m.shape[:2]
        s = max(1, int(stride))
        dt = np.dtype(dtype)
        p0, ray = self.get_base_ray_lut(h, w, stride=s, dtype=dt)
        dep = np.asarray(depth_m[::s, ::s], dtype=dt)
        z_cam = dep + dt.type(self.depth_z_bias_m)
        return p0 + ray * z_cam[..., None]

    def ray_plane_to_base(self, u: float, v: float, z_plane_m: float) -> np.ndarray:
        """Intersects undistorted pixel ray with horizontal plane z=z_plane_m."""
        xn, yn = self._pixels_to_norm_xy(np.asarray(float(u)), np.asarray(float(v)))
        ray_cam = np.array([float(xn), float(yn), 1.0], dtype=np.float64)
        ray_base = self.r_base_cam @ ray_cam
        if abs(float(ray_base[2])) < 1e-6:
            raise ValueError("Camera ray is parallel to tabletop plane")
        lam = (float(z_plane_m) - float(self.p_base_cam[2])) / float(ray_base[2])
        p_raw = self.p_base_cam + lam * ray_base
        out = p_raw.copy()
        out[:2] = self.apply_xy_correction(p_raw[:2])
        out[2] = float(z_plane_m)
        return out

    def base_to_pixel(self, pts_base: np.ndarray) -> np.ndarray:
        """Projects true base XYZ point(s) to OpenCV image pixels (u, v)."""
        arr = np.asarray(pts_base, dtype=np.float64)
        single = arr.ndim == 1
        pts = arr[None, :] if single else arr.copy()
        uncorr = pts.copy()
        uncorr[:, :2] = self.invert_xy_correction(pts[:, :2])
        pc = (uncorr - self.p_base_cam) @ self.r_base_cam
        z = np.maximum(pc[:, 2], 1e-4)
        if not self.has_distortion:
            u = self.fx * pc[:, 0] / z + self.cx
            v = self.fy * pc[:, 1] / z + self.cy
            uv = np.stack([u, v], axis=-1)
        else:
            pc_clamped = pc.copy()
            pc_clamped[:, 2] = z
            proj, _ = cv2.projectPoints(
                pc_clamped.reshape(-1, 1, 3),
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                self.k_mat,
                self.dist_coeffs,
            )
            uv = proj.reshape(-1, 2)
        return uv[0] if single else uv

    def without_scale_drift(self) -> "CameraCalibration":
        """Returns a sim-exact pinhole calibration (zero scale/Z bias/distortion for MuJoCo)."""
        return CameraCalibration(
            k_mat=self.k_mat.copy(),
            k_inv=self.k_inv.copy(),
            r_base_cam=self.r_base_cam.copy(),
            p_base_cam=self.p_base_cam.copy(),
            xy_matrix=np.eye(2, dtype=np.float64),
            xy_matrix_inv=np.eye(2, dtype=np.float64),
            xy_shift=np.zeros(2, dtype=np.float64),
            depth_z_bias_m=0.0,
            image_width=self.image_width,
            image_height=self.image_height,
            scale_applied=False,
            dist_coeffs=np.zeros(5, dtype=np.float64),
            camera_model=self.camera_model,
            camera_serial=self.camera_serial,
            depth_scale=self.depth_scale,
            extrinsics_calibrated=self.extrinsics_calibrated,
        )


@dataclass(frozen=True)
class CalibrationBundle:
    """Full hardware configuration loaded from a config directory."""

    config_dir: Path
    camera: CameraCalibration
    mount_plane: MountPlane
    home_q: np.ndarray
    place_q: np.ndarray
    place_tool_pose: np.ndarray
    tcp_offset_tip_m: float
    tcp_offset_pad_m: float
    table_z_m: float
    touch_points: np.ndarray


def load_calibration_bundle(
    config_dir: str | Path = DEFAULT_CONFIG_DIR,
    *,
    depth_z_bias_m: float | None = None,
    apply_xy_correction: bool = True,
    allow_uncalibrated: bool = False,
    skip_safety_setup: bool = False,
) -> CalibrationBundle:
    """Loads calibrated extrinsics, home/place poses, mount plane, and table height.

    When `skip_safety_setup=True`, missing `mount_plane.json`, `robot_home.json`,
    `place_pose.json`, or `calib_touches.json` fall back to permissive defaults
    so live perception and motion prototyping can run before recording workspace
    exclusion planes.
    """
    cdir = Path(config_dir)
    ext_path = cdir / "calib_extrinsics.json"
    if not ext_path.exists():
        raise FileNotFoundError(
            f"Missing {ext_path}. Configure the camera and run calibration for {cdir} first."
        )
    ext: dict[str, Any] = json.loads(ext_path.read_text(encoding="utf-8"))
    cam_cfg_path = cdir / "camera_config.json"
    cam_cfg: dict[str, Any] = (
        json.loads(cam_cfg_path.read_text(encoding="utf-8")) if cam_cfg_path.exists() else {}
    )

    is_calibrated = bool(
        ext.get("extrinsics_calibrated", True)
        and ext.get("R_base_cam") is not None
        and ext.get("p_base_cam") is not None
    )
    if not is_calibrated and not allow_uncalibrated:
        raise RuntimeError(
            f"Extrinsics in {ext_path} are not calibrated (`extrinsics_calibrated=false`). "
            "Connect LiteArm + LiteGrip and run hand-eye calibration first."
        )

    k_mat = np.asarray(ext.get("K") or cam_cfg["K"], dtype=np.float64).reshape(3, 3)
    dist_raw = ext.get("dist_coeffs", cam_cfg.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]))
    dist_coeffs = np.asarray(dist_raw, dtype=np.float64).reshape(-1)
    r_bc = (
        np.asarray(ext["R_base_cam"], dtype=np.float64)
        if ext.get("R_base_cam") is not None
        else np.eye(3, dtype=np.float64)
    )
    p_bc = (
        np.asarray(ext["p_base_cam"], dtype=np.float64)
        + np.asarray(ext.get("offset_m", [0.0, 0.0, 0.0]), dtype=np.float64)
        if ext.get("p_base_cam") is not None
        else np.zeros(3, dtype=np.float64)
    )

    xy_corr = ext.get("xy_correction")
    if apply_xy_correction and xy_corr is not None:
        m_xy = np.asarray(xy_corr["matrix"], dtype=np.float64)
        sh_xy = np.asarray(xy_corr["shift"], dtype=np.float64)
        scale_flag = True
    else:
        m_xy = np.eye(2, dtype=np.float64)
        sh_xy = np.zeros(2, dtype=np.float64)
        scale_flag = False

    eff_depth_bias = (
        float(ext.get("depth_z_bias_m", DEFAULT_REAL_DEPTH_Z_BIAS_M))
        if depth_z_bias_m is None
        else float(depth_z_bias_m)
    )
    cam = CameraCalibration(
        k_mat=k_mat,
        k_inv=np.linalg.inv(k_mat),
        r_base_cam=r_bc,
        p_base_cam=p_bc,
        xy_matrix=m_xy,
        xy_matrix_inv=np.linalg.inv(m_xy),
        xy_shift=sh_xy,
        depth_z_bias_m=eff_depth_bias,
        image_width=int(ext.get("image_width", cam_cfg.get("image_width", CAM_W))),
        image_height=int(ext.get("image_height", cam_cfg.get("image_height", CAM_H))),
        scale_applied=scale_flag,
        dist_coeffs=dist_coeffs,
        camera_model=str(ext.get("camera_model", cam_cfg.get("camera_model", ""))),
        camera_serial=str(ext.get("camera_serial", cam_cfg.get("camera_serial", ""))),
        depth_scale=float(ext.get("depth_scale", cam_cfg.get("depth_scale", 0.001))),
        extrinsics_calibrated=is_calibrated,
    )

    mp_path = cdir / "mount_plane.json"
    home_path = cdir / "robot_home.json"
    place_path = cdir / "place_pose.json"
    touches_path = cdir / "calib_touches.json"

    if not skip_safety_setup:
        for req_p in (mp_path, home_path, place_path):
            if not req_p.exists():
                raise FileNotFoundError(
                    f"Missing environment calibration file {req_p}. "
                    "Because the physical environment changed, record this file for the new workspace first."
                )

    if mp_path.exists():
        mp_raw: dict[str, Any] = json.loads(mp_path.read_text(encoding="utf-8"))
        normal = np.asarray(mp_raw["normal"], dtype=np.float64)
        normal = normal / np.linalg.norm(normal)
        mount = MountPlane(normal=normal, point=np.asarray(mp_raw["point"], dtype=np.float64))
    else:
        # Permissive half-space far behind robot base when safety planes are skipped
        mount = MountPlane(
            normal=np.array([0.0, -1.0, 0.0], dtype=np.float64),
            point=np.array([0.0, 5.0, 0.0], dtype=np.float64),
        )

    home_q = (
        np.asarray(json.loads(home_path.read_text(encoding="utf-8"))["q_rad"], dtype=np.float64)
        if home_path.exists()
        else PARK_Q.copy()
    )
    if place_path.exists():
        place_raw: dict[str, Any] = json.loads(place_path.read_text(encoding="utf-8"))
        place_q = np.asarray(place_raw["q_rad"], dtype=np.float64)
        place_tool_pose = np.asarray(place_raw["tool_pose"], dtype=np.float64)
        pad_offset_m = float(place_raw.get("tcp_offset_m", PAD_TCP_OFFSET_Z_M))
    else:
        place_q = home_q.copy()
        place_tool_pose = np.zeros(6, dtype=np.float64)
        pad_offset_m = float(PAD_TCP_OFFSET_Z_M)

    if touches_path.exists():
        touches_raw: dict[str, Sequence[float]] = json.loads(touches_path.read_text(encoding="utf-8"))
        touches = np.asarray(
            [touches_raw[k][:3] for k in sorted(touches_raw.keys(), key=int)], dtype=np.float64
        )
        table_z = float(ext.get("table_z_m", np.median(touches[:, 2])))
    else:
        touches = np.zeros((0, 3), dtype=np.float64)
        if "table_z_m" in ext:
            table_z = float(ext["table_z_m"])
        elif skip_safety_setup:
            table_z = -0.05
        else:
            raise FileNotFoundError(
                f"Neither {touches_path} nor `table_z_m` in {ext_path} exists. Record table height first."
            )

    return CalibrationBundle(
        config_dir=cdir,
        camera=cam,
        mount_plane=mount,
        home_q=home_q,
        place_q=place_q,
        place_tool_pose=place_tool_pose,
        tcp_offset_tip_m=float(ext.get("tcp_offset", TIP_TCP_OFFSET_Z_M)),
        tcp_offset_pad_m=pad_offset_m,
        table_z_m=table_z,
        touch_points=touches,
    )
