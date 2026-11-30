"""Unprivileged RGB-D cup perception shared identically across sim and real."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

from litearm_sim2real.config_cal import CameraCalibration
from litearm_sim2real.safety import LiteArmSafetyAndIk

if TYPE_CHECKING:
    from conveyor_sorting.perception.sam3_client import SAM3RemoteClient


@dataclass(frozen=True)
class CupDetection:
    """Metric 3D localization of a paper cup in the LiteArm base frame."""

    center_base: np.ndarray  # [x, y, z_table]
    table_z_m: float
    height_m: float
    diameter_m: float
    centroid_uv: tuple[float, float]
    area_px: int
    confidence: float


def _mask_table_plane_depth(
    dep: np.ndarray,
    cal: CameraCalibration,
    robot_mask: np.ndarray | None,
    *,
    roi_base_xy: tuple[float, float, float, float] = (-0.28, 0.42, 0.12, 0.50),
    min_depth_m: float = 0.25,
    max_depth_m: float = 1.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Back-projects valid pixels inside workspace ROI into base XYZ."""
    h, w = dep.shape
    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    valid = (dep >= min_depth_m) & (dep <= max_depth_m) & np.isfinite(dep)
    if robot_mask is not None:
        valid &= ~robot_mask

    pts = np.zeros((h, w, 3), dtype=np.float64)
    pts[valid] = cal.pixel_depth_to_base(u_grid[valid], v_grid[valid], dep[valid])
    x_lo, x_hi, y_lo, y_hi = roi_base_xy
    in_roi = (
        valid
        & (pts[..., 0] >= x_lo)
        & (pts[..., 0] <= x_hi)
        & (pts[..., 1] >= y_lo)
        & (pts[..., 1] <= y_hi)
    )
    return pts, valid, in_roi


def _estimate_table_z(roi_zs: np.ndarray, nominal_table_z_m: float) -> float:
    low_band = roi_zs[roi_zs < float(np.percentile(roi_zs, 70))]
    z_seed = float(np.median(low_band)) if low_band.size > 50 else float(nominal_table_z_m)
    flat_band = roi_zs[np.abs(roi_zs - z_seed) <= 0.025]
    z_table_est = float(np.median(flat_band)) if flat_band.size > 100 else z_seed
    if abs(z_table_est - nominal_table_z_m) <= 0.015:
        return float(nominal_table_z_m)
    return z_table_est


def _measure_cup_blob(
    blob: np.ndarray,
    *,
    area: int,
    pts: np.ndarray,
    in_roi: np.ndarray,
    height_map: np.ndarray,
    z_table: float,
    cal: CameraCalibration,
    expected_diam_range_m: tuple[float, float],
    confidence_boost: float | None = None,
) -> CupDetection | None:
    b_pts = pts[blob]
    if len(b_pts) < 100:
        return None
    b_h = b_pts[:, 2] - z_table
    h95 = float(np.percentile(b_h, 95))
    if not (0.045 <= h95 <= 0.165):
        return None

    rim_pts = b_pts[b_h >= 0.55 * h95]
    if len(rim_pts) < 40:
        rim_pts = b_pts

    x_span = float(np.percentile(rim_pts[:, 0], 96) - np.percentile(rim_pts[:, 0], 4))
    y_span = float(np.percentile(rim_pts[:, 1], 96) - np.percentile(rim_pts[:, 1], 4))
    diam = 0.5 * (x_span + y_span)
    if not (expected_diam_range_m[0] <= diam <= expected_diam_range_m[1]):
        return None
    aspect = max(x_span, y_span) / max(1e-3, min(x_span, y_span))
    if aspect > 1.85:
        return None

    cx_b = float(np.median(rim_pts[:, 0]))
    cy_b = float(np.median(rim_pts[:, 1]))

    ys_all, xs_all = np.where(blob)
    u_c = float(np.mean(xs_all))
    v_c = float(np.mean(ys_all))
    rim_ys, rim_xs = np.where(blob & (height_map >= 0.55 * h95))
    if len(rim_xs) >= 30:
        u_rim, v_rim = float(np.mean(rim_xs)), float(np.mean(rim_ys))
        ray_center = cal.ray_plane_to_base(u_rim, v_rim, z_table + 0.85 * h95)
        cx_b = 0.65 * float(ray_center[0]) + 0.35 * cx_b
        cy_b = 0.65 * float(ray_center[1]) + 0.35 * cy_b
        u_c, v_c = u_rim, v_rim

    dist_xy = np.hypot(pts[..., 0] - cx_b, pts[..., 1] - cy_b)
    ann = (
        in_roi
        & (~blob)
        & (dist_xy >= 0.060)
        & (dist_xy <= 0.120)
        & (np.abs(pts[..., 2] - z_table) <= 0.025)
    )
    z_local = float(np.median(pts[ann, 2])) if int(np.sum(ann)) >= 80 else z_table
    h_local = float(np.percentile(b_pts[:, 2] - z_local, 95))

    if confidence_boost is not None:
        score = float(confidence_boost)
    else:
        circularity = 1.0 - min(0.8, abs(aspect - 1.0))
        score = circularity * min(1.0, area / 4000.0)

    return CupDetection(
        center_base=np.array([cx_b, cy_b, z_local], dtype=np.float64),
        table_z_m=z_local,
        height_m=h_local,
        diameter_m=diam,
        centroid_uv=(u_c, v_c),
        area_px=area,
        confidence=float(score),
    )


def localize_cup_sam3_rgbd(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    cal: CameraCalibration,
    sam3_client: SAM3RemoteClient,
    *,
    prompts: Sequence[str] = ("white paper cup", "paper cup", "upside down cup"),
    score_threshold: float = 0.24,
    safety: LiteArmSafetyAndIk | None = None,
    q_arm: Sequence[float] | None = None,
    gripper_norm: float = 1.0,
    nominal_table_z_m: float = -0.0151,
    roi_base_xy: tuple[float, float, float, float] = (-0.28, 0.42, 0.12, 0.50),
    min_cup_height_m: float = 0.030,
    max_cup_height_m: float = 0.165,
    expected_diam_range_m: tuple[float, float] = (0.040, 0.125),
) -> CupDetection | None:
    """Finds a cup on the tabletop using Jetson Thor SAM 3 mask + calibrated RGB-D projection."""
    h, w = depth_m.shape
    robot_mask = None
    if safety is not None and q_arm is not None:
        robot_mask = safety.build_robot_mask(
            q_arm, gripper_norm, cal.k_mat, cal.base_to_pixel, w, h
        )

    pts, valid_depth, in_roi = _mask_table_plane_depth(
        depth_m, cal, robot_mask, roi_base_xy=roi_base_xy
    )
    roi_zs = pts[in_roi, 2]
    if roi_zs.size < 400:
        return None
    z_table = _estimate_table_z(roi_zs, nominal_table_z_m)
    height_map = pts[..., 2] - z_table

    sam3_resp = sam3_client.segment(
        rgb,
        prompts=list(prompts),
        score_threshold=float(score_threshold),
        deduplicate_iou=0.45,
        min_area_px=350,
        max_area_frac=0.35,
        return_masks=True,
    )

    best: CupDetection | None = None
    best_score = -1.0
    for det in sam3_resp.detections:
        if det.mask is None:
            continue
        m = det.mask.copy()
        if robot_mask is not None:
            m &= ~robot_mask
        # Combine SAM 3 instance mask with valid tabletop depth & above-table elevation
        elev_mask = m & in_roi & valid_depth & (height_map >= min_cup_height_m) & (height_map <= max_cup_height_m)
        area = int(np.count_nonzero(elev_mask))
        if area < 350 or area > 45000:
            continue
        cand = _measure_cup_blob(
            elev_mask,
            area=area,
            pts=pts,
            in_roi=in_roi,
            height_map=height_map,
            z_table=z_table,
            cal=cal,
            expected_diam_range_m=expected_diam_range_m,
            confidence_boost=float(det.score),
        )
        if cand is not None and cand.confidence > best_score:
            best_score = cand.confidence
            best = cand
    return best


def localize_cup_rgbd(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    cal: CameraCalibration,
    *,
    sam3_client: SAM3RemoteClient | None = None,
    prompts: Sequence[str] = ("white paper cup", "paper cup", "upside down cup"),
    sam3_score_threshold: float = 0.24,
    safety: LiteArmSafetyAndIk | None = None,
    q_arm: Sequence[float] | None = None,
    gripper_norm: float = 1.0,
    nominal_table_z_m: float = -0.0151,
    roi_base_xy: tuple[float, float, float, float] = (-0.28, 0.42, 0.12, 0.50),
    min_cup_height_m: float = 0.040,
    max_cup_height_m: float = 0.165,
    expected_diam_range_m: tuple[float, float] = (0.040, 0.125),
) -> CupDetection | None:
    """Finds an upright or inverted cup on the tabletop via SAM 3 (if given) + RGB-D geometry."""
    if sam3_client is not None:
        return localize_cup_sam3_rgbd(
            rgb,
            depth_m,
            cal,
            sam3_client,
            prompts=prompts,
            score_threshold=sam3_score_threshold,
            safety=safety,
            q_arm=q_arm,
            gripper_norm=gripper_norm,
            nominal_table_z_m=nominal_table_z_m,
            roi_base_xy=roi_base_xy,
            min_cup_height_m=min(0.030, min_cup_height_m),
            max_cup_height_m=max_cup_height_m,
            expected_diam_range_m=expected_diam_range_m,
        )

    h, w = depth_m.shape
    robot_mask = None
    if safety is not None and q_arm is not None:
        robot_mask = safety.build_robot_mask(
            q_arm, gripper_norm, cal.k_mat, cal.base_to_pixel, w, h
        )

    pts, _, in_roi = _mask_table_plane_depth(
        depth_m, cal, robot_mask, roi_base_xy=roi_base_xy
    )
    roi_zs = pts[in_roi, 2]
    if roi_zs.size < 400:
        return None

    z_table = _estimate_table_z(roi_zs, nominal_table_z_m)
    height_map = pts[..., 2] - z_table
    fg = (
        in_roi
        & (height_map >= min_cup_height_m)
        & (height_map <= max_cup_height_m)
    )
    fg_u8 = (fg.astype(np.uint8)) * 255
    k3 = np.ones((3, 3), dtype=np.uint8)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, k3)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))

    n_lbl, labels, stats, _centroids = cv2.connectedComponentsWithStats(fg_u8)
    best: CupDetection | None = None
    best_score = -1.0

    for idx in range(1, n_lbl):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 350 or area > 45000:
            continue
        blob = labels == idx
        cand = _measure_cup_blob(
            blob,
            area=area,
            pts=pts,
            in_roi=in_roi,
            height_map=height_map,
            z_table=z_table,
            cal=cal,
            expected_diam_range_m=expected_diam_range_m,
        )
        if cand is not None and cand.confidence > best_score:
            best_score = cand.confidence
            best = cand
    return best
