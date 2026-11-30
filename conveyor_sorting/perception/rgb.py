"""RGB-based cookie detection, classification, robot self-masking, and moving-belt velocity tracker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import cv2
import mujoco
import numpy as np

from conveyor_sorting.robotics_plugin import add_skill_scripts

add_skill_scripts("rgb-object-localization", "rgb_localization.py")
from rgb_localization import ray_plane_contour_pose


def camera_intrinsics(model: mujoco.MjModel, cam_id: int, width: int, height: int) -> np.ndarray:
    """Exact pinhole intrinsics K matching MuJoCo mjr_render."""
    ss = model.cam_sensorsize[cam_id]
    intr = model.cam_intrinsic[cam_id]
    if float(ss[0]) > 0.0 and float(ss[1]) > 0.0:
        fx = float(intr[0] / ss[0] * width)
        fy = float(intr[1] / ss[1] * height)
        cx = float((0.5 - intr[2] / ss[0]) * width)
        cy = float((0.5 + intr[3] / ss[1]) * height)
    else:
        fy = float(0.5 * height / np.tan(0.5 * np.deg2rad(model.cam_fovy[cam_id])))
        fx, cx, cy = fy, 0.5 * float(width), 0.5 * float(height)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def camera_world_pose_opencv(data: mujoco.MjData, cam_id: int) -> np.ndarray:
    """Returns 4x4 T_world_cam in OpenCV (+X right, +Y down, +Z forward) convention."""
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = data.cam_xmat[cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    t[:3, 3] = data.cam_xpos[cam_id]
    return t


def build_robot_mask_from_fk(
    robot_model: mujoco.MjModel,
    robot_data: mujoco.MjData,
    q_arm: Sequence[float],
    finger_pos: float,
    k_mat: np.ndarray,
    t_world_cam: np.ndarray,
    img_w: int,
    img_h: int,
    radius_pad_m: float = 0.025,
) -> np.ndarray:
    """Projects robot link & gripper bounding spheres via FK into camera image (sim-to-real valid using encoders)."""
    robot_data.qpos[: min(6, robot_model.nv)] = np.asarray(q_arm, dtype=np.float64)[: min(6, robot_model.nv)]
    if robot_model.nv >= 8:
        robot_data.qpos[6] = finger_pos
        robot_data.qpos[7] = finger_pos
    mujoco.mj_kinematics(robot_model, robot_data)

    t_cam_world = np.linalg.inv(t_world_cam)
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])

    for b_id in range(1, robot_model.nbody):
        p_w = robot_data.xpos[b_id].copy()
        par_id = int(robot_model.body_parentid[b_id])
        pts = [p_w]
        if par_id > 0:
            p_par = robot_data.xpos[par_id].copy()
            for alpha in (0.25, 0.5, 0.75):
                pts.append((1.0 - alpha) * p_par + alpha * p_w)
        bname = mujoco.mj_id2name(robot_model, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
        rad = 0.068 if ("gripper" in bname or "link4" in bname or "link5" in bname) else 0.050
        rad += radius_pad_m

        for pt in pts:
            pc = t_cam_world[:3, :3] @ pt + t_cam_world[:3, 3]
            if pc[2] <= 0.05:
                continue
            u = int(round(fx * pc[0] / pc[2] + cx))
            v = int(round(fy * pc[1] / pc[2] + cy))
            r_px = max(6, int(np.ceil(fx * rad / pc[2])))
            if -r_px <= u < img_w + r_px and -r_px <= v < img_h + r_px:
                cv2.circle(mask, (u, v), r_px, 255, thickness=-1)

    return mask > 0


@dataclass
class PerceptionThresholds:
    min_area_px: float = 650.0
    orange_min_r: int = 145
    orange_min_rb_diff: int = 55
    orange_min_rg_diff: int = 25
    orange_min_frac: float = 0.08
    orange_vs_brown_ratio: float = 0.65
    brown_max_r: int = 100
    brown_max_b: int = 85
    full_blob_min_area_px: float = 1650.0


@dataclass
class DetectedCookie:
    kind: str  # "orange" | "brown"
    x_m: float
    y_m: float
    z_m: float
    yaw_rad: float
    area_px: float
    u_px: float
    v_px: float
    bbox_x_span_m: float = 0.0
    bbox_y_span_m: float = 0.0


def detect_cookies_on_belt(
    rgb: np.ndarray,
    k_mat: np.ndarray,
    t_world_cam: np.ndarray,
    belt_x_range: tuple[float, float],
    belt_y_range: tuple[float, float],
    z_plane_m: float,
    robot_mask: np.ndarray | None = None,
    min_area_px: float = 650.0,
    thresholds: PerceptionThresholds | None = None,
) -> list[DetectedCookie]:
    """Detects and classifies orange vs brown cookies on the conveyor belt from an RGB frame.

    Filters out aluminum rails and any robot pixels projected via `robot_mask`.
    """
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # 1. Project pixel rays onto cookie mid-plane z = z_plane_m to mask conveyor belt surface
    us = np.arange(w, dtype=np.float64)
    vs = np.arange(h, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    fx, fy = k_mat[0, 0], k_mat[1, 1]
    cx, cy = k_mat[0, 2], k_mat[1, 2]
    rays_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    r_wc = t_world_cam[:3, :3]
    p_wc = t_world_cam[:3, 3]
    rays_w = rays_c @ r_wc.T
    denom = rays_w[..., 2]
    valid = np.abs(denom) > 1e-4
    s = np.where(valid, (z_plane_m - p_wc[2]) / np.where(valid, denom, 1.0), -1.0)
    xw = p_wc[0] + s * rays_w[..., 0]
    yw = p_wc[1] + s * rays_w[..., 1]
    belt_roi = (
        (s > 0.0)
        & (xw >= belt_x_range[0])
        & (xw <= belt_x_range[1])
        & (yw >= belt_y_range[0])
        & (yw <= belt_y_range[1])
    )
    if robot_mask is not None:
        belt_roi = belt_roi & (~robot_mask)

    # 2. Segment cookies vs teal-green PVC belt background
    r_ch = rgb[:, :, 0].astype(np.int16)
    g_ch = rgb[:, :, 1].astype(np.int16)
    b_ch = rgb[:, :, 2].astype(np.int16)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    is_green_belt = (g_ch > r_ch + 8) & (g_ch > b_ch - 5) & (v_ch > 40) & (v_ch < 185)
    is_warm = (r_ch - b_ch) > 14
    is_dark_brown = (v_ch < 82) & (r_ch >= b_ch - 4)
    is_label_white = (s_ch < 42) & (v_ch > 180)
    fg = belt_roi & (~is_green_belt) & (is_warm | is_dark_brown | is_label_white)
    fg_u8 = (fg.astype(np.uint8)) * 255

    # Clean noise and fuse barcode sticker with wrapper ends
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, kernel_open)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, kernel_close)

    th = thresholds if thresholds is not None else PerceptionThresholds(min_area_px=min_area_px)
    eff_min_area = th.min_area_px if thresholds is not None else min_area_px

    contours, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    detections: list[DetectedCookie] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < eff_min_area:
            continue
        blob_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(blob_mask, [cnt], -1, 255, thickness=-1)
        b_bool = blob_mask > 0

        # Check world X/Y extents of the blob on z_plane_m to reject rail slivers or partial edge artifacts
        bx_w = xw[b_bool]
        by_w = yw[b_bool]
        span_x = float(np.max(bx_w) - np.min(bx_w))
        span_y = float(np.max(by_w) - np.min(by_w))
        if span_x < 0.042 or span_y < 0.038:
            continue

        # Classify orange vs brown using chromatic wrapper pixels
        blob_rgb = rgb[b_bool]
        r_b = blob_rgb[:, 0].astype(np.int16)
        g_b = blob_rgb[:, 1].astype(np.int16)
        b_b = blob_rgb[:, 2].astype(np.int16)
        orange_frac = float(
            np.mean(
                (r_b > th.orange_min_r)
                & ((r_b - b_b) > th.orange_min_rb_diff)
                & ((r_b - g_b) > th.orange_min_rg_diff)
            )
        )
        brown_frac = float(np.mean((r_b < th.brown_max_r) & (b_b < th.brown_max_b)))
        kind = "orange" if orange_frac > max(th.orange_min_frac, brown_frac * th.orange_vs_brown_ratio) else "brown"

        # Compute world-frame XY contour PCA directly from ray-plane projected foreground pixels!
        # More accurate than pixel-space minAreaRect under oblique perspective, and handles yaw perturbations cleanly.
        pts_w = np.column_stack([bx_w, by_w])
        mean_w = np.mean(pts_w, axis=0)
        cov_w = np.cov((pts_w - mean_w).T)
        eigvals, eigvecs = np.linalg.eigh(cov_w)
        major_w = eigvecs[:, int(np.argmax(eigvals))]
        if major_w[0] < 0.0:
            major_w = -major_w
        yaw_w = float(np.arctan2(major_w[1], major_w[0]))

        pose = ray_plane_contour_pose(
            blob_mask,
            k_mat,
            t_world_cam,
            z_plane_m,
            min_area_px=eff_min_area,
        )
        if pose is None:
            continue

        m = cv2.moments(cnt)
        u_c = float(m["m10"] / max(m["m00"], 1e-6))
        v_c = float(m["m01"] / max(m["m00"], 1e-6))
        detections.append(
            DetectedCookie(
                kind=kind,
                x_m=pose["x_m"],
                y_m=pose["y_m"],
                z_m=pose["z_m"],
                yaw_rad=yaw_w,
                area_px=area,
                u_px=u_c,
                v_px=v_c,
                bbox_x_span_m=span_x,
                bbox_y_span_m=span_y,
            )
        )

    detections.sort(key=lambda c: c.y_m)
    return detections


@dataclass
class TrackedCookie:
    track_id: int
    kind: str
    x_m: float
    y_m: float
    yaw_rad: float
    vy_mps: float
    last_seen_t: float
    hits: int = 1

    def predict_xy(self, t_s: float) -> tuple[float, float]:
        dt = float(t_s - self.last_seen_t)
        return self.x_m, self.y_m + self.vy_mps * dt


class BeltCookieTracker:
    """Tracks moving cookies along the belt and estimates conveyor velocity v_y purely from RGB detections."""

    def __init__(self, initial_vy_mps: float = -0.050) -> None:
        self.tracks: dict[int, TrackedCookie] = {}
        self.next_id: int = 1
        self.belt_vy_mps: float = float(initial_vy_mps)
        self._vy_samples: list[float] = []

    def update(self, detections: list[DetectedCookie], t_s: float, max_match_dist_m: float = 0.065) -> None:
        """Associates new overhead detections with existing tracks and updates estimated belt velocity."""
        unmatched_tracks = set(self.tracks.keys())
        used_dets: set[int] = set()

        pairs: list[tuple[float, int, int]] = []
        for tid, tr in self.tracks.items():
            px, py = tr.predict_xy(t_s)
            for di, det in enumerate(detections):
                if det.kind != tr.kind:
                    continue
                dist = float(np.hypot(det.x_m - px, det.y_m - py))
                if dist <= max_match_dist_m:
                    pairs.append((dist, tid, di))
        pairs.sort(key=lambda item: item[0])

        min_full_area = getattr(self, "full_blob_min_area_px", 0.0)
        for _, tid, di in pairs:
            if tid not in unmatched_tracks or di in used_dets:
                continue
            tr = self.tracks[tid]
            det = detections[di]
            dt = t_s - tr.last_seen_t
            if 0.05 <= dt <= 2.0 and det.area_px >= min_full_area:
                v_obs = (det.y_m - tr.y_m) / dt
                if -0.15 <= v_obs <= 0.01:
                    self._vy_samples.append(v_obs)
                    if len(self._vy_samples) > 16:
                        self._vy_samples.pop(0)
                    self.belt_vy_mps = float(np.median(self._vy_samples))

            # Only update position/yaw when blob is NOT clipped by robot mask (full cookie span >= 0.068m
            # and full unoccluded pixel area; partial occlusion can keep full bbox span
            # across corners while clipping one quadrant and skewing centroid/PCA yaw).
            is_unoccluded = (
                det.bbox_x_span_m >= 0.068
                and det.bbox_y_span_m >= 0.052
                and det.area_px >= min_full_area
            )
            if is_unoccluded:
                tr.x_m = 0.3 * tr.x_m + 0.7 * det.x_m
                tr.y_m = det.y_m
                tr.yaw_rad = float(np.arctan2(np.sin(det.yaw_rad), np.cos(det.yaw_rad)))
                tr.last_seen_t = t_s
                tr.hits += 1
            else:
                tr.x_m, tr.y_m = tr.predict_xy(t_s)
                tr.last_seen_t = t_s
            tr.vy_mps = self.belt_vy_mps
            unmatched_tracks.remove(tid)
            used_dets.add(di)

        for di, det in enumerate(detections):
            if di in used_dets:
                continue
            # Ignore partially occluded / edge-clipped blobs when spawning a brand-new track
            if det.bbox_x_span_m < 0.065 or det.bbox_y_span_m < 0.048:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = TrackedCookie(
                track_id=tid,
                kind=det.kind,
                x_m=det.x_m,
                y_m=det.y_m,
                yaw_rad=det.yaw_rad,
                vy_mps=self.belt_vy_mps,
                last_seen_t=t_s,
                hits=1,
            )

        # Update existing tracks with velocity-aware smoothing (keep moving smoothly even if briefly occluded)
        for tid in unmatched_tracks:
            tr = self.tracks[tid]
            tr.x_m, tr.y_m = tr.predict_xy(t_s)
            tr.vy_mps = self.belt_vy_mps
            tr.last_seen_t = t_s

        for tr in self.tracks.values():
            tr.vy_mps = self.belt_vy_mps

    def drop_track(self, track_id: int) -> None:
        self.tracks.pop(track_id, None)

    def prune_exited(self, t_s: float, min_y: float = -0.35) -> None:
        stale = [tid for tid, tr in self.tracks.items() if tr.predict_xy(t_s)[1] < min_y or (t_s - tr.last_seen_t) > 10.0]
        for tid in stale:
            self.tracks.pop(tid, None)
