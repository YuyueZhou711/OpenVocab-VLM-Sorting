"""Stdlib HTTP client and SE(3) coordinate adapter for Jetson Thor NVlabs/GraspGen.

Bridges NVlabs/GraspGen (``franka_panda`` 80 mm parallel-jaw gripper in OpenCV
camera frame) to both LiteArm SE + LiteGrip end-effector frame conventions used
in this repository:

1. ``convention="pad_tcp"`` (``litearm_sim2real``, real hardware + calibrated sim):
   - Origin: LiteGrip rubber pad center (``+0.1468 m`` along ``ee_link +Z``;
     fingertips lie ``+0.0158 m`` further along ``+Z``).
   - ``+Z_pad``: approach direction (wrist -> fingers/object).
   - ``±Y_pad``: jaw-opening / closing axis (physical LiteGrip mounted at
     ``REAL_GRIPPER_FLANGE_YAW_RAD = +pi/2`` around ``ee_link +Z``).
   - ``+X_pad``: finger normal (``Y × Z = X``).

2. ``convention="conveyor_gtcp"`` (``conveyor_sorting`` MuJoCo conveyor sim):
   - Origin: LiteGrip rubber pad center (``+0.0302 m`` along ``grasp_tcp +X``
     from ``tcp_link`` at ``z=0.0665`` in ``gripper_base`` -> ``0.0967 m``,
     matching ``finger_1_pad_collision`` at ``z=0.096735 m``; fingertips at
     ``+0.0158 m`` further along ``+X``).
   - ``+X_gtcp``: approach direction (wrist -> fingers/object).
   - ``±Y_gtcp``: jaw-opening / closing axis.
   - ``+Z_gtcp``: finger normal (``X × Y = Z``).

GraspGen ``franka_panda`` convention (verified from ``grasp_gen.robot.get_gripper_info``):
   - Output 4x4 matrix ``T_cam_panda_root`` is at the Panda gripper root frame.
   - ``base_to_tcp = Trans_z(+0.10527314 m)`` shifts to the fingertip/pad pinch point.
   - ``+Z_panda``: approach direction (wrist -> fingers/object).
   - ``±X_panda``: jaw-opening / closing axis (180-deg symmetric around ``+Z_panda``).
   - ``+Y_panda``: finger normal (``Z × X = Y``).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import http.client
import json
import os
import threading
import time
from typing import Any, Literal, Sequence
from urllib.parse import urlparse

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_GRASPGEN_SERVER_URL = os.environ.get(
    "GRASPGEN_SERVER_URL", "http://192.168.55.1:8768"
)

# Exact `get_gripper_info("franka_panda").depth` from NVlabs/GraspGen on Thor
FRANKA_PANDA_GRIPPER_DEPTH_M: float = 0.10527314
# Distance from LiteGrip rubber pad center to physical fingertip edge (both CAD & real)
LITEGRIP_TIP_BEYOND_PAD_M: float = 0.0158
# Default axial shift from Panda fingertip pinch frame (z=0.1053) to LiteGrip pad center:
# Panda pinch point is near the distal pad tips, so pulling back ~4 mm centers the
# 31.6 mm-tall LiteGrip rubber pads cleanly around the object body.
DEFAULT_PANDA_TO_LITEGRIP_AXIAL_OFFSET_M: float = -0.004

LiteGripConvention = Literal["pad_tcp", "conveyor_gtcp"]

# Fixed right-handed rotations R_panda_to_target (columns express target axes in panda frame):
#
# 1) pad_tcp (+X = -Y_panda, +Y = +X_panda [jaw], +Z = +Z_panda [approach])
R_PANDA_TO_LITEGRIP_PAD_0 = np.array(
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)
# 180-deg jaw-symmetric twin around +Z_panda (+X = +Y_panda, +Y = -X_panda, +Z = +Z_panda)
R_PANDA_TO_LITEGRIP_PAD_1 = np.array(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)

# 2) conveyor_gtcp (+X = +Z_panda [approach], +Y = +X_panda [jaw], +Z = +Y_panda [normal])
R_PANDA_TO_CONVEYOR_GTCP_0 = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64
)
# 180-deg jaw-symmetric twin around +Z_panda (+X = +Z_panda, +Y = -X_panda, +Z = -Y_panda)
R_PANDA_TO_CONVEYOR_GTCP_1 = np.array(
    [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64
)


@dataclass(frozen=True)
class GraspGenResponse:
    """Raw camera-frame 6-DoF grasp predictions from Thor GraspGen server."""

    gripper_name: str
    grasps_cam: np.ndarray  # (K, 4, 4) float64 T_cam_panda_root
    confidences: np.ndarray  # (K,) float64
    object_center_cam: np.ndarray  # (3,) float64
    num_object_points: int
    num_raw_grasps: int
    collision_filtered: bool
    timing_ms: dict[str, float]


@dataclass(frozen=True)
class LiteGripGraspCandidate:
    """Single GraspGen 6-DoF grasp transformed into LiteArm + LiteGrip frame."""

    convention: LiteGripConvention
    pad_pos_ref: np.ndarray  # (3,) pad center in world/base frame
    tip_pos_ref: np.ndarray  # (3,) fingertip center in world/base frame
    approach_vec_ref: np.ndarray  # (3,) unit approach vector (wrist -> object)
    jaw_axis_ref: np.ndarray  # (3,) unit jaw opening vector
    rot_ref_0: np.ndarray  # (3, 3) target rotation matrix (primary)
    rot_ref_1: np.ndarray  # (3, 3) 180-deg jaw-symmetric rotation matrix
    jaw_yaw_rad: float  # atan2(jaw_axis_y, jaw_axis_x) in ref XY plane
    tilt_deg: float  # angle from pure top-down (-Z_ref), 0 deg = straight down
    confidence: float  # GraspGen discriminator confidence in [0, 1]
    rank_score: float  # composite score used for ordering
    grasp_root_ref: np.ndarray  # (4, 4) T_ref_panda_root for debugging/visualization

    def euler_zyx_deg_pair(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Returns (yaw, pitch, roll) ZYX Euler angles (deg) for both symmetric twins."""
        e0 = Rotation.from_matrix(self.rot_ref_0).as_euler("ZYX", degrees=True)
        e1 = Rotation.from_matrix(self.rot_ref_1).as_euler("ZYX", degrees=True)
        return (
            (float(e0[0]), float(e0[1]), float(e0[2])),
            (float(e1[0]), float(e1[1]), float(e1[2])),
        )


def convert_graspgen_to_litegrip(
    grasps_cam: np.ndarray,
    confidences: np.ndarray,
    t_ref_cam: np.ndarray,
    *,
    convention: LiteGripConvention = "pad_tcp",
    gripper_depth_m: float = FRANKA_PANDA_GRIPPER_DEPTH_M,
    axial_offset_m: float = DEFAULT_PANDA_TO_LITEGRIP_AXIAL_OFFSET_M,
    tip_beyond_pad_m: float = LITEGRIP_TIP_BEYOND_PAD_M,
    support_z_m: float | None = None,
    min_tip_clearance_m: float = 0.001,
    max_tilt_deg: float = 42.0,
    min_confidence: float = 0.25,
    expected_center_xy: tuple[float, float] | None = None,
    max_xy_offset_m: float = 0.045,
    object_points_ref: np.ndarray | None = None,
    max_jaw_width_m: float = 0.076,
    rectify_thin_object_tilt: bool = True,
    clamp_pad_z_min_m: float | None = None,
    clamp_pad_z_max_m: float | None = None,
    verticality_weight: float = 0.25,
    center_weight: float = 0.25,
    prioritize_vertical_tilt: bool = False,
    max_candidates: int = 16,
) -> list[LiteGripGraspCandidate]:
    """Transforms GraspGen camera-frame Panda grasps into ranked LiteGrip SE(3) candidates.

    Args:
        grasps_cam: ``(K, 4, 4)`` Panda root poses in OpenCV camera frame.
        confidences: ``(K,)`` discriminator confidences.
        t_ref_cam: ``(4, 4)`` transform ``T_world_cam`` or ``T_base_cam`` (OpenCV camera).
        convention: ``"pad_tcp"`` (``litearm_sim2real``) or ``"conveyor_gtcp"``
            (``conveyor_sorting`` MuJoCo conveyor).
        gripper_depth_m: Panda root-to-TCP distance along ``+Z_panda``.
        axial_offset_m: Additional shift along ``+Z_panda`` to align LiteGrip pad center.
        tip_beyond_pad_m: Distance from LiteGrip pad center to fingertip edge.
        support_z_m: Optional tabletop / conveyor belt height in ref frame for fingertip
            clearance gating.
        min_tip_clearance_m: Minimum allowed fingertip Z above ``support_z_m``.
        max_tilt_deg: Maximum allowed angle from pure top-down ``[0, 0, -1]``.
        min_confidence: Minimum GraspGen confidence threshold.
        expected_center_xy: Optional 2D object center ``(x, y)`` in ref frame for outlier
            gating and soft proximity scoring.
        max_xy_offset_m: Maximum horizontal distance from ``expected_center_xy``.
        clamp_pad_z_min_m: Optional minimum pad Z clamp (applied only if within 12 mm below).
        clamp_pad_z_max_m: Optional maximum pad Z reject/clamp bound.
        verticality_weight: Composite score weight favoring steeper top-down approach.
        center_weight: Composite score weight favoring proximity to ``expected_center_xy``.
        max_candidates: Maximum ranked candidates returned.
    """
    grasps = np.asarray(grasps_cam, dtype=np.float64)
    confs = np.asarray(confidences, dtype=np.float64).reshape(-1)
    if grasps.ndim != 3 or grasps.shape[1:] != (4, 4) or len(grasps) == 0:
        return []
    t_rc = np.asarray(t_ref_cam, dtype=np.float64)
    if t_rc.shape != (4, 4):
        raise ValueError(f"Expected 4x4 t_ref_cam, got {t_rc.shape}")

    if convention == "pad_tcp":
        r_fixed_0, r_fixed_1 = R_PANDA_TO_LITEGRIP_PAD_0, R_PANDA_TO_LITEGRIP_PAD_1
    elif convention == "conveyor_gtcp":
        r_fixed_0, r_fixed_1 = R_PANDA_TO_CONVEYOR_GTCP_0, R_PANDA_TO_CONVEYOR_GTCP_1
    else:
        raise ValueError(f"Unsupported LiteGrip convention: {convention!r}")

    eff_depth = float(gripper_depth_m) + float(axial_offset_m)
    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    obj_pts_ref = (
        np.asarray(object_points_ref, dtype=np.float64).reshape(-1, 3)
        if object_points_ref is not None and len(object_points_ref) > 0
        else None
    )
    obj_top_z_ref = (
        float(np.percentile(obj_pts_ref[:, 2], 95)) if obj_pts_ref is not None else None
    )
    out: list[LiteGripGraspCandidate] = []

    for i in range(min(len(grasps), len(confs))):
        conf = float(confs[i])
        if not np.isfinite(conf) or conf < float(min_confidence):
            continue
        t_cam_root = grasps[i]
        if not np.all(np.isfinite(t_cam_root)):
            continue

        t_ref_root = t_rc @ t_cam_root
        r_panda = t_ref_root[:3, :3]
        # Re-orthonormalize via SVD to guard against minor float32 drift from HTTP JSON
        u_svd, _, vt_svd = np.linalg.svd(r_panda)
        r_panda = u_svd @ vt_svd
        if np.linalg.det(r_panda) < 0.0:
            u_svd[:, -1] *= -1.0
            r_panda = u_svd @ vt_svd

        approach = r_panda[:, 2]
        jaw_axis = r_panda[:, 0]

        cos_tilt = float(np.clip(np.dot(approach, down), -1.0, 1.0))
        tilt_deg = float(np.rad2deg(np.arccos(cos_tilt)))
        if tilt_deg > float(max_tilt_deg):
            continue

        p_pad = t_ref_root[:3, 3] + eff_depth * approach

        # Reject gross XY outliers relative to localized object center
        xy_dist = 0.0
        if expected_center_xy is not None:
            xy_dist = float(
                np.hypot(p_pad[0] - float(expected_center_xy[0]), p_pad[1] - float(expected_center_xy[1]))
            )
            if xy_dist > float(max_xy_offset_m):
                continue

        # Optional soft floor lift if GraspGen predicts slightly below nominal pad floor.
        # On thin tabletop/belt objects where tilt would force a finger corner into the
        # support plane (lifting pad_z above the object top), rectify approach to vertical
        # while preserving GraspGen's XY grasp point and jaw-opening yaw.
        jaw_half = 0.036
        if clamp_pad_z_min_m is not None:
            needed_pad_z = float(clamp_pad_z_min_m)
            if support_z_m is not None:
                tip_drop = float(tip_beyond_pad_m) * (-float(approach[2])) + jaw_half * abs(float(jaw_axis[2]))
                needed_pad_z = max(
                    needed_pad_z,
                    float(support_z_m) + float(min_tip_clearance_m) + tip_drop,
                )
            if (
                rectify_thin_object_tilt
                and support_z_m is not None
                and obj_top_z_ref is not None
                and tilt_deg > 2.0
                and needed_pad_z > obj_top_z_ref + 0.002
            ):
                # Rectify to pure top-down [0, 0, -1] preserving GraspGen's jaw XY yaw
                jaw_xy = np.array([jaw_axis[0], jaw_axis[1], 0.0], dtype=np.float64)
                n_jxy = float(np.linalg.norm(jaw_xy))
                if n_jxy < 1e-4:
                    continue
                jaw_axis = jaw_xy / n_jxy
                approach = down.copy()
                normal_axis = np.cross(approach, jaw_axis)
                r_panda = np.column_stack([jaw_axis, normal_axis, approach])
                tilt_deg = 0.0
                needed_pad_z = max(
                    float(clamp_pad_z_min_m),
                    float(support_z_m) + float(min_tip_clearance_m) + float(tip_beyond_pad_m),
                )
            if p_pad[2] < needed_pad_z - 0.025:
                continue
            if p_pad[2] < needed_pad_z:
                p_pad = p_pad.copy()
                p_pad[2] = needed_pad_z
        if clamp_pad_z_max_m is not None and p_pad[2] > float(clamp_pad_z_max_m):
            continue

        # 3D point-cloud antipodal contact & jaw-width verification:
        # Ensures object mass sits between the fingers and local span <= LiteGrip opening.
        if obj_pts_ref is not None:
            rel = obj_pts_ref - p_pad[None, :]
            proj_jaw = rel @ jaw_axis
            proj_norm = rel @ r_panda[:, 1]
            # Slice points within finger-pad width (+/- 2.2 cm along finger normal)
            in_slice = np.abs(proj_norm) <= 0.022
            if int(np.count_nonzero(in_slice)) < 8:
                continue
            jaw_vals = proj_jaw[in_slice]
            # Must have object points inside the finger span (not gripping empty air)
            in_jaws = np.abs(jaw_vals) <= (0.5 * float(max_jaw_width_m))
            if int(np.count_nonzero(in_jaws)) < 8:
                continue
            # Local width of the object along jaw axis must fit inside LiteGrip stroke
            span_jaw = float(np.percentile(jaw_vals, 96) - np.percentile(jaw_vals, 4))
            if span_jaw > float(max_jaw_width_m):
                continue
            # Recenter XY slightly along jaw axis onto actual local slice midpoint so both
            # fingers contact the object simultaneously without pushing it sideways.
            jaw_mid = 0.5 * (float(np.percentile(jaw_vals, 96)) + float(np.percentile(jaw_vals, 4)))
            if abs(jaw_mid) > 0.028:
                continue
            p_pad = p_pad + jaw_mid * jaw_axis
            if clamp_pad_z_min_m is not None and p_pad[2] < float(clamp_pad_z_min_m):
                p_pad[2] = float(clamp_pad_z_min_m)

        p_tip = p_pad + float(tip_beyond_pad_m) * approach
        if support_z_m is not None:
            # Also check both finger outer corners (+-jaw_half * jaw_axis) for tilted grasps
            tip_left_z = float((p_tip + jaw_half * jaw_axis)[2])
            tip_right_z = float((p_tip - jaw_half * jaw_axis)[2])
            min_tip_z = min(float(p_tip[2]), tip_left_z, tip_right_z)
            if min_tip_z < float(support_z_m) + float(min_tip_clearance_m) - 1e-6:
                continue

        jaw_yaw = float(np.arctan2(jaw_axis[1], jaw_axis[0]))
        rot_0 = r_panda @ r_fixed_0
        rot_1 = r_panda @ r_fixed_1

        if expected_center_xy is not None:
            xy_dist = float(
                np.hypot(p_pad[0] - float(expected_center_xy[0]), p_pad[1] - float(expected_center_xy[1]))
            )
            if xy_dist > float(max_xy_offset_m):
                continue

        if prioritize_vertical_tilt:
            # Tall standing bottle mode: verticality (`tilt_deg`) strictly dominates over
            # confidence (1 deg penalty = 1.0 >> full [0, 1] confidence weight 0.15), while
            # cap-center proximity (`xy_dist`, 0.40 per cm) and confidence break ties.
            rank_score = -float(tilt_deg) - 40.0 * float(xy_dist) + 0.15 * float(conf)
        else:
            # Composite score: confidence + mild preference for steeper top-down + proximity to center
            vert_term = 1.0 - (tilt_deg / max(1.0, float(max_tilt_deg)))
            center_term = (
                max(0.0, 1.0 - xy_dist / max(1e-3, float(max_xy_offset_m)))
                if expected_center_xy is not None
                else 0.0
            )
            rank_score = (
                conf
                + float(verticality_weight) * vert_term
                + float(center_weight) * center_term
            )

        out.append(
            LiteGripGraspCandidate(
                convention=convention,
                pad_pos_ref=p_pad.astype(np.float64),
                tip_pos_ref=p_tip.astype(np.float64),
                approach_vec_ref=approach.astype(np.float64),
                jaw_axis_ref=jaw_axis.astype(np.float64),
                rot_ref_0=rot_0.astype(np.float64),
                rot_ref_1=rot_1.astype(np.float64),
                jaw_yaw_rad=jaw_yaw,
                tilt_deg=tilt_deg,
                confidence=conf,
                rank_score=float(rank_score),
                grasp_root_ref=t_ref_root.astype(np.float64),
            )
        )

    out.sort(key=lambda c: (-c.rank_score, -c.confidence, c.tilt_deg))
    if max_candidates > 0:
        out = out[: int(max_candidates)]
    return out


def _encode_depth_m_to_u16_png_b64(
    depth_m: np.ndarray, *, depth_scale: float = 0.0001
) -> str:
    """Encodes float32 depth (meters) into lossless 16-bit PNG (0.1 mm resolution by default)."""
    dep = np.asarray(depth_m, dtype=np.float32)
    dep = np.where(np.isfinite(dep) & (dep > 0.0), dep, 0.0)
    u16 = np.clip(np.round(dep / float(depth_scale)), 0, 65535).astype(np.uint16)
    ok, buf = cv2.imencode(".png", u16, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Failed to PNG-encode uint16 depth image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_mask_png_b64(mask_bool: np.ndarray) -> str:
    mask_u8 = (np.asarray(mask_bool, dtype=bool).astype(np.uint8)) * 255
    ok, buf = cv2.imencode(".png", mask_u8, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Failed to PNG-encode binary object mask")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def backproject_masked_points(
    depth_m: np.ndarray,
    mask_bool: np.ndarray,
    k_mat: np.ndarray,
    *,
    min_depth_m: float = 0.08,
    max_depth_m: float = 2.5,
    max_points: int = 2048,
    seed: int = 42,
    depth_z_bias_m: float = 0.0,
) -> np.ndarray:
    """Back-projects valid masked depth pixels into OpenCV camera-frame (N, 3) float32 points."""
    dep = np.asarray(depth_m, dtype=np.float32)
    mask = np.asarray(mask_bool, dtype=bool)
    h, w = dep.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = (
            cv2.resize(mask.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
            > 127
        )
    valid = mask & np.isfinite(dep) & (dep > float(min_depth_m)) & (dep < float(max_depth_m))
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    if len(xs) > int(max_points):
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(xs), size=int(max_points), replace=False)
        ys = ys[sel]
        xs = xs[sel]

    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    z = dep[ys, xs] + np.float32(depth_z_bias_m)
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    return np.stack([x, y, z], axis=-1).astype(np.float32)


class GraspGenRemoteClient:
    """Persistent keep-alive HTTP client for Jetson Thor NVlabs/GraspGen (:8768)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_s: float = 20.0,
    ) -> None:
        url = (base_url or DEFAULT_GRASPGEN_SERVER_URL).rstrip("/")
        parsed = urlparse(url)
        if not parsed.hostname:
            raise ValueError(f"Invalid GraspGen server URL: {url!r}")
        self.base_url = url
        self.host = parsed.hostname
        self.port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
        self.is_https = parsed.scheme == "https"
        self.prefix = parsed.path.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self.is_https:
                self._conn = http.client.HTTPSConnection(
                    self.host, self.port, timeout=self.timeout_s
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self.host, self.port, timeout=self.timeout_s
                )
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Connection": "keep-alive"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        full_path = f"{self.prefix}{path}"

        last_err: Exception | None = None
        for _ in range(2):
            with self._lock:
                try:
                    conn = self._get_conn()
                    conn.request(method, full_path, body=body, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(
                            f"GraspGen HTTP {resp.status} on {full_path}: {raw.decode('utf-8', 'replace')[:300]}"
                        )
                    return json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    last_err = exc
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
        raise RuntimeError(f"GraspGen request failed ({self.base_url}{path}): {last_err}") from last_err

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health")

    @staticmethod
    def _parse_response(raw: dict[str, Any], wall_ms: float) -> GraspGenResponse:
        grasps_list = raw.get("grasps", [])
        if grasps_list:
            grasps_arr = np.asarray(grasps_list, dtype=np.float64).reshape(-1, 4, 4)
        else:
            grasps_arr = np.zeros((0, 4, 4), dtype=np.float64)
        confs_arr = np.asarray(raw.get("confidences", []), dtype=np.float64).reshape(-1)
        center = np.asarray(raw.get("object_center_cam", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        timing = {str(k): float(v) for k, v in (raw.get("timing") or {}).items()}
        timing["client_wall_ms"] = round(float(wall_ms), 2)
        return GraspGenResponse(
            gripper_name=str(raw.get("gripper_name", "franka_panda")),
            grasps_cam=grasps_arr,
            confidences=confs_arr,
            object_center_cam=center,
            num_object_points=int(raw.get("num_object_points", 0)),
            num_raw_grasps=int(raw.get("num_raw_grasps", 0)),
            collision_filtered=bool(raw.get("collision_filtered", False)),
            timing_ms=timing,
        )

    def predict_from_points(
        self,
        object_points_cam: np.ndarray,
        *,
        scene_points_cam: np.ndarray | None = None,
        num_grasps: int = 200,
        topk_num_grasps: int = 200,
        grasp_threshold: float = 0.20,
        min_grasps: int = 20,
        max_tries: int = 3,
        remove_outliers: bool = True,
        filter_collisions: bool = False,
        collision_threshold: float = 0.002,
    ) -> GraspGenResponse:
        pts = np.asarray(object_points_cam, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 16:
            raise ValueError(f"object_points_cam must have shape (N>=16, 3), got {pts.shape}")
        payload: dict[str, Any] = {
            "object_points": np.round(pts, 5).tolist(),
            "num_grasps": int(num_grasps),
            "topk_num_grasps": int(topk_num_grasps),
            "grasp_threshold": float(grasp_threshold),
            "min_grasps": int(min_grasps),
            "max_tries": int(max_tries),
            "remove_outliers": bool(remove_outliers),
            "filter_collisions": bool(filter_collisions),
            "collision_threshold": float(collision_threshold),
        }
        if scene_points_cam is not None and len(scene_points_cam) > 0:
            payload["scene_points"] = np.round(
                np.asarray(scene_points_cam, dtype=np.float32), 5
            ).tolist()

        t0 = time.perf_counter()
        raw = self._request_json("POST", "/predict_grasps", payload)
        return self._parse_response(raw, (time.perf_counter() - t0) * 1000.0)

    def predict_from_depth_mask(
        self,
        depth_m: np.ndarray,
        mask_bool: np.ndarray,
        k_mat: np.ndarray,
        *,
        depth_scale: float = 0.0001,
        min_depth_m: float = 0.08,
        max_depth_m: float = 2.5,
        max_object_points: int = 2048,
        num_grasps: int = 200,
        topk_num_grasps: int = 200,
        grasp_threshold: float = 0.20,
        min_grasps: int = 20,
        max_tries: int = 3,
        remove_outliers: bool = True,
        filter_collisions: bool = False,
        collision_threshold: float = 0.002,
    ) -> GraspGenResponse:
        """Predicts 6-DoF grasps directly from float32 depth (m) + SAM 3 binary mask."""
        payload: dict[str, Any] = {
            "depth_png_b64": _encode_depth_m_to_u16_png_b64(depth_m, depth_scale=depth_scale),
            "mask_png_b64": _encode_mask_png_b64(mask_bool),
            "intrinsics": {
                "fx": float(k_mat[0, 0]),
                "fy": float(k_mat[1, 1]),
                "cx": float(k_mat[0, 2]),
                "cy": float(k_mat[1, 2]),
                "depth_scale": float(depth_scale),
            },
            "min_depth_m": float(min_depth_m),
            "max_depth_m": float(max_depth_m),
            "max_object_points": int(max_object_points),
            "num_grasps": int(num_grasps),
            "topk_num_grasps": int(topk_num_grasps),
            "grasp_threshold": float(grasp_threshold),
            "min_grasps": int(min_grasps),
            "max_tries": int(max_tries),
            "remove_outliers": bool(remove_outliers),
            "filter_collisions": bool(filter_collisions),
            "collision_threshold": float(collision_threshold),
        }
        t0 = time.perf_counter()
        raw = self._request_json("POST", "/predict_grasps", payload)
        return self._parse_response(raw, (time.perf_counter() - t0) * 1000.0)
