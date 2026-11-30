"""From-scratch environment & 3D hand-eye calibration for LiteArm SE + RealSense D405.

Designed so a new camera model and changed physical workspace can be calibrated
completely from scratch without reusing legacy D435i extrinsics or mount planes:
  1. `--record-env`: interactive drag-teach (arm unpowered/disabled) to record
     `robot_home.json`, `mount_plane.json`, `table_z_m`, and `place_pose.json`.
  2. Default live hand-eye mode: uses background-differencing against a clear
     parked frame (no prior `calib_extrinsics.json` required!) plus full D405
     lens distortion (`dist_coeffs`) to solve `R_base_cam`, `p_base_cam`, and
     `depth_z_bias_m`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

from litearm_sim2real.config_cal import (
    DEFAULT_REAL_DEPTH_Z_BIAS_M,
    import_handeye_studio_result,
    load_calibration_bundle,
    load_camera_config,
)
from litearm_sim2real.constants import (
    ARM_JOINTS,
    CONTROL_PERIOD_S,
    D405_CONFIG_DIR,
    GOAL_POSITION_KEYS,
    GRIPPER_JOINT,
    JOINT_POSITION_KEYS,
    PAD_TCP_OFFSET_Z_M,
    TIP_TCP_OFFSET_Z_M,
)
from litearm_sim2real.real_devices import (
    LiteArmRealFollowerDevice,
    RealSenseCameraDevice,
    create_real_device_layer,
)
from litearm_sim2real.safety import LiteArmSafetyAndIk


def _build_calib_waypoints(
    safety: LiteArmSafetyAndIk, q_start: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Builds 8 collision-free pitched-down calibration poses across 2 Z planes."""
    targets_base = [
        np.array([-0.10, 0.21, 0.230]),
        np.array([0.00, 0.21, 0.230]),
        np.array([0.10, 0.21, 0.230]),
        np.array([0.10, 0.29, 0.230]),
        np.array([0.00, 0.29, 0.275]),
        np.array([-0.10, 0.29, 0.230]),
        np.array([-0.06, 0.25, 0.275]),
        np.array([0.06, 0.25, 0.275]),
    ]

    waypoints: list[tuple[np.ndarray, np.ndarray]] = []
    q_prev = q_start.copy()
    for p_tip in targets_base:
        j1_aim = float(np.arctan2(-p_tip[0], p_tip[1]))
        z_ax = np.array([p_tip[0] * 0.6, p_tip[1] * 2.0, -0.78], dtype=np.float64)
        z_ax /= np.linalg.norm(z_ax)
        y_ax = np.cross(np.array([0.0, 0.0, 1.0]), z_ax)
        y_ax /= np.linalg.norm(y_ax)
        x_ax = np.cross(y_ax, z_ax)
        rot_down = np.column_stack([x_ax, y_ax, z_ax])

        q_seed = np.array([j1_aim, -0.55, 0.0, -2.05, 0.0, -0.55, 0.0], dtype=np.float64)
        q = safety.solve_se3_ik(
            p_tip,
            rot_down,
            q_seed=q_seed,
            q_posture=q_seed,
            site="tip_tcp",
            max_iters=160,
        )
        viol = safety.check_path_safe(q_prev, q, steps=20, gripper_norm=0.0)
        if viol is not None:
            raise RuntimeError(f"Calibration path unsafe to {p_tip.tolist()}: {viol}")
        if float(np.max(np.abs(q - q_prev))) > 1.8:
            raise RuntimeError(
                f"Large joint jump to {p_tip.tolist()}: {np.round(q - q_prev, 3).tolist()}"
            )
        waypoints.append((p_tip, q))
        q_prev = q
    viol_back = safety.check_path_safe(q_prev, q_start, steps=20, gripper_norm=0.0)
    if viol_back is not None:
        raise RuntimeError(f"Calibration return path unsafe: {viol_back}")
    return waypoints


def _detect_closed_tip_bootstrap(
    rgb: np.ndarray,
    dep: np.ndarray,
    bg_rgb: np.ndarray,
    bg_dep: np.ndarray,
    *,
    uv_hint: tuple[float, float] | None = None,
    dir_uv: tuple[float, float] | None = None,
) -> tuple[float, float, float] | None:
    """Detects the closed dark fingertip apex via foreground delta vs parked frame.

    Works completely from scratch (no prior extrinsics needed) by segmenting the
    newly-entered dark foreground arm/gripper pixels relative to the parked clear
    frame, then locating the protruding fingertip apex along its principal axis
    away from the arm entry edge. If an existing `uv_hint` & `dir_uv` are passed,
    restricts search around the hint for refinement.
    """
    h, w = dep.shape
    if uv_hint is not None:
        u0, v0 = float(uv_hint[0]), float(uv_hint[1])
        half = 160
        x1, x2 = max(0, int(round(u0 - half))), min(w, int(round(u0 + half)))
        y1, y2 = max(0, int(round(v0 - half))), min(h, int(round(v0 + half)))
    else:
        x1, y1, x2, y2 = 0, 0, w, h

    sub_rgb = rgb[y1:y2, x1:x2]
    sub_bg = bg_rgb[y1:y2, x1:x2]
    sub_dep = dep[y1:y2, x1:x2]
    sub_bg_dep = bg_dep[y1:y2, x1:x2]

    gray = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2GRAY)
    rgb_diff = np.max(np.abs(sub_rgb.astype(np.int16) - sub_bg.astype(np.int16)), axis=2)

    valid_d = (sub_dep > 0.15) & (sub_dep < 0.75)
    valid_bg_d = (sub_bg_dep > 0.15) & (sub_bg_dep < 1.50)
    closer_than_bg = valid_d & ((~valid_bg_d) | ((sub_bg_dep - sub_dep) > 0.045))

    # Moving dark gripper + arm pixels (closer than background and visually changed)
    fg_dark = closer_than_bg & (gray < 85) & (rgb_diff > 20)
    mask_u8 = (fg_dark.astype(np.uint8)) * 255
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8)
    if n_lbl <= 1:
        return None

    # Pick largest foreground arm/gripper component (or best along dir_uv if hint provided)
    best_idx = -1
    best_score = -1e9
    for idx in range(1, n_lbl):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 250:
            continue
        if uv_hint is not None and dir_uv is not None:
            ys, xs = np.where(labels == idx)
            proj = (xs + x1 - uv_hint[0]) * dir_uv[0] + (ys + y1 - uv_hint[1]) * dir_uv[1]
            score = float(np.percentile(proj, 95))
        else:
            score = float(area)
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx < 0:
        return None

    ys, xs = np.where(labels == best_idx)
    us = xs.astype(np.float64) + x1
    vs = ys.astype(np.float64) + y1

    if dir_uv is not None:
        du, dv = float(dir_uv[0]), float(dir_uv[1])
    else:
        # Estimate arm-to-tip direction via PCA of foreground component, pointing
        # away from the nearest image border / closer (higher) arm links.
        pts_uv = np.column_stack([us, vs])
        mean_uv = np.mean(pts_uv, axis=0)
        centered = pts_uv - mean_uv
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        axis = vt[0]
        # The tip is typically deeper (further from overhead camera, larger depth)
        # than the upper wrist/forearm links entering from the mount side.
        proj_tmp = centered @ axis
        lo_sel = proj_tmp <= np.percentile(proj_tmp, 15)
        hi_sel = proj_tmp >= np.percentile(proj_tmp, 85)
        d_comp = sub_dep[ys, xs]
        d_lo = float(np.median(d_comp[lo_sel])) if np.any(lo_sel) else 0.0
        d_hi = float(np.median(d_comp[hi_sel])) if np.any(hi_sel) else 0.0
        if d_lo > d_hi:
            axis = -axis
        du, dv = float(axis[0]), float(axis[1])

    proj = us * du + vs * dv
    p_hi = float(np.max(proj))
    tip_sel = proj >= (p_hi - 5.0)
    u_tip = float(np.median(us[tip_sel]))
    v_tip = float(np.median(vs[tip_sel]))

    ui = int(np.clip(round(u_tip - 6.0 * du), 3, w - 4))
    vi = int(np.clip(round(v_tip - 6.0 * dv), 3, h - 4))
    patch = dep[vi - 3 : vi + 4, ui - 3 : ui + 4]
    valid_p = patch[(patch > 0.15) & (patch < 0.75)]
    d_tip = float(np.median(valid_p)) if valid_p.size > 0 else float(np.median(sub_dep[ys, xs]))
    return u_tip, v_tip, d_tip


def _record_environment_interactive(config_dir: Path) -> int:
    """Interactive drag-teach recorder for new workspace safety boundaries.

    Records `robot_home.json`, `mount_plane.json`, `table_z_m` (in `calib_extrinsics.json`),
    and `place_pose.json` while LiteArm motors are disabled (read-only telemetry).
    """
    import litearm as pa

    config_dir.mkdir(parents=True, exist_ok=True)
    safety_fk = LiteArmSafetyAndIk(
        mount_plane=type("MP", (), {"signed_distance": lambda self, pts: np.ones(len(pts))})(),
        table_z_m=-0.2,
    )

    with pa.Arm().connect() as arm:
        st0 = arm.get_state(refresh=True, timeout=0.6).value
        if st0 and st0.enabled:
            print("[env-rec] WARNING: Arm is currently enabled. Disable/zero-g before hand-guiding.")

        def read_pose(prompt_msg: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            input(f"\n[env-rec] {prompt_msg}\nPress ENTER to capture...")
            st = arm.get_state(refresh=True, timeout=0.6).value
            q = np.asarray(st.q, dtype=np.float64)
            t_ee = safety_fk.fk_flange(q)
            r_ee, p_ee = t_ee[:3, :3], t_ee[:3, 3]
            p_tip = p_ee + r_ee @ np.array([0.0, 0.0, TIP_TCP_OFFSET_Z_M])
            p_pad = p_ee + r_ee @ np.array([0.0, 0.0, PAD_TCP_OFFSET_Z_M])
            print(f"  Captured q={np.round(q, 4).tolist()} tip={np.round(p_tip, 4).tolist()}")
            return q, p_tip, p_pad

        # 1. Home / park pose
        q_home, p_home_tip, _ = read_pose("1/4 Fold arm to PARK pose (clear of camera FOV).")
        (config_dir / "robot_home.json").write_text(
            json.dumps(
                {
                    "note": f"Recorded for new environment at {time.strftime('%Y-%m-%d %H:%M:%S')}",
                    "q_rad": q_home.tolist(),
                    "tool_tip_base_m": p_home_tip.tolist(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # 2. Mount plane (3 points on camera bracket)
        pts_mp = []
        for idx in range(3):
            _, p_t, _ = read_pose(f"2/4 Touch point {idx + 1}/3 on the camera mount/bracket plane.")
            pts_mp.append(p_t)
        p0, p1, p2 = pts_mp
        normal = np.cross(p1 - p0, p2 - p0)
        normal /= np.linalg.norm(normal)
        # Ensure normal points toward the robot-safe side (home tip side)
        if float(np.dot(p_home_tip - p0, normal)) < 0:
            normal = -normal
        (config_dir / "mount_plane.json").write_text(
            json.dumps(
                {
                    "note": "camera-mount face, base frame; n points to ALLOWED side",
                    "normal": normal.tolist(),
                    "point": p0.tolist(),
                    "touched_points": [p.tolist() for p in pts_mp],
                    "home_distance_m": float(np.dot(p_home_tip - p0, normal)),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # 3. Table surface height (3 touch points)
        pts_tbl = []
        for idx in range(3):
            _, p_t, _ = read_pose(f"3/4 Touch workspace tabletop point {idx + 1}/3 with closed fingertip.")
            pts_tbl.append(p_t)
        table_z_m = float(np.median([p[2] for p in pts_tbl]))
        (config_dir / "calib_touches.json").write_text(
            json.dumps({str(i): p.tolist() for i, p in enumerate(pts_tbl)}, indent=2) + "\n",
            encoding="utf-8",
        )

        # 4. Drop-box placement pose
        q_place, _, p_place_pad = read_pose("4/4 Move gripper to DROP pose above target box.")
        (config_dir / "place_pose.json").write_text(
            json.dumps(
                {
                    "note": f"Drop-box pose recorded at {time.strftime('%Y-%m-%d %H:%M:%S')}",
                    "tool_pose": p_place_pad.tolist() + [0.0, 0.0, 0.0],
                    "tcp_offset_m": PAD_TCP_OFFSET_Z_M,
                    "q_rad": q_place.tolist(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # Persist table_z_m into calib_extrinsics.json if present
        ext_path = config_dir / "calib_extrinsics.json"
        if ext_path.exists():
            ext = json.loads(ext_path.read_text(encoding="utf-8"))
            ext["table_z_m"] = table_z_m
            ext_path.write_text(json.dumps(ext, indent=2) + "\n", encoding="utf-8")

        print(f"\n[env-rec] Saved environment files into {config_dir} (table_z_m={table_z_m:.4f}m).")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-dir", type=Path, default=D405_CONFIG_DIR)
    p.add_argument("--record-env", action="store_true", help="Interactive drag-teach for home/mount/table/place")
    p.add_argument(
        "--import-handeye-studio",
        type=Path,
        default=None,
        help="Import an eye_to_hand JSON/YAML exported from HandEye Studio into calib_extrinsics.json",
    )
    p.add_argument("--depth-z-bias-m", type=float, default=0.0, help="Depth Z bias (m) when importing HandEye Studio")
    p.add_argument("--dry-run", action="store_true", help="Only validate IK & safety offline")
    p.add_argument("--apply", action="store_true", help="Write solved extrinsics into calib_extrinsics.json")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/camera_setup"))
    args = p.parse_args()

    if args.import_handeye_studio is not None:
        out = import_handeye_studio_result(
            args.import_handeye_studio,
            args.config_dir,
            depth_z_bias_m=args.depth_z_bias_m,
        )
        print(f"[cal] Imported HandEye Studio eye_to_hand result -> {out}")
        return 0

    if args.record_env:
        return _record_environment_interactive(args.config_dir)

    cam_cfg = load_camera_config(args.config_dir)
    cal = load_calibration_bundle(args.config_dir, allow_uncalibrated=True)
    safety = LiteArmSafetyAndIk(mount_plane=cal.mount_plane, table_z_m=cal.table_z_m)
    waypoints = _build_calib_waypoints(safety, cal.home_q)
    print(
        f"[cal] Validated {len(waypoints)} collision-free poses for "
        f"{cam_cfg.camera_model} ({cam_cfg.camera_serial}), "
        f"prior_calibrated={cal.camera.extrinsics_calibrated}."
    )
    if args.dry_run:
        for i, (pt, q) in enumerate(waypoints):
            print(f"  pose {i}: tip={np.round(pt, 3).tolist()} q={np.round(q, 3).tolist()}")
        return 0

    follower = LiteArmRealFollowerDevice(safety=safety, enable_motion=True)
    cam = RealSenseCameraDevice(config_dir=args.config_dir)
    follower.connect()
    try:
        cam.connect()
    except Exception:
        follower.close()
        raise

    k_mat = cam.k_matrix if cam.k_matrix is not None else cam_cfg.k_mat.copy()
    dist_coeffs = cam.dist_coeffs if cam.dist_coeffs is not None else cam_cfg.dist_coeffs.copy()

    dl = create_real_device_layer(follower, cam, control_period_seconds=CONTROL_PERIOD_S)
    jkeys = [JOINT_POSITION_KEYS[j] for j in (*ARM_JOINTS, GRIPPER_JOINT)]
    gkeys = [GOAL_POSITION_KEYS[j] for j in (*ARM_JOINTS, GRIPPER_JOINT)]

    def move_to(q_cmd_cur: np.ndarray, q_tgt: np.ndarray, grip: float, min_dur: float = 1.2) -> tuple[np.ndarray, dict]:
        max_delta = float(np.max(np.abs(q_tgt - q_cmd_cur)))
        dur = max(min_dur, max_delta / 0.75)
        n_steps = max(2, int(round(dur / CONTROL_PERIOD_S)))
        meas = {}
        for k in range(1, n_steps + 1):
            u = 0.5 * (1.0 - float(np.cos(np.pi * k / n_steps)))
            q_i = (1.0 - u) * q_cmd_cur + u * q_tgt
            cmd = {gk: np.float32(val) for gk, val in zip(gkeys[:7], q_i)}
            cmd[gkeys[7]] = np.float32(grip)
            meas = dl.step(cmd)
        return q_tgt.copy(), meas

    def hold_at(q_hold: np.ndarray, grip: float, dur: float) -> dict:
        n_steps = max(1, int(round(dur / CONTROL_PERIOD_S)))
        cmd = {gk: np.float32(val) for gk, val in zip(gkeys[:7], q_hold)}
        cmd[gkeys[7]] = np.float32(grip)
        meas = {}
        for _ in range(n_steps):
            meas = dl.step(cmd)
        return meas

    samples_3d: list[np.ndarray] = []
    samples_uv: list[tuple[float, float]] = []
    samples_d: list[float] = []
    panels: list[np.ndarray] = []

    try:
        dl.begin_stepping()
        q_cur = follower.current_arm_target_q
        q_cur, _ = move_to(q_cur, cal.home_q, 1.0, min_dur=1.2)
        _ = hold_at(q_cur, 0.0, 0.8)

        # Capture clean background frame while arm is parked
        meas_bg = hold_at(q_cur, 0.0, 0.35)
        bg_rgb = np.asarray(meas_bg["overhead_cam"], dtype=np.uint8)
        bg_dep = np.asarray(meas_bg["overhead_cam_depth"], dtype=np.float32)

        use_hint = bool(cal.camera.extrinsics_calibrated)
        for idx, (_, q_wp) in enumerate(waypoints):
            q_cur, _ = move_to(q_cur, q_wp, 0.0, min_dur=1.0)
            meas = hold_at(q_cur, 0.0, 0.55)
            q_meas = np.array([float(meas[k]) for k in jkeys[:7]], dtype=np.float64)
            t_ee = safety.fk_flange(q_meas)
            r_ee, p_ee = t_ee[:3, :3], t_ee[:3, 3]
            p_tip = p_ee + r_ee @ np.array([0.0, 0.0, TIP_TCP_OFFSET_Z_M], dtype=np.float64)

            uv_hint = None
            dir_uv = None
            if use_hint:
                uv_h = cal.camera.base_to_pixel(p_tip)
                uv_f = cal.camera.base_to_pixel(p_ee)
                d_uv = uv_h - uv_f
                norm_uv = float(np.hypot(d_uv[0], d_uv[1]))
                if norm_uv > 1.0:
                    uv_hint = (float(uv_h[0]), float(uv_h[1]))
                    dir_uv = (float(d_uv[0] / norm_uv), float(d_uv[1] / norm_uv))

            rgb = np.asarray(meas["overhead_cam"], dtype=np.uint8)
            dep = np.asarray(meas["overhead_cam_depth"], dtype=np.float32)
            det_uvd = _detect_closed_tip_bootstrap(
                rgb, dep, bg_rgb, bg_dep, uv_hint=uv_hint, dir_uv=dir_uv
            )
            print(f"[cal] pose {idx}: fk_tip={np.round(p_tip, 4).tolist()} det_uvd={det_uvd}")

            vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if uv_hint is not None:
                cv2.drawMarker(
                    vis, (int(round(uv_hint[0])), int(round(uv_hint[1]))), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2
                )
            if det_uvd is not None:
                u_t, v_t, d_t = det_uvd
                samples_3d.append(p_tip)
                samples_uv.append((u_t, v_t))
                samples_d.append(d_t)
                cv2.drawMarker(vis, (int(round(u_t)), int(round(v_t))), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
                cv2.putText(
                    vis,
                    f"#{idx} det=({u_t:.1f},{v_t:.1f}) d={d_t:.3f}",
                    (20, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(vis, f"#{idx} NO TIP DETECTED", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            panels.append(cv2.resize(vis, (480, 270)))

        q_cur, _ = move_to(q_cur, cal.home_q, 0.0, min_dur=1.2)
        _ = hold_at(q_cur, 1.0, 0.4)
        dl.end_stepping()
    finally:
        for dev in (follower, cam):
            dev.close()

    while len(panels) < 8:
        panels.append(np.zeros((270, 480, 3), dtype=np.uint8))
    sheet = np.vstack([np.hstack(panels[:4]), np.hstack(panels[4:8])])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = args.out_dir / "handeye_cal_sheet.png"
    cv2.imwrite(str(sheet_path), sheet)
    print(f"[cal] Saved verification sheet: {sheet_path}")

    samples_path = args.out_dir / "handeye_samples.json"
    samples_path.write_text(
        json.dumps(
            {
                "camera_model": cam_cfg.camera_model,
                "camera_serial": cam_cfg.camera_serial,
                "pts_base": [p.tolist() for p in samples_3d],
                "pts_uv": [list(uv) for uv in samples_uv],
                "pts_d": [float(d) for d in samples_d],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if len(samples_3d) < 6:
        print(f"[cal] ERROR: Only {len(samples_3d)} valid tip detections; aborting solve.")
        return 1

    pts_base = np.asarray(samples_3d, dtype=np.float64)
    pts_uv = np.asarray(samples_uv, dtype=np.float64)

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts_base,
        pts_uv,
        k_mat,
        dist_coeffs,
        reprojectionError=4.5,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 5:
        ok, rvec, tvec = cv2.solvePnP(
            pts_base, pts_uv, k_mat, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        inl = np.arange(len(pts_base))
    else:
        inl = inliers.ravel()
        ok, rvec, tvec = cv2.solvePnP(
            pts_base[inl],
            pts_uv[inl],
            k_mat,
            dist_coeffs,
            rvec,
            tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

    r_cam_base, _ = cv2.Rodrigues(rvec)
    r_base_cam_new = r_cam_base.T
    p_base_cam_new = (-r_base_cam_new @ tvec.reshape(3)).ravel()

    pts_cam = (pts_base[inl] - p_base_cam_new) @ r_base_cam_new
    z_cam_true = pts_cam[:, 2]
    depth_bias_est = float(np.median(z_cam_true - np.asarray(samples_d)[inl]))

    proj_uv, _ = cv2.projectPoints(pts_base[inl], rvec, tvec, k_mat, dist_coeffs)
    proj_uv = proj_uv.reshape(-1, 2)
    px_errs = np.linalg.norm(proj_uv - pts_uv[inl], axis=1)

    err_3d_mm = []
    for i in inl:
        und = cv2.undistortPoints(
            np.array([[[pts_uv[i, 0], pts_uv[i, 1]]]], dtype=np.float64), k_mat, dist_coeffs
        ).reshape(2)
        zc = samples_d[i] + depth_bias_est
        p_cam = np.array([und[0] * zc, und[1] * zc, zc], dtype=np.float64)
        p_est = r_base_cam_new @ p_cam + p_base_cam_new
        err_3d_mm.append(float(np.linalg.norm(p_est - pts_base[i]) * 1000.0))

    print(f"[cal] Inliers: {len(inl)}/{len(pts_base)}")
    print(f"[cal] New p_base_cam: {np.round(p_base_cam_new, 5).tolist()}")
    print(f"[cal] Reprojection px error: mean={np.mean(px_errs):.2f} px, max={np.max(px_errs):.2f} px")
    print(f"[cal] 3D RGB-D localization error: mean={np.mean(err_3d_mm):.2f} mm, max={np.max(err_3d_mm):.2f} mm")
    print(f"[cal] Fitted depth_z_bias_m: {depth_bias_est:.5f} m (prior={DEFAULT_REAL_DEPTH_Z_BIAS_M:.5f} m)")

    if args.apply:
        ext_path = args.config_dir / "calib_extrinsics.json"
        if ext_path.exists():
            bak_path = args.config_dir / f"calib_extrinsics.json.bak_{time.strftime('%Y%m%d_%H%M%S')}"
            shutil.copy2(ext_path, bak_path)
        ext = json.loads(ext_path.read_text(encoding="utf-8")) if ext_path.exists() else {}
        ext.update(
            {
                "camera_model": cam_cfg.camera_model,
                "camera_serial": cam_cfg.camera_serial,
                "image_width": cam_cfg.image_width,
                "image_height": cam_cfg.image_height,
                "depth_scale": cam_cfg.depth_scale,
                "K": k_mat.tolist(),
                "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
                "distortion_model": cam_cfg.distortion_model,
                "extrinsics_calibrated": True,
                "R_base_cam": r_base_cam_new.tolist(),
                "p_base_cam": p_base_cam_new.tolist(),
                "offset_m": [0.0, 0.0, 0.0],
                "xy_correction": None,
                "depth_z_bias_m": depth_bias_est,
                "reproj_px": float(np.mean(px_errs)),
                "table_z_m": float(cal.table_z_m),
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                "note_live_cal": (
                    f"{len(inl)}-inlier bootstrap PnP with distortion ({cam_cfg.camera_model}); "
                    f"mean_3d_err={np.mean(err_3d_mm):.2f}mm"
                ),
            }
        )
        ext_path.write_text(json.dumps(ext, indent=2) + "\n", encoding="utf-8")
        print(f"[cal] Updated {ext_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
