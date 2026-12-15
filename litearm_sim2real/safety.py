"""FK, safety envelope checks, and 7-DoF SE(3) IK for LiteArm SE + LiteGrip."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Sequence

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from litearm_sim2real.config_cal import MountPlane
from litearm_sim2real.constants import (
    ARM_JOINT_LIMITS,
    ARM_JOINTS,
    MOUNT_MARGIN_M,
    PAD_TCP_OFFSET_Z_M,
    REAL_GRIPPER_FLANGE_YAW_RAD,
    ROBOT_XML_PATH,
    TABLE_LINK_MARGIN_M,
    TABLE_TIP_MARGIN_M,
    TIP_TCP_OFFSET_Z_M,
)


def build_calibrated_litearm_spec(
    robot_xml_path: str | Path = ROBOT_XML_PATH,
    *,
    gripper_flange_yaw_rad: float = REAL_GRIPPER_FLANGE_YAW_RAD,
    pad_tcp_offset_z_m: float = PAD_TCP_OFFSET_Z_M,
    tip_tcp_offset_z_m: float = TIP_TCP_OFFSET_Z_M,
) -> mujoco.MjSpec:
    """Loads `robot.xml` and aligns gripper mounting + TCP sites to real hardware.

    Empirical verification against live D435i + firmware FK showed the physical
    LiteGrip opens along `ee_link Y` (rotated +pi/2 around flange Z relative
    to `robot.xml`), with pad centers at +0.160835 m and pointed tips at
    +0.176629 m along `ee_link +Z`.
    """
    spec = mujoco.MjSpec.from_file(str(robot_xml_path))

    # Align gripper_base orientation on ee_link so jaws translate along ee_link Y
    gbase = spec.body("gripper_base")
    half = 0.5 * float(gripper_flange_yaw_rad)
    gbase.quat = [float(np.cos(half)), 0.0, 0.0, float(np.sin(half))]

    # Align tcp_link z-position to actual pad center (0.160835 - 0.0641 = 0.096735 m)
    gbase_z = float(gbase.pos[2])  # 0.0641 m in robot.xml
    tcp_body = spec.body("tcp_link")
    tcp_body.pos = [0.0, 0.0, float(pad_tcp_offset_z_m) - gbase_z]

    # Add flange-aligned sites directly under ee_link for clean kinematics & IK
    ee = spec.body("ee_link")
    ee.add_site(
        name="pad_tcp",
        pos=[0.0, 0.0, float(pad_tcp_offset_z_m)],
        quat=[1.0, 0.0, 0.0, 0.0],
        size=[0.004, 0.004, 0.004],
        rgba=[0.1, 0.9, 0.3, 0.7],
    )
    ee.add_site(
        name="tip_tcp",
        pos=[0.0, 0.0, float(tip_tcp_offset_z_m)],
        quat=[1.0, 0.0, 0.0, 0.0],
        size=[0.003, 0.003, 0.003],
        rgba=[1.0, 0.85, 0.1, 0.7],
    )

    # Widen gripper ctrlrange slightly below 0 (-0.004 m) for firm thin-wall pinch
    gact = spec.actuator("gripper")
    gact.ctrlrange = [-0.004, 0.0425]
    return spec


@dataclass(frozen=True)
class SafetyViolation:
    reason: str
    value: float
    limit: float


# Radial gravity-sag scaling under fixed joint PD gains (ARM_FOLLOW_KP):
# near base (r <= 0.16 m) cantilever moment is small (~25% of full sag), ramping
# linearly to 100% of full sag at extended reach (r >= 0.46 m).
GRAVITY_SAG_R_NEAR_M = 0.16
GRAVITY_SAG_R_FAR_M = 0.46
GRAVITY_SAG_MIN_SCALE = 0.25


def effective_gravity_sag_z(
    xy: Sequence[float] | np.ndarray,
    full_sag_z_m: float,
    *,
    r_near_m: float = GRAVITY_SAG_R_NEAR_M,
    r_far_m: float = GRAVITY_SAG_R_FAR_M,
    min_scale: float = GRAVITY_SAG_MIN_SCALE,
) -> float:
    """Computes reach-dependent downward tip gravity sag compensation (m)."""
    full = max(0.0, float(full_sag_z_m))
    if full <= 0.0:
        return 0.0
    r = float(np.hypot(float(xy[0]), float(xy[1])))
    span = max(1e-6, float(r_far_m) - float(r_near_m))
    frac = float(np.clip((r - float(r_near_m)) / span, 0.0, 1.0))
    scale = float(min_scale) + (1.0 - float(min_scale)) * frac
    return full * scale


class LiteArmSafetyAndIk:
    """Exact FK, hardware safety plane guards, and 7-DoF SE(3) IK for LiteArm SE."""

    def __init__(
        self,
        *,
        mount_plane: MountPlane,
        table_z_m: float = -0.0151,
        mount_margin_m: float = MOUNT_MARGIN_M,
        link_table_margin_m: float = TABLE_LINK_MARGIN_M,
        tip_table_margin_m: float = TABLE_TIP_MARGIN_M,
        pad_tcp_offset_z_m: float = PAD_TCP_OFFSET_Z_M,
        tip_tcp_offset_z_m: float = TIP_TCP_OFFSET_Z_M,
        gravity_sag_z_m: float = 0.0,
    ) -> None:
        spec = build_calibrated_litearm_spec(
            pad_tcp_offset_z_m=pad_tcp_offset_z_m,
            tip_tcp_offset_z_m=tip_tcp_offset_z_m,
        )
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._mask_data = mujoco.MjData(self.model)
        self._mask_lock = threading.Lock()

        self.mount_plane = mount_plane
        self.table_z_m = float(table_z_m)
        self.mount_margin_m = float(mount_margin_m)
        self.link_table_margin_m = float(link_table_margin_m)
        self.tip_table_margin_m = float(tip_table_margin_m)
        self.gravity_sag_z_m = max(0.0, float(gravity_sag_z_m))

        self.arm_jids = [self.model.joint(j).id for j in ARM_JOINTS]
        self.arm_qpos_adr = self.model.jnt_qposadr[self.arm_jids].copy()
        self.arm_dof_adr = self.model.jnt_dofadr[self.arm_jids].copy()
        self.q_min = np.array([ARM_JOINT_LIMITS[j][0] for j in ARM_JOINTS], dtype=np.float64)
        self.q_max = np.array([ARM_JOINT_LIMITS[j][1] for j in ARM_JOINTS], dtype=np.float64)

        self.grip_r_adr = int(self.model.joint("gripper").qposadr[0])
        self.grip_l_adr = int(self.model.joint("gripper_left").qposadr[0])

        self.ee_body_id = int(self.model.body("ee_link").id)
        self.pad_site_id = int(self.model.site("pad_tcp").id)
        self.tip_site_id = int(self.model.site("tip_tcp").id)
        self.arm_body_ids = list(range(1, self.model.nbody))
        self.moving_link_ids = [
            int(self.model.body(n).id)
            for n in ("link2", "link3", "link4", "link5", "link6", "link7", "ee_link", "gripper_base")
        ]
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)

    def _set_q(self, q_arm: Sequence[float] | np.ndarray, gripper_norm: float = 1.0) -> None:
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.arm_qpos_adr] = np.asarray(q_arm, dtype=np.float64)[:7]
        slide = float(np.clip(gripper_norm, 0.0, 1.0)) * 0.0425
        self.data.qpos[self.grip_r_adr] = slide
        self.data.qpos[self.grip_l_adr] = slide

    def fk_pad_tcp(self, q_arm: Sequence[float] | np.ndarray) -> np.ndarray:
        """Returns 4x4 T_base_pad_tcp (+Z points forward out of gripper, +Y is jaw axis)."""
        self._set_q(q_arm)
        mujoco.mj_kinematics(self.model, self.data)
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] = self.data.site_xmat[self.pad_site_id].reshape(3, 3)
        t[:3, 3] = self.data.site_xpos[self.pad_site_id]
        return t

    def fk_flange(self, q_arm: Sequence[float] | np.ndarray) -> np.ndarray:
        """Returns 4x4 T_base_ee_link matching LiteArm firmware get_tcp()."""
        self._set_q(q_arm)
        mujoco.mj_kinematics(self.model, self.data)
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] = self.data.xmat[self.ee_body_id].reshape(3, 3)
        t[:3, 3] = self.data.xpos[self.ee_body_id]
        return t

    def check_joints_safe(
        self,
        q_arm: Sequence[float] | np.ndarray,
        *,
        gripper_norm: float = 1.0,
        prev_q: Sequence[float] | np.ndarray | None = None,
        max_step_rad: float | None = None,
        allow_near_table_tip: bool = True,
    ) -> SafetyViolation | None:
        """Validates joint bounds, mount plane clearance, tabletop floor, and step size."""
        q = np.asarray(q_arm, dtype=np.float64)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            return SafetyViolation("nonfinite_or_bad_shape", float("nan"), 0.0)
        for i in range(7):
            if q[i] < self.q_min[i] - 1e-4 or q[i] > self.q_max[i] + 1e-4:
                return SafetyViolation(
                    f"joint{i+1}_limit",
                    float(q[i]),
                    float(self.q_min[i] if q[i] < self.q_min[i] else self.q_max[i]),
                )
        if prev_q is not None and max_step_rad is not None:
            pq = np.asarray(prev_q, dtype=np.float64)
            step = float(np.max(np.abs(q - pq)))
            if step > float(max_step_rad):
                return SafetyViolation("max_step_exceeded", step, float(max_step_rad))

        self._set_q(q, gripper_norm=gripper_norm)
        mujoco.mj_kinematics(self.model, self.data)

        # Sample link points + gripper extremities against mount half-space & table floor
        pts_mount = [self.data.xpos[b] for b in self.moving_link_ids]
        pts_mount.append(self.data.site_xpos[self.pad_site_id])
        pts_mount.append(self.data.site_xpos[self.tip_site_id])
        r_ee = self.data.xmat[self.ee_body_id].reshape(3, 3)
        p_ee = self.data.xpos[self.ee_body_id]
        for sgn in (-1.0, 1.0):
            pts_mount.append(p_ee + r_ee @ np.array([0.0, sgn * 0.045, TIP_TCP_OFFSET_Z_M]))
            pts_mount.append(p_ee + r_ee @ np.array([0.0, sgn * 0.045, 0.098]))

        pts_arr = np.asarray(pts_mount, dtype=np.float64)
        min_mount = float(np.min(self.mount_plane.signed_distance(pts_arr)))
        if min_mount < self.mount_margin_m:
            return SafetyViolation("mount_plane_clearance", min_mount, self.mount_margin_m)

        # Non-tip links must remain comfortably above table
        link_min_z = float(min(self.data.xpos[b][2] for b in self.moving_link_ids))
        req_link_z = self.table_z_m + self.link_table_margin_m
        if link_min_z < req_link_z:
            return SafetyViolation("link_table_clearance", link_min_z, req_link_z)

        # Finger tips + outer jaw corners floor guard
        tip_pts = np.asarray(
            [
                self.data.site_xpos[self.tip_site_id],
                p_ee + r_ee @ np.array([0.0, 0.045, TIP_TCP_OFFSET_Z_M]),
                p_ee + r_ee @ np.array([0.0, -0.045, TIP_TCP_OFFSET_Z_M]),
                p_ee + r_ee @ np.array([0.015, 0.0, TIP_TCP_OFFSET_Z_M]),
                p_ee + r_ee @ np.array([-0.015, 0.0, TIP_TCP_OFFSET_Z_M]),
            ],
            dtype=np.float64,
        )
        margin = self.tip_table_margin_m if allow_near_table_tip else self.link_table_margin_m
        if self.gravity_sag_z_m > 0.0:
            r_pts = np.hypot(tip_pts[:, 0], tip_pts[:, 1])
            span = max(1e-6, GRAVITY_SAG_R_FAR_M - GRAVITY_SAG_R_NEAR_M)
            frac = np.clip((r_pts - GRAVITY_SAG_R_NEAR_M) / span, 0.0, 1.0)
            sag_pts = self.gravity_sag_z_m * (
                GRAVITY_SAG_MIN_SCALE + (1.0 - GRAVITY_SAG_MIN_SCALE) * frac
            )
            req_pts = self.table_z_m + sag_pts + margin
            clearances = tip_pts[:, 2] - req_pts
            worst = int(np.argmin(clearances))
            if float(clearances[worst]) < 0.0:
                return SafetyViolation(
                    "tip_table_clearance", float(tip_pts[worst, 2]), float(req_pts[worst])
                )
        else:
            min_tip_z = float(np.min(tip_pts[:, 2]))
            req_tip_z = self.table_z_m + margin
            if min_tip_z < req_tip_z:
                return SafetyViolation("tip_table_clearance", min_tip_z, req_tip_z)

        return None

    def min_allowed_tip_z(
        self,
        xy: Sequence[float] | np.ndarray,
        *,
        allow_near_table_tip: bool = True,
    ) -> float:
        """Returns the hard minimum allowed commanded fingertip Z at base-frame XY."""
        margin = self.tip_table_margin_m if allow_near_table_tip else self.link_table_margin_m
        return self.table_z_m + effective_gravity_sag_z(xy, self.gravity_sag_z_m) + margin

    def check_path_safe(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        *,
        steps: int = 12,
        gripper_norm: float = 1.0,
    ) -> SafetyViolation | None:
        """Checks interpolated joint path against limits, mount plane, and table floor."""
        for alpha in np.linspace(0.0, 1.0, max(2, steps)):
            q = (1.0 - alpha) * q_start + alpha * q_goal
            viol = self.check_joints_safe(q, gripper_norm=gripper_norm)
            if viol is not None:
                return viol
        return None

    def solve_se3_ik(
        self,
        pos_base: Sequence[float] | np.ndarray,
        rot_base_tcp: np.ndarray,
        *,
        q_seed: Sequence[float] | np.ndarray | None = None,
        q_posture: Sequence[float] | np.ndarray | None = None,
        site: str = "pad_tcp",
        max_iters: int = 120,
        pos_tol_m: float = 0.002,
        ori_tol_rad: float = 0.025,
        damping: float = 2.5e-3,
        enforce_safety: bool = True,
        only_given_seed: bool = False,
    ) -> np.ndarray:
        """Solves 7-DoF SE(3) IK for `pad_tcp` or `tip_tcp` with nullspace posture & safety."""
        site_id = self.pad_site_id if site == "pad_tcp" else self.tip_site_id
        target_pos = np.asarray(pos_base, dtype=np.float64)[:3]
        target_rot = np.asarray(rot_base_tcp, dtype=np.float64).reshape(3, 3)

        j1_aim = float(np.arctan2(-target_pos[0], max(1e-4, abs(target_pos[1])) if target_pos[1] >= 0 else target_pos[1]))
        seeds = []
        if q_seed is not None:
            seeds.append(np.asarray(q_seed, dtype=np.float64)[:7])
        if not only_given_seed:
            if q_posture is not None:
                seeds.append(np.asarray(q_posture, dtype=np.float64)[:7])
            for j5_s in (0.0, -1.2, 1.2):
                seeds.append(np.array([np.clip(j1_aim, self.q_min[0], self.q_max[0]), 0.45, 0.0, -1.65, j5_s, -0.5, 0.0], dtype=np.float64))
            seeds.append(np.array([-1.25, -0.45, 0.0, -2.10, 0.0, -0.45, 0.0], dtype=np.float64))
            seeds.append(np.array([0.0, 0.4, 0.0, -1.6, 0.0, -0.6, 0.0], dtype=np.float64))

        q_nom = seeds[0].copy() if q_posture is None else np.asarray(q_posture, dtype=np.float64)[:7]
        best_q = None
        best_cost = float("inf")
        eye6 = np.eye(6, dtype=np.float64)

        for seed in seeds:
            q = np.clip(seed.copy(), self.q_min, self.q_max)
            for _ in range(max_iters):
                self._set_q(q)
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)

                p_cur = self.data.site_xpos[site_id]
                r_cur = self.data.site_xmat[site_id].reshape(3, 3)
                e_pos = target_pos - p_cur
                e_rot = Rotation.from_matrix(target_rot @ r_cur.T).as_rotvec()
                pos_err = float(np.linalg.norm(e_pos))
                ori_err = float(np.linalg.norm(e_rot))

                if pos_err <= 0.0005 and ori_err <= 0.008:
                    if not enforce_safety or self.check_joints_safe(q) is None:
                        return q

                mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, site_id)
                j_arm = np.vstack((self._jacp[:, self.arm_dof_adr], 0.35 * self._jacr[:, self.arm_dof_adr]))
                err6 = np.concatenate((e_pos, 0.35 * e_rot))
                j_pinv = j_arm.T @ np.linalg.inv(j_arm @ j_arm.T + damping * eye6)
                null_proj = np.eye(7) - j_pinv @ j_arm
                dq_null = 0.03 * (q_nom - q)
                step = j_pinv @ err6 + null_proj @ dq_null
                step = np.clip(step, -0.15, 0.15)
                q = np.clip(q + step, self.q_min, self.q_max)

            self._set_q(q)
            mujoco.mj_kinematics(self.model, self.data)
            p_cur = self.data.site_xpos[site_id]
            r_cur = self.data.site_xmat[site_id].reshape(3, 3)
            pos_err = float(np.linalg.norm(target_pos - p_cur))
            ori_err = float(np.linalg.norm(Rotation.from_matrix(target_rot @ r_cur.T).as_rotvec()))
            if pos_err <= pos_tol_m and ori_err <= ori_tol_rad:
                if enforce_safety and self.check_joints_safe(q) is not None:
                    continue
                dist_cost = float(np.linalg.norm(q - (seeds[0] if q_seed is not None else q_nom)))
                total = pos_err * 100.0 + ori_err * 10.0 + 0.05 * dist_cost
                if total < best_cost:
                    best_cost = total
                    best_q = q.copy()

        if best_q is None:
            raise ValueError(
                f"LiteArm SE(3) IK failed for pos={np.round(target_pos, 4).tolist()} "
                f"(safety={enforce_safety})"
            )
        return best_q

    def build_robot_mask(
        self,
        q_arm: Sequence[float] | np.ndarray,
        gripper_norm: float,
        k_mat: np.ndarray,
        t_cam_base_fn,
        img_w: int,
        img_h: int,
        radius_pad_m: float = 0.032,
    ) -> np.ndarray:
        """Projects robot links & fingers into calibrated camera image for self-masking.

        Uses a dedicated lock-protected `MjData` buffer so background perception threads
        can generate masks concurrently while the main thread runs IK/safety checks.
        """
        q_arr = np.asarray(q_arm, dtype=np.float64)[:7]
        slide = float(np.clip(gripper_norm, 0.0, 1.0)) * 0.0425

        pts = []
        radii = []
        with self._mask_lock:
            mdata = self._mask_data
            mdata.qpos[:] = self.model.qpos0
            mdata.qpos[self.arm_qpos_adr] = q_arr
            mdata.qpos[self.grip_r_adr] = slide
            mdata.qpos[self.grip_l_adr] = slide
            mujoco.mj_kinematics(self.model, mdata)

            # Project actual physical arm links & gripper base (skip empty-air virtual TCP frames
            # and slider bodies, which are projected accurately as two slim fingers below).
            skip_names = {"tcp_link", "grasp_tcp", "gripper_slider_link1", "gripper_slider_link2"}
            for b_id in self.arm_body_ids:
                bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
                if bname in skip_names:
                    continue
                p_w = mdata.xpos[b_id].copy()
                par_id = int(self.model.body_parentid[b_id])
                if bname == "camera_link":
                    rad = 0.022 + radius_pad_m
                elif bname == "gripper_base":
                    rad = 0.044 + radius_pad_m
                else:
                    rad = 0.042 + radius_pad_m
                pts.append(p_w)
                radii.append(rad)
                if par_id > 0:
                    par_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, par_id) or ""
                    if par_name not in skip_names:
                        p_par = mdata.xpos[par_id].copy()
                        for alpha in (0.25, 0.5, 0.75):
                            pts.append((1.0 - alpha) * p_par + alpha * p_w)
                            radii.append(rad)

            # Project the two actual slim gripper fingers along ee_link +Z at y = +/-(slide + 0.008)
            # instead of drawing a huge solid ball over the empty space between open jaws.
            r_ee = mdata.xmat[self.ee_body_id].reshape(3, 3).copy()
            p_ee = mdata.xpos[self.ee_body_id].copy()
            finger_y = slide + 0.008
            finger_rad = 0.014 + radius_pad_m
            for sgn in (-1.0, 1.0):
                for z_f in (0.078, 0.105, 0.132, 0.156, TIP_TCP_OFFSET_Z_M):
                    pts.append(p_ee + r_ee @ np.array([0.0, sgn * finger_y, z_f], dtype=np.float64))
                    radii.append(finger_rad)

        pts_arr = np.asarray(pts, dtype=np.float64)
        uv = t_cam_base_fn(pts_arr)  # Base->pixel projection with calibration scale
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        fx = float(k_mat[0, 0])
        for (u, v), pt, rad in zip(uv, pts_arr, radii):
            # Approximate depth from nominal 0.7m height above base
            z_approx = max(0.25, 0.69 - float(pt[2]))
            r_px = max(8, int(np.ceil(fx * rad / z_approx)))
            ui, vi = int(round(float(u))), int(round(float(v)))
            if -r_px <= ui < img_w + r_px and -r_px <= vi < img_h + r_px:
                cv2.circle(mask, (ui, vi), r_px, 255, thickness=-1)
        return mask > 0
