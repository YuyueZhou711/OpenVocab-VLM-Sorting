"""7-DOF FK/IK solver and camera self-occlusion mask for LiteArm SE + LiteGrip."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


class LiteArmIk:
    """Damped least-squares Jacobian IK/FK solver matched to LiteArm SE + LiteGrip MJCF."""

    def __init__(
        self,
        model: mujoco.MjModel,
        prefix: str = "litearm_",
        site_name: str = "grasp_tcp",
    ) -> None:
        self.model = model
        self.kin = mujoco.MjData(model)
        self.prefix = prefix

        joint_names = [f"{prefix}joint{i}" for i in range(1, 8)]
        self.arm_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
        if any(j < 0 for j in self.arm_jids):
            raise ValueError(f"Missing LiteArm joints in model: {joint_names}")

        self.arm_qpos = model.jnt_qposadr[self.arm_jids].copy()
        self.arm_dofs = model.jnt_dofadr[self.arm_jids].copy()
        self.limits = model.jnt_range[self.arm_jids].copy()

        self.grip_r_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}gripper")
        self.grip_l_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}gripper_left")
        self.grip_r_qpos = int(model.jnt_qposadr[self.grip_r_jid]) if self.grip_r_jid >= 0 else -1
        self.grip_l_qpos = int(model.jnt_qposadr[self.grip_l_jid]) if self.grip_l_jid >= 0 else -1

        full_site = f"{prefix}{site_name}" if not site_name.startswith(prefix) else site_name
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, full_site)
        if self.site_id < 0:
            raise ValueError(f"Unknown EEF site: {full_site!r}")

        self.arm_body_ids = [
            b for b in range(1, model.nbody)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(prefix)
        ]

        self.jac_pos = np.zeros((3, model.nv), dtype=np.float64)
        self.jac_rot = np.zeros((3, model.nv), dtype=np.float64)

    def _set_kin_q(self, q_arm: Sequence[float] | np.ndarray, gripper_open_m: float = 0.0425) -> None:
        self.kin.qpos[:] = self.model.qpos0
        self.kin.qpos[self.arm_qpos] = np.clip(
            np.asarray(q_arm, dtype=np.float64)[:7],
            self.limits[:, 0],
            self.limits[:, 1],
        )
        if self.grip_r_qpos >= 0:
            self.kin.qpos[self.grip_r_qpos] = float(gripper_open_m)
        if self.grip_l_qpos >= 0:
            self.kin.qpos[self.grip_l_qpos] = float(gripper_open_m)

    def fk(self, q_arm: Sequence[float] | np.ndarray) -> np.ndarray:
        """Returns 4x4 T_world_grasp_tcp for a 7-DOF LiteArm joint configuration."""
        self._set_kin_q(q_arm)
        mujoco.mj_kinematics(self.model, self.kin)
        t_mat = np.eye(4, dtype=np.float64)
        t_mat[:3, :3] = self.kin.site_xmat[self.site_id].reshape(3, 3)
        t_mat[:3, 3] = self.kin.site_xpos[self.site_id]
        return t_mat

    @staticmethod
    def make_topdown_target_rotmat(
        yaw_rad: float = 0.0,
        pitch_deg: float = 90.0,
    ) -> np.ndarray:
        """Returns 3x3 target rotation for grasp_tcp (+X approach down, +Y finger closing axis)."""
        yaw_deg = float(np.rad2deg(yaw_rad))
        return Rotation.from_euler("ZYX", [yaw_deg, float(pitch_deg), 0.0], degrees=True).as_matrix()

    def solve(
        self,
        xyz: Sequence[float] | np.ndarray,
        yaw_rad: float = 0.0,
        pitch_deg: float = 90.0,
        q_seed: Sequence[float] | np.ndarray | None = None,
        max_iters: int = 80,
        pos_tol_m: float = 0.001,
        ori_tol_rad: float = 0.015,
        damping: float = 2e-4,
    ) -> np.ndarray:
        """Solves 7-DOF IK for grasp_tcp via damped least squares with joint limits."""
        target_pos = np.asarray(xyz, dtype=np.float64)[:3]
        target_mat = self.make_topdown_target_rotmat(yaw_rad=yaw_rad, pitch_deg=pitch_deg)
        if q_seed is None:
            q = np.array([-1.204, -0.6622, 0.2572, -2.957, 2.2126, 0.437, 0.651], dtype=np.float64)
        else:
            q = np.asarray(q_seed, dtype=np.float64)[:7].copy()
        q = np.clip(q, self.limits[:, 0], self.limits[:, 1])

        best_q = q.copy()
        best_cost = float("inf")
        eye6 = np.eye(6, dtype=np.float64)

        for _ in range(max_iters):
            self._set_kin_q(q)
            mujoco.mj_kinematics(self.model, self.kin)
            mujoco.mj_comPos(self.model, self.kin)

            p_cur = self.kin.site_xpos[self.site_id]
            r_cur = self.kin.site_xmat[self.site_id].reshape(3, 3)
            e_pos = target_pos - p_cur
            e_rot = Rotation.from_matrix(target_mat @ r_cur.T).as_rotvec()

            pos_err = float(np.linalg.norm(e_pos))
            ori_err = float(np.linalg.norm(e_rot))
            cost = pos_err + 0.1 * ori_err
            if cost < best_cost:
                best_cost = cost
                best_q = q.copy()

            if pos_err <= 0.0003 and ori_err <= 0.005:
                return q

            mujoco.mj_jacSite(self.model, self.kin, self.jac_pos, self.jac_rot, self.site_id)
            j_arm = np.vstack((self.jac_pos[:, self.arm_dofs], 0.18 * self.jac_rot[:, self.arm_dofs]))
            err6 = np.concatenate((e_pos, 0.18 * e_rot))
            step = j_arm.T @ np.linalg.solve(j_arm @ j_arm.T + damping * eye6, err6)
            step = np.clip(step, -0.12, 0.12)
            q = np.clip(q + step, self.limits[:, 0], self.limits[:, 1])

        # Verify best achieved pose
        self._set_kin_q(best_q)
        mujoco.mj_kinematics(self.model, self.kin)
        pos_err = float(np.linalg.norm(target_pos - self.kin.site_xpos[self.site_id]))
        r_best = self.kin.site_xmat[self.site_id].reshape(3, 3)
        ori_err = float(np.linalg.norm(Rotation.from_matrix(target_mat @ r_best.T).as_rotvec()))
        if pos_err > pos_tol_m or ori_err > ori_tol_rad:
            raise ValueError(
                f"LiteArm IK residual too large for {target_pos.tolist()}: "
                f"pos_err={pos_err*1000:.2f} mm, ori_err={np.rad2deg(ori_err):.2f} deg"
            )
        return best_q

    def build_robot_mask_from_fk(
        self,
        q_arm: Sequence[float] | np.ndarray,
        gripper_open_m: float,
        k_mat: np.ndarray,
        t_world_cam: np.ndarray,
        img_w: int,
        img_h: int,
        radius_pad_m: float = 0.030,
    ) -> np.ndarray:
        """Projects 7-DOF LiteArm + LiteGrip link spheres into overhead camera image."""
        self._set_kin_q(q_arm, gripper_open_m=gripper_open_m)
        mujoco.mj_kinematics(self.model, self.kin)

        t_cam_world = np.linalg.inv(t_world_cam)
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
        cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])

        for b_id in self.arm_body_ids:
            p_w = self.kin.xpos[b_id].copy()
            par_id = int(self.model.body_parentid[b_id])
            pts = [p_w]
            if par_id > 0 and par_id in self.arm_body_ids:
                p_par = self.kin.xpos[par_id].copy()
                for alpha in (0.25, 0.5, 0.75):
                    pts.append((1.0 - alpha) * p_par + alpha * p_w)

            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
            if "gripper" in bname or "ee_link" in bname or "tcp" in bname:
                rad = 0.055 + radius_pad_m
            else:
                rad = 0.048 + radius_pad_m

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
