"""Closed-loop multi-item detect, flip, re-inspect, sort, and exception-handling controller for LiteArm."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from typing import Any, Callable, Optional

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from conveyor_sorting.control.litearm_ik import LiteArmIk
from conveyor_sorting.perception.graspgen_client import (
    DEFAULT_GRASPGEN_SERVER_URL,
    GraspGenRemoteClient,
    LiteGripGraspCandidate,
)
from conveyor_sorting.perception.multi_item_perception import DetectedItem, LabelTemplateMatcher, detect_items_on_belt
from conveyor_sorting.simulation.multi_item_scene import load_scene_items_config
from conveyor_sorting.perception.rgb import camera_intrinsics, camera_world_pose_opencv
from conveyor_sorting.simulation.scene_builder import SceneConfig


def _minimum_jerk(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def _wrap_half_pi(yaw_rad: float) -> float:
    y = float(np.arctan2(np.sin(yaw_rad), np.cos(yaw_rad)))
    if abs(y) > np.pi * 0.5:
        y = float(np.arctan2(np.sin(y + np.pi), np.cos(y + np.pi)))
    return y


@dataclass
class ItemOutcomeRecord:
    item_key: str
    init_xy: tuple[float, float]
    route: str  # "direct_sort" | "flipped_and_sorted" | "exception"
    initial_label_id: str | None
    final_label_id: str | None
    category: str | None
    target_zone: str | None
    flipped_attempted: bool
    flip_succeeded: bool
    placed_in_zone: bool
    exception_reason: str = ""
    final_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class MultiItemEpisodeResult:
    total_detected: int
    sorted_count: int
    direct_sorted_count: int
    flipped_sorted_count: int
    exception_count: int
    sim_duration_s: float
    success: bool
    records: list[ItemOutcomeRecord] = field(default_factory=list)
    exceptions: list[dict[str, Any]] = field(default_factory=list)


class MultiItemSortingController:
    """Perception-driven 7-DOF controller with Label detection, 180-deg flip, re-inspection, and exception branch."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cfg: SceneConfig,
        cfg_data: dict[str, Any] | None = None,
        label_to_category: dict[str, str] | None = None,
        category_to_zone: dict[str, str] | None = None,
        ik: LiteArmIk | None = None,
        realtime_perception: bool = False,
        use_graspgen: bool = False,
        graspgen_url: str | None = None,
        graspgen_client: GraspGenRemoteClient | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.cfg = cfg
        self.cfg_data = load_scene_items_config() if cfg_data is None else cfg_data
        self.label_to_category = dict(self.cfg_data["label_to_category"] if label_to_category is None else label_to_category)
        self.category_to_zone = dict(self.cfg_data["category_to_zone"] if category_to_zone is None else category_to_zone)

        self.prefix = "litearm_"
        self.ik = ik if ik is not None else LiteArmIk(model, prefix=self.prefix, site_name="litearm_grasp_tcp")
        self.dt = float(model.opt.timestep)

        # Joint & actuator handles
        self.arm_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.prefix}joint{i}") for i in range(1, 8)]
        self.arm_qpos = model.jnt_qposadr[self.arm_jids].copy()
        self.arm_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{self.prefix}joint{i}") for i in range(1, 8)]
        self.grip_r_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.prefix}gripper")])
        self.grip_l_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.prefix}gripper_left")])
        self.grip_act = int(model.jnt_act_id if hasattr(model, "jnt_act_id") else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{self.prefix}gripper"))
        model.actuator_forcerange[self.grip_act] = [-20.0, 20.0]

        belt_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "conveyor_belt_slide")
        self.belt_qadr = int(model.jnt_qposadr[belt_jid])
        self.belt_dof = int(model.jnt_dofadr[belt_jid])
        self.belt_act = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_conveyor_belt"))

        # Camera & matcher
        self.over_w, self.over_h = 1280, 960
        self.over_cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_camera"))
        self.over_k = camera_intrinsics(model, self.over_cam_id, self.over_w, self.over_h)
        self.over_renderer = mujoco.Renderer(model, height=self.over_h, width=self.over_w)
        self.matcher = LabelTemplateMatcher(self.cfg_data)
        self.graspgen_client: GraspGenRemoteClient | None = (
            graspgen_client
            if graspgen_client is not None
            else (
                GraspGenRemoteClient(graspgen_url or DEFAULT_GRASPGEN_SERVER_URL)
                if (use_graspgen or graspgen_url)
                else None
            )
        )
        self.over_depth_renderer: mujoco.Renderer | None = None
        if self.graspgen_client is not None:
            self.over_depth_renderer = mujoco.Renderer(model, height=self.over_h, width=self.over_w)
            self.over_depth_renderer.enable_depth_rendering()
        self.graspgen_logs: list[dict[str, Any]] = []

        # Gripper parameters
        self.finger_open = 0.0425
        self.grasp_open = 0.012
        self.min_held_opening = 0.014
        self.max_held_opening = 0.039

        # Park pose clear of conveyor belt overhead view
        self.q_park = self.ik.solve([0.16, -0.025, 0.21], yaw_rad=0.0, pitch_deg=90.0)
        self.q_cmd_prev = self.q_park.copy()

        # Online camera-based belt motion state
        self.belt_vy_est: float = 0.0
        self.last_obs_time: float = 0.0
        self.last_action_time: float = 0.0
        self.realtime_perception: bool = bool(realtime_perception)
        self.is_inferring: bool = False
        self.current_phase: str = "init"
        self.perception_call_logs: list[dict[str, Any]] = []
        self._perception_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1) if self.realtime_perception else None
        )

        # Sorting zone centers & slot offsets
        self.zone_centers: dict[str, tuple[float, float]] = {}
        for z in cfg.sorting_zones:
            self.zone_centers[z.name] = (float(z.center_xy[0]), float(z.center_xy[1]))
        self.zone_counts: dict[str, int] = {zname: 0 for zname in self.zone_centers}
        self.zone_slot_offsets = [(0.0, 0.028), (0.0, -0.028), (0.0, 0.0), (0.0, 0.018), (0.0, -0.018)]

    def _step_sim(
        self,
        q_arm: np.ndarray,
        finger_target: float,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> None:
        self.data.ctrl[self.arm_act] = q_arm
        self.data.ctrl[self.grip_act] = float(np.clip(finger_target, 0.0, self.finger_open))
        self.data.qpos[self.belt_qadr] = 0.0
        self.data.qvel[self.belt_dof] = self.cfg.belt_speed_y
        self.data.ctrl[self.belt_act] = self.cfg.belt_speed_y
        mujoco.mj_step(self.model, self.data)
        self.q_cmd_prev = q_arm.copy()
        if frame_cb is not None:
            frame_cb(self.data)

    def _move_joint(
        self,
        q_goal: np.ndarray,
        duration_s: float,
        finger_target: float,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
        check_grasp: bool = False,
    ) -> bool:
        q_start = self.q_cmd_prev.copy()
        steps = max(1, int(round(duration_s / self.dt)))
        for s in range(1, steps + 1):
            u = _minimum_jerk(s / steps)
            self._step_sim((1.0 - u) * q_start + u * q_goal, finger_target, frame_cb=frame_cb)
            if check_grasp and (s % 10 == 0 or s == steps):
                held, _ = self._check_held_grasp()
                if not held:
                    return False
        return True

    def _move_pad_tracking_belt(
        self,
        x_m: float,
        y_ref: float,
        t_ref: float,
        z_start: float,
        z_end: float,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        duration_s: float,
        finger_target: float,
        lead_s: float = 0.030,
        ik_stride_steps: int = 5,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> None:
        """Executes Cartesian Z trajectory while dynamically tracking moving-belt Y displacement via IK."""
        steps = max(1, int(round(duration_s / self.dt)))
        q_seg_start = self.q_cmd_prev.copy()
        q_seg_goal = self.q_cmd_prev.copy()
        q_seed = self.q_cmd_prev.copy()
        seg_len = ik_stride_steps
        seg_step = 0

        for s in range(1, steps + 1):
            if (s - 1) % ik_stride_steps == 0:
                s_end = min(steps, s + ik_stride_steps - 1)
                seg_len = max(1, s_end - s + 1)
                seg_step = 0
                q_seg_start = self.q_cmd_prev.copy()
                u_end = _minimum_jerk(s_end / steps)
                z_cmd = (1.0 - u_end) * z_start + u_end * z_end
                t_pred = float(self.data.time) + (seg_len * self.dt) + lead_s
                y_cmd = float(y_ref + self.belt_vy_est * (t_pred - t_ref))
                try:
                    q_seg_goal = self._solve_pad_6d(
                        [x_m, y_cmd, z_cmd],
                        yaw_deg,
                        pitch_deg,
                        roll_deg,
                        q_seed=q_seed,
                        allow_branch_jump=False,
                    )
                    q_seed = q_seg_goal
                except ValueError:
                    try:
                        q_alt = self._solve_pad_6d(
                            [x_m, y_cmd, z_cmd],
                            yaw_deg,
                            pitch_deg,
                            roll_deg,
                            q_seed=q_seed,
                            allow_branch_jump=True,
                        )
                        if float(np.linalg.norm(q_alt - q_seed)) < 0.75:
                            q_seg_goal = q_alt
                            q_seed = q_alt
                    except ValueError:
                        pass

            seg_step += 1
            alpha = seg_step / seg_len
            q_cmd = (1.0 - alpha) * q_seg_start + alpha * q_seg_goal
            self._step_sim(q_cmd, finger_target, frame_cb=frame_cb)

    def _ramp_gripper_tracking_belt(
        self,
        x_m: float,
        y_ref: float,
        t_ref: float,
        z_pad: float,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        finger_start: float,
        finger_end: float,
        duration_s: float,
        settle_s: float = 0.04,
        lead_s: float = 0.025,
        ik_stride_steps: int = 5,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> float:
        """Ramps gripper opening while keeping TCP centered over moving-belt Y target; returns final tracked Y."""
        steps = max(1, int(round(duration_s / self.dt)))
        s_steps = max(0, int(round(settle_s / self.dt)))
        total = steps + s_steps
        q_seg_start = self.q_cmd_prev.copy()
        q_seg_goal = self.q_cmd_prev.copy()
        q_seed = self.q_cmd_prev.copy()
        seg_len = ik_stride_steps
        seg_step = 0
        y_last = float(y_ref + self.belt_vy_est * (float(self.data.time) - t_ref))

        for s in range(1, total + 1):
            if s <= steps:
                f_cmd = (1.0 - _minimum_jerk(s / steps)) * finger_start + _minimum_jerk(s / steps) * finger_end
            else:
                f_cmd = finger_end

            if (s - 1) % ik_stride_steps == 0:
                s_end = min(total, s + ik_stride_steps - 1)
                seg_len = max(1, s_end - s + 1)
                seg_step = 0
                q_seg_start = self.q_cmd_prev.copy()
                t_pred = float(self.data.time) + (seg_len * self.dt) + lead_s
                y_last = float(y_ref + self.belt_vy_est * (t_pred - t_ref))
                try:
                    q_seg_goal = self._solve_pad_6d(
                        [x_m, y_last, z_pad],
                        yaw_deg,
                        pitch_deg,
                        roll_deg,
                        q_seed=q_seed,
                        allow_branch_jump=False,
                    )
                    q_seed = q_seg_goal
                except ValueError:
                    pass

            seg_step += 1
            alpha = seg_step / seg_len
            q_cmd = (1.0 - alpha) * q_seg_start + alpha * q_seg_goal
            self._step_sim(q_cmd, f_cmd, frame_cb=frame_cb)
        return float(y_ref + self.belt_vy_est * (float(self.data.time) - t_ref))

    def _execute_planned_transit(
        self,
        wp_qs: list[np.ndarray],
        duration_s: float,
        finger_target: float,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> bool:
        """Executes a pre-planned Cartesian waypoint sequence with continuous grasp monitoring."""
        seg_dur = max(self.dt, duration_s / max(1, len(wp_qs)))
        for q_wp in wp_qs:
            if not self._move_joint(q_wp, seg_dur, finger_target, frame_cb=frame_cb, check_grasp=True):
                return False
        return True

    def _ramp_gripper(
        self,
        finger_start: float,
        finger_end: float,
        duration_s: float,
        settle_s: float = 0.04,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> None:
        q_hold = self.q_cmd_prev.copy()
        steps = max(1, int(round(duration_s / self.dt)))
        for s in range(1, steps + 1):
            u = _minimum_jerk(s / steps)
            self._step_sim(q_hold, (1.0 - u) * finger_start + u * finger_end, frame_cb=frame_cb)
        s_steps = max(0, int(round(settle_s / self.dt)))
        for _ in range(s_steps):
            self._step_sim(q_hold, finger_end, frame_cb=frame_cb)

    def _solve_pad_rot_6d(
        self,
        pad_xyz: SequenceLike,
        rot_mat: np.ndarray,
        q_seed: np.ndarray | None = None,
        allow_branch_jump: bool = True,
    ) -> np.ndarray:
        """Solves 7-DOF IK targeting finger-pad midpoint `pad_xyz` at exact 3x3 rotation `rot_mat`."""
        rot_mat = np.asarray(rot_mat, dtype=np.float64).reshape(3, 3)
        target_tcp = np.asarray(pad_xyz, dtype=np.float64)[:3] - rot_mat @ np.array([0.0302, 0.0, 0.0])
        primary_seed = self.q_cmd_prev if q_seed is None else np.asarray(q_seed, dtype=np.float64)
        seed_list = [primary_seed]
        if allow_branch_jump:
            seed_list.extend([
                np.array([-1.204, -0.6622, 0.2572, -2.957, 2.2126, 0.437, 0.651], dtype=np.float64),
                np.array([-0.3, -0.5, 0.2, -2.2, 1.6, 0.0, 1.2], dtype=np.float64),
                np.array([0.3, -0.6, -0.2, -2.0, -1.2, 0.5, -0.8], dtype=np.float64),
            ])

        best_q = primary_seed.copy()
        best_cost = float("inf")
        best_pe = float("inf")
        eye6 = np.eye(6, dtype=np.float64)

        for idx_s, s_raw in enumerate(seed_list):
            q = np.clip(s_raw.copy(), self.ik.limits[:, 0], self.ik.limits[:, 1])
            for _ in range(170):
                self.ik._set_kin_q(q)
                mujoco.mj_kinematics(self.model, self.ik.kin)
                mujoco.mj_comPos(self.model, self.ik.kin)
                p_cur = self.ik.kin.site_xpos[self.ik.site_id]
                r_cur = self.ik.kin.site_xmat[self.ik.site_id].reshape(3, 3)
                e_pos = target_tcp - p_cur
                e_rot = Rotation.from_matrix(rot_mat @ r_cur.T).as_rotvec()
                pe, oe = float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))
                cost = pe + 0.15 * oe
                if cost < best_cost:
                    best_cost, best_q, best_pe = cost, q.copy(), pe
                if pe < 4e-4 and oe < 8e-3:
                    return q
                mujoco.mj_jacSite(self.model, self.ik.kin, self.ik.jac_pos, self.ik.jac_rot, self.ik.site_id)
                j = np.vstack((self.ik.jac_pos[:, self.ik.arm_dofs], 0.20 * self.ik.jac_rot[:, self.ik.arm_dofs]))
                step = j.T @ np.linalg.solve(j @ j.T + 2e-4 * eye6, np.concatenate((e_pos, 0.20 * e_rot)))
                q = np.clip(q + np.clip(step, -0.12, 0.12), self.ik.limits[:, 0], self.ik.limits[:, 1])
            if idx_s == 0 and best_pe < 0.002:
                return best_q

        if best_pe > 0.004:
            raise ValueError(f"6D pad rot IK failed at {pad_xyz}: err={best_pe*1000:.2f} mm")
        return best_q

    def _solve_pad_6d(
        self,
        pad_xyz: SequenceLike,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        q_seed: np.ndarray | None = None,
        allow_branch_jump: bool = True,
    ) -> np.ndarray:
        """Solves 7-DOF IK targeting finger-pad midpoint `pad_xyz` at ZYX Euler (yaw, pitch, roll)."""
        rot_mat = Rotation.from_euler("ZYX", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix()
        return self._solve_pad_rot_6d(pad_xyz, rot_mat, q_seed=q_seed, allow_branch_jump=allow_branch_jump)

    def _move_pad_rot_tracking_belt(
        self,
        p_start_ref: np.ndarray,
        p_end_ref: np.ndarray,
        t_ref: float,
        rot_mat: np.ndarray,
        duration_s: float,
        finger_target: float,
        lead_s: float = 0.030,
        ik_stride_steps: int = 5,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> None:
        """Executes 6-DoF Cartesian descent along a GraspGen approach while tracking belt Y velocity."""
        steps = max(1, int(round(duration_s / self.dt)))
        q_seg_start = self.q_cmd_prev.copy()
        q_seg_goal = self.q_cmd_prev.copy()
        q_seed = self.q_cmd_prev.copy()
        seg_len = ik_stride_steps
        seg_step = 0
        p0 = np.asarray(p_start_ref, dtype=np.float64)[:3]
        p1 = np.asarray(p_end_ref, dtype=np.float64)[:3]

        for s in range(1, steps + 1):
            if (s - 1) % ik_stride_steps == 0:
                s_end = min(steps, s + ik_stride_steps - 1)
                seg_len = max(1, s_end - s + 1)
                seg_step = 0
                q_seg_start = self.q_cmd_prev.copy()
                u_end = _minimum_jerk(s_end / steps)
                p_cmd = (1.0 - u_end) * p0 + u_end * p1
                t_pred = float(self.data.time) + (seg_len * self.dt) + lead_s
                p_cmd = p_cmd.copy()
                p_cmd[1] = float(p_cmd[1] + self.belt_vy_est * (t_pred - t_ref))
                try:
                    q_seg_goal = self._solve_pad_rot_6d(p_cmd, rot_mat, q_seed=q_seed, allow_branch_jump=False)
                    q_seed = q_seg_goal
                except ValueError:
                    pass
            seg_step += 1
            alpha = seg_step / seg_len
            self._step_sim((1.0 - alpha) * q_seg_start + alpha * q_seg_goal, finger_target, frame_cb=frame_cb)

    def _ramp_gripper_rot_tracking_belt(
        self,
        p_pick_ref: np.ndarray,
        t_ref: float,
        rot_mat: np.ndarray,
        finger_start: float,
        finger_end: float,
        duration_s: float,
        settle_s: float = 0.04,
        lead_s: float = 0.025,
        ik_stride_steps: int = 5,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> float:
        """Closes gripper at 6-DoF GraspGen pose while tracking belt Y velocity; returns final Y."""
        steps = max(1, int(round(duration_s / self.dt)))
        s_steps = max(0, int(round(settle_s / self.dt)))
        total = steps + s_steps
        q_seg_start = self.q_cmd_prev.copy()
        q_seg_goal = self.q_cmd_prev.copy()
        q_seed = self.q_cmd_prev.copy()
        seg_len = ik_stride_steps
        seg_step = 0
        p_base = np.asarray(p_pick_ref, dtype=np.float64)[:3]

        for s in range(1, total + 1):
            if s <= steps:
                u = _minimum_jerk(s / steps)
                f_cmd = (1.0 - u) * finger_start + u * finger_end
            else:
                f_cmd = finger_end
            if (s - 1) % ik_stride_steps == 0:
                s_end = min(total, s + ik_stride_steps - 1)
                seg_len = max(1, s_end - s + 1)
                seg_step = 0
                q_seg_start = self.q_cmd_prev.copy()
                t_pred = float(self.data.time) + (seg_len * self.dt) + lead_s
                p_cmd = np.array(
                    [p_base[0], float(p_base[1] + self.belt_vy_est * (t_pred - t_ref)), p_base[2]],
                    dtype=np.float64,
                )
                try:
                    q_seg_goal = self._solve_pad_rot_6d(p_cmd, rot_mat, q_seed=q_seed, allow_branch_jump=False)
                    q_seed = q_seg_goal
                except ValueError:
                    pass
            seg_step += 1
            alpha = seg_step / seg_len
            self._step_sim((1.0 - alpha) * q_seg_start + alpha * q_seg_goal, f_cmd, frame_cb=frame_cb)
        return float(p_base[1] + self.belt_vy_est * (float(self.data.time) - t_ref))

    def _select_graspgen_plan(
        self,
        det: DetectedItem,
        *,
        z_lift: float,
        y_offset: float = 0.0,
        hover_retreat_m: float = 0.085,
    ) -> tuple[LiteGripGraspCandidate, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Selects the highest-ranked IK-feasible 6-DoF GraspGen pose for LiteGrip."""
        if not det.grasp_candidates:
            return None
        belt_z = float(self.cfg.conveyor_top_z)
        min_hover_z = belt_z + (0.128 if det.is_tall_cylinder else 0.095)

        for cand in det.grasp_candidates:
            p_pick = cand.pad_pos_ref.copy()
            p_pick[1] += float(y_offset)
            p_hover = p_pick - float(hover_retreat_m) * cand.approach_vec_ref
            if p_hover[2] < max(p_pick[2] + 0.070, min_hover_z):
                p_hover[2] = max(p_pick[2] + 0.070, min_hover_z)

            best_twin = None
            best_dq = float("inf")
            for rot_mat in (cand.rot_ref_0, cand.rot_ref_1):
                try:
                    q_h = self._solve_pad_rot_6d(p_hover, rot_mat, q_seed=self.q_park, allow_branch_jump=False)
                    q_p = self._solve_pad_rot_6d(p_pick, rot_mat, q_seed=q_h, allow_branch_jump=False)
                    q_l = self._solve_pad_rot_6d(
                        np.array([p_pick[0], p_pick[1], float(z_lift)], dtype=np.float64),
                        rot_mat,
                        q_seed=q_p,
                        allow_branch_jump=False,
                    )
                    dq = float(np.linalg.norm(q_p - self.q_park))
                    if dq < best_dq:
                        best_dq = dq
                        # Horizontal yaw matching conveyor_gtcp top-down Euler convention
                        jaw_yaw_deg = float(np.rad2deg(np.arctan2(-rot_mat[0, 1], rot_mat[1, 1])))
                        best_twin = (cand, rot_mat, jaw_yaw_deg, p_hover, p_pick, q_h, q_p, q_l)
                except ValueError:
                    continue
            if best_twin is not None:
                return best_twin
        return None

    def _select_topdown_grasp_plan(
        self,
        x_m: float,
        y_m: float,
        z_hover: float,
        z_pick: float,
        z_lift: float,
        raw_vis_yaw_rad: float,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Prioritizes exact visual grasp yaw (and 180-deg symmetric jaw equivalent) on the current arm branch."""
        vis_deg = float(np.rad2deg(_wrap_half_pi(raw_vis_yaw_rad)))
        alt_180 = float((vis_deg + 180.0 + 180.0) % 360.0 - 180.0)
        # Order: exact visual yaw, 180-deg symmetric jaw equivalent, then mild fallbacks only if unreachable
        candidates = [vis_deg, alt_180]
        for off in (8.0, -8.0, 16.0, -16.0):
            candidates.append(vis_deg + off)
            candidates.append(alt_180 + off)

        best_plan = None
        best_dq = float("inf")
        for idx, cand_deg in enumerate(candidates):
            try:
                q_h = self._solve_pad_6d([x_m, y_m, z_hover], cand_deg, 90.0, 0.0, q_seed=self.q_park, allow_branch_jump=False)
                q_p = self._solve_pad_6d([x_m, y_m, z_pick], cand_deg, 90.0, 0.0, q_seed=q_h, allow_branch_jump=False)
                q_l = self._solve_pad_6d([x_m, y_m, z_lift], cand_deg, 90.0, 0.0, q_seed=q_p, allow_branch_jump=False)
                dq = float(np.linalg.norm(q_p - self.q_park))
                if idx < 2:
                    # Between exact vis_deg and 180-deg equivalent, pick smoother branch relative to park
                    if dq < best_dq:
                        best_dq = dq
                        best_plan = (cand_deg, q_h, q_p, q_l)
                elif best_plan is None:
                    return cand_deg, q_h, q_p, q_l
            except ValueError:
                continue
        if best_plan is not None:
            return best_plan

        # Last-resort fallback allowing branch search at exact visual yaw
        q_h = self._solve_pad_6d([x_m, y_m, z_hover], vis_deg, 90.0, 0.0, q_seed=self.q_park, allow_branch_jump=True)
        q_p = self._solve_pad_6d([x_m, y_m, z_pick], vis_deg, 90.0, 0.0, q_seed=q_h, allow_branch_jump=False)
        q_l = self._solve_pad_6d([x_m, y_m, z_lift], vis_deg, 90.0, 0.0, q_seed=q_p, allow_branch_jump=False)
        return vis_deg, q_h, q_p, q_l

    def _observe_belt(
        self,
        *,
        classify: bool = True,
        max_classify: int | None = None,
        classify_near_xy: tuple[float, float] | None = None,
        paused_items: list[tuple[float, float, float]] | None = None,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> list[DetectedItem]:
        """Captures an overhead RGB frame and runs SAM 3 detection/classification.

        When ``self.realtime_perception`` is True, SAM 3 inference executes on a worker
        thread while MuJoCo keeps stepping in real-time wall-clock sync (no simulation
        freeze), and ``self.last_obs_time`` records the exact frame-capture timestamp
        ``t_capture`` so downstream motion tracking compensates the real inference delay.
        """
        t_capture = float(self.data.time)
        self.over_renderer.update_scene(self.data, camera="overhead_camera")
        rgb = self.over_renderer.render().copy()
        depth_m: np.ndarray | None = None
        if self.over_depth_renderer is not None and classify:
            self.over_depth_renderer.update_scene(self.data, camera="overhead_camera")
            depth_m = self.over_depth_renderer.render().copy()
        t_wc = camera_world_pose_opencv(self.data, self.over_cam_id).copy()
        rmask = self.ik.build_robot_mask_from_fk(
            self.data.qpos[self.arm_qpos],
            float(self.data.qpos[self.grip_r_qadr]),
            self.over_k,
            t_wc,
            self.over_w,
            self.over_h,
            radius_pad_m=0.030,
        )
        belt_x = (self.cfg.conveyor_x - 0.080, self.cfg.conveyor_x + 0.080)
        belt_y = (-self.cfg.conveyor_half_len_y + 0.03, self.cfg.conveyor_half_len_y - 0.03)
        paused_snapshot = list(paused_items) if paused_items else []
        vy_snap = float(self.belt_vy_est)

        def _skip_paused(xm: float, ym: float) -> bool:
            for px, py, pt in paused_snapshot:
                py_pred = py + vy_snap * (t_capture - pt)
                if np.hypot(xm - px, ym - py_pred) < 0.068:
                    return True
            return False

        skip_fn = _skip_paused if paused_snapshot else None

        wall_t0 = time.perf_counter()
        if self.realtime_perception and self._perception_pool is not None:
            prev_phase = self.current_phase
            self.is_inferring = True
            self.current_phase = "sam3_stage1_stage2" if classify else "sam3_stage1_loc"
            fut = self._perception_pool.submit(
                detect_items_on_belt,
                rgb,
                self.over_k.copy(),
                t_wc,
                belt_x,
                belt_y,
                self.cfg.conveyor_top_z,
                self.matcher,
                rmask,
                600.0,
                classify,
                max_classify,
                classify_near_xy,
                skip_fn,
                depth_m,
                self.graspgen_client,
            )
            try:
                while not fut.done():
                    elapsed_wall = time.perf_counter() - wall_t0
                    t_target = t_capture + elapsed_wall
                    if float(self.data.time) + 0.5 * self.dt < t_target:
                        while float(self.data.time) + 0.5 * self.dt < t_target:
                            self._step_sim(self.q_cmd_prev, self.finger_open, frame_cb=frame_cb)
                            if fut.done():
                                break
                    else:
                        time.sleep(0.002)
                dets = fut.result()
                final_wall = time.perf_counter() - wall_t0
                t_target_final = t_capture + final_wall
                while float(self.data.time) + 0.5 * self.dt < t_target_final:
                    self._step_sim(self.q_cmd_prev, self.finger_open, frame_cb=frame_cb)
            finally:
                self.is_inferring = False
                self.current_phase = prev_phase
        else:
            dets = detect_items_on_belt(
                rgb,
                self.over_k,
                t_wc,
                belt_x,
                belt_y,
                self.cfg.conveyor_top_z,
                matcher=self.matcher,
                robot_mask=rmask,
                classify=classify,
                max_classify=max_classify,
                classify_near_xy=classify_near_xy,
                skip_classify_fn=skip_fn,
                depth_m=depth_m,
                graspgen_client=self.graspgen_client,
            )
            final_wall = time.perf_counter() - wall_t0

        self.last_obs_time = t_capture
        self.perception_call_logs.append(
            {
                "t_capture_s": round(t_capture, 3),
                "t_finish_s": round(float(self.data.time), 3),
                "sim_dt_s": round(float(self.data.time) - t_capture, 3),
                "wall_s": round(final_wall, 3),
                "classify": bool(classify),
                "num_dets": len(dets),
            }
        )
        return dets

    def _estimate_belt_vy_from_pair(
        self,
        dets_a: list[DetectedItem],
        t_a: float,
        dets_b: list[DetectedItem],
        t_b: float,
    ) -> float | None:
        """Estimates belt velocity vy (m/s) strictly from matched camera detections across two idle frames."""
        dt_obs = t_b - t_a
        if dt_obs < 0.08 or not dets_a or not dets_b:
            return None
        vy_samples: list[float] = []
        max_dy = 0.12 * dt_obs + 0.01
        for da in dets_a:
            cands = [
                db for db in dets_b
                if abs(db.x_m - da.x_m) < 0.016 and abs(db.y_m - da.y_m) <= max_dy
            ]
            if not cands:
                continue
            db_best = min(cands, key=lambda db: abs(db.x_m - da.x_m) + 0.25 * abs(db.y_m - da.y_m))
            vy_samples.append((db_best.y_m - da.y_m) / dt_obs)
        if not vy_samples:
            return None
        vy_med = float(np.median(vy_samples))
        return 0.0 if abs(vy_med) < 0.004 else vy_med

    def _choose_belt_reposition_y(
        self,
        y_slot: float,
        t_drop: float,
        other_dets: list[tuple[DetectedItem, float]],
        min_safe_y: float = -0.01,
    ) -> float:
        """Selects a collision-free Y placement coordinate on the moving belt with downstream room."""
        if y_slot >= min_safe_y and y_slot <= 0.20:
            return float(y_slot)
        preds = [d.y_m + self.belt_vy_est * (t_drop - t_d) for d, t_d in other_dets]
        candidates = [0.15, 0.18, 0.21, 0.12, 0.08, 0.02, -0.02, -0.06]
        for cand in candidates:
            if cand >= min_safe_y - 1e-6 and all(abs(cand - py) >= 0.115 for py in preds):
                return float(cand)
        for cand in candidates:
            if all(abs(cand - py) >= 0.115 for py in preds):
                return float(cand)
        if y_slot >= -0.08:
            return float(y_slot)
        best = max(candidates, key=lambda c: min((abs(c - py) for py in preds), default=1.0))
        return float(best)

    def _is_paused_item(
        self,
        det: DetectedItem,
        t_now: float,
        paused_items: list[tuple[float, float, float]],
    ) -> bool:
        """Checks whether detection matches a paused exception item propagated along belt_vy_est."""
        for px, py, pt in paused_items:
            py_pred = py + self.belt_vy_est * (t_now - pt)
            if np.hypot(det.x_m - px, det.y_m - py_pred) < 0.068:
                return True
        return False

    def _check_held_grasp(self) -> tuple[bool, float]:
        gap = float(self.data.qpos[self.grip_r_qadr])
        return (self.min_held_opening <= gap <= self.max_held_opening), gap

    def _resolve_label_mapping(self, label_id: str | None, failure_reason: str) -> tuple[str | None, str | None, str]:
        if label_id is None:
            return None, None, failure_reason or "label_unrecognized"
        cat = self.label_to_category.get(label_id)
        if not cat:
            return None, None, f"unmapped_label:{label_id}"
        zone = self.category_to_zone.get(cat)
        if not zone or zone not in self.zone_centers:
            return cat, None, f"unmapped_category_or_zone:{cat}->{zone}"
        return cat, zone, "ok"

    def _pick_and_place_to_zone(
        self,
        det: DetectedItem,
        target_zone: str,
        t_obs: float | None = None,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> tuple[bool, str]:
        """Picks item top-down (stationary or belt-tracked) and places into target sorting zone."""
        t_ref = self.last_obs_time if t_obs is None else float(t_obs)
        vy = float(self.belt_vy_est)
        belt_z = self.cfg.conveyor_top_z
        if det.is_tall_cylinder:
            z_pad_pick = belt_z + 0.048
            z_pad_hover = belt_z + 0.128
            z_pad_lift = belt_z + 0.138
            z_pad_drop = 0.068
        else:
            z_pad_pick = belt_z + 0.018
            z_pad_hover = belt_z + 0.092
            z_pad_lift = belt_z + 0.115
            z_pad_drop = 0.078

        if abs(vy) < 1e-3:
            gg_plan = self._select_graspgen_plan(det, z_lift=z_pad_lift, y_offset=0.0)
            if gg_plan is not None:
                cand, _, jaw_yaw_deg, _, p_pick_gg, q_hover, q_pick, q_lift = gg_plan
                lift_x, lift_y = float(p_pick_gg[0]), float(p_pick_gg[1])
                self.graspgen_logs.append(
                    {
                        "mode": "stationary",
                        "label_id": det.label_id,
                        "source": "graspgen",
                        "confidence": round(cand.confidence, 4),
                        "tilt_deg": round(cand.tilt_deg, 2),
                        "jaw_yaw_deg": round(jaw_yaw_deg, 1),
                        "pad_xyz": [round(float(v), 4) for v in p_pick_gg],
                        "wall_ms": round(det.graspgen_wall_ms, 1),
                    }
                )
            else:
                try:
                    jaw_yaw_deg, q_hover, q_pick, q_lift = self._select_topdown_grasp_plan(
                        det.x_m, det.y_m, z_pad_hover, z_pad_pick, z_pad_lift, det.yaw_rad
                    )
                except Exception as exc:
                    self._move_joint(self.q_park, 0.32, self.finger_open, frame_cb=frame_cb)
                    return False, f"pick_ik_failed:{exc}"
                lift_x, lift_y = det.x_m, det.y_m
                if self.graspgen_client is not None:
                    self.graspgen_logs.append(
                        {
                            "mode": "stationary",
                            "label_id": det.label_id,
                            "source": f"fallback_topdown({det.grasp_source})",
                            "wall_ms": round(det.graspgen_wall_ms, 1),
                        }
                    )

            self._move_joint(q_hover, 0.38, self.finger_open, frame_cb=frame_cb)
            self._move_joint(q_pick, 0.28, self.finger_open, frame_cb=frame_cb)
            self._ramp_gripper(self.finger_open, self.grasp_open, 0.24, settle_s=0.05, frame_cb=frame_cb)
            held, gap = self._check_held_grasp()
            if not held:
                self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
                self._move_joint(q_hover, 0.26, self.finger_open, frame_cb=frame_cb)
                self._move_joint(self.q_park, 0.35, self.finger_open, frame_cb=frame_cb)
                return False, f"pick_empty_grasp(gap={gap:.4f})"

            if not self._move_joint(q_lift, 0.30, self.grasp_open, frame_cb=frame_cb, check_grasp=True):
                self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
                self._move_joint(self.q_park, 0.36, self.finger_open, frame_cb=frame_cb)
                return False, "transit_grasp_lost_during_lift"
        else:
            t_hover = float(self.data.time) + 0.36
            y_hover = float(det.y_m + vy * (t_hover - t_ref))
            y_pick_est = float(det.y_m + vy * (t_hover + 0.28 - t_ref))
            if y_pick_est < -0.195 or y_hover > 0.275:
                self._move_joint(self.q_park, 0.28, self.finger_open, frame_cb=frame_cb)
                return False, f"pick_out_of_reach(y={y_pick_est:.3f})"

            dy_pick_est = y_pick_est - det.y_m
            gg_plan = self._select_graspgen_plan(det, z_lift=z_pad_lift, y_offset=dy_pick_est)
            if gg_plan is not None:
                cand, rot_gg, jaw_yaw_deg, p_hover_est, _, _, _, _ = gg_plan
                # Hover target at t_hover (shifted back from p_pick_est along belt Y)
                p_hover_t0 = p_hover_est.copy()
                p_hover_t0[1] -= dy_pick_est
                p_hover_now = p_hover_t0.copy()
                p_hover_now[1] += float(vy * (t_hover - t_ref))
                try:
                    q_hover = self._solve_pad_rot_6d(
                        p_hover_now, rot_gg, q_seed=self.q_park, allow_branch_jump=False
                    )
                except Exception:
                    gg_plan = None

            if gg_plan is not None:
                cand, rot_gg, jaw_yaw_deg, p_hover_est, _, _, _, _ = gg_plan
                p_hover_ref = p_hover_est.copy()
                p_hover_ref[1] -= dy_pick_est
                p_pick_ref = cand.pad_pos_ref.copy()
                self.graspgen_logs.append(
                    {
                        "mode": "moving",
                        "label_id": det.label_id,
                        "source": "graspgen",
                        "confidence": round(cand.confidence, 4),
                        "tilt_deg": round(cand.tilt_deg, 2),
                        "jaw_yaw_deg": round(jaw_yaw_deg, 1),
                        "pad_xyz_t0": [round(float(v), 4) for v in p_pick_ref],
                        "wall_ms": round(det.graspgen_wall_ms, 1),
                    }
                )
                self._move_joint(q_hover, 0.36, self.finger_open, frame_cb=frame_cb)
                self._move_pad_rot_tracking_belt(
                    p_hover_ref, p_pick_ref, t_ref, rot_gg,
                    duration_s=0.26, finger_target=self.finger_open,
                    lead_s=0.035, frame_cb=frame_cb,
                )
                y_pick_now = self._ramp_gripper_rot_tracking_belt(
                    p_pick_ref, t_ref, rot_gg, self.finger_open, self.grasp_open,
                    duration_s=0.22, settle_s=0.04, lead_s=0.025, frame_cb=frame_cb,
                )
                held, gap = self._check_held_grasp()
                if not held:
                    self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
                    self._move_joint(q_hover, 0.26, self.finger_open, frame_cb=frame_cb)
                    self._move_joint(self.q_park, 0.34, self.finger_open, frame_cb=frame_cb)
                    return False, f"pick_empty_grasp(gap={gap:.4f})"

                lift_x, lift_y = float(p_pick_ref[0]), y_pick_now
                q_lift = self._solve_pad_6d(
                    [lift_x, lift_y, z_pad_lift], jaw_yaw_deg, 90.0, 0.0, q_seed=self.q_cmd_prev, allow_branch_jump=False
                )
                if not self._move_joint(q_lift, 0.28, self.grasp_open, frame_cb=frame_cb, check_grasp=True):
                    self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
                    self._move_joint(self.q_park, 0.34, self.finger_open, frame_cb=frame_cb)
                    return False, "transit_grasp_lost_during_lift"
            else:
                if self.graspgen_client is not None:
                    self.graspgen_logs.append(
                        {
                            "mode": "moving",
                            "label_id": det.label_id,
                            "source": f"fallback_topdown({det.grasp_source})",
                            "wall_ms": round(det.graspgen_wall_ms, 1),
                        }
                    )
                try:
                    jaw_yaw_deg, _, _, _ = self._select_topdown_grasp_plan(
                        det.x_m, y_pick_est, z_pad_hover, z_pad_pick, z_pad_lift, det.yaw_rad
                    )
                    q_hover = self._solve_pad_6d(
                        [det.x_m, y_hover, z_pad_hover], jaw_yaw_deg, 90.0, 0.0, q_seed=self.q_park, allow_branch_jump=False
                    )
                except Exception as exc:
                    self._move_joint(self.q_park, 0.30, self.finger_open, frame_cb=frame_cb)
                    return False, f"moving_pick_ik_failed:{exc}"

                self._move_joint(q_hover, 0.36, self.finger_open, frame_cb=frame_cb)
                self._move_pad_tracking_belt(
                    det.x_m, det.y_m, t_ref, z_pad_hover, z_pad_pick,
                    jaw_yaw_deg, 90.0, 0.0, duration_s=0.26, finger_target=self.finger_open,
                    lead_s=0.035, frame_cb=frame_cb,
                )
                y_pick_now = self._ramp_gripper_tracking_belt(
                    det.x_m, det.y_m, t_ref, z_pad_pick,
                    jaw_yaw_deg, 90.0, 0.0, self.finger_open, self.grasp_open,
                    duration_s=0.22, settle_s=0.04, lead_s=0.025, frame_cb=frame_cb,
                )
                held, gap = self._check_held_grasp()
                if not held:
                    self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
                    self._move_joint(q_hover, 0.26, self.finger_open, frame_cb=frame_cb)
                    self._move_joint(self.q_park, 0.34, self.finger_open, frame_cb=frame_cb)
                    return False, f"pick_empty_grasp(gap={gap:.4f})"

                lift_x, lift_y = det.x_m, y_pick_now
                q_lift = self._solve_pad_6d(
                    [lift_x, lift_y, z_pad_lift], jaw_yaw_deg, 90.0, 0.0, q_seed=self.q_cmd_prev, allow_branch_jump=False
                )
                if not self._move_joint(q_lift, 0.28, self.grasp_open, frame_cb=frame_cb, check_grasp=True):
                    self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
                    self._move_joint(self.q_park, 0.34, self.finger_open, frame_cb=frame_cb)
                    return False, "transit_grasp_lost_during_lift"

        slot_idx = self.zone_counts[target_zone]
        dx, dy = self.zone_slot_offsets[slot_idx % len(self.zone_slot_offsets)]
        bx, by = self.zone_centers[target_zone]
        drop_x, drop_y = bx + dx, by + dy
        if slot_idx >= 2:
            z_pad_drop += 0.032

        # Pre-plan Cartesian transit waypoints from q_lift to above_box (try 0 deg first, then +-180 deg)
        p0 = np.array([lift_x, lift_y, z_pad_lift], dtype=np.float64)
        p1 = np.array([drop_x, drop_y, z_pad_lift], dtype=np.float64)
        n_wp = 10
        drop_yaw_deg = 0.0
        transit_qs: list[np.ndarray] = []
        last_err: Exception | None = None
        for cand_drop_yaw in (0.0, 180.0, -180.0):
            dyaw = float((cand_drop_yaw - jaw_yaw_deg + 180.0) % 360.0 - 180.0)
            q_seed_wp = self.q_cmd_prev.copy()
            wp_qs: list[np.ndarray] = []
            try:
                for i in range(1, n_wp + 1):
                    u = _minimum_jerk(i / n_wp)
                    pos_wp = (1.0 - u) * p0 + u * p1
                    yaw_wp = jaw_yaw_deg + u * dyaw
                    q_wp = self._solve_pad_6d(pos_wp, yaw_wp, 90.0, 0.0, q_seed=q_seed_wp, allow_branch_jump=False)
                    wp_qs.append(q_wp)
                    q_seed_wp = q_wp
                drop_yaw_deg = cand_drop_yaw
                transit_qs = wp_qs
                break
            except Exception as exc:
                last_err = exc
                continue

        if not transit_qs:
            self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
            self._move_joint(self.q_park, 0.36, self.finger_open, frame_cb=frame_cb)
            return False, f"transit_ik_failed:{last_err}"

        # Execute Cartesian-interpolated transit while continuously monitoring grasp
        if not self._execute_planned_transit(transit_qs, duration_s=0.50, finger_target=self.grasp_open, frame_cb=frame_cb):
            self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
            self._move_joint(self.q_park, 0.36, self.finger_open, frame_cb=frame_cb)
            return False, "transit_grasp_lost"

        q_above_box = self.q_cmd_prev.copy()
        q_drop = self._solve_pad_6d([drop_x, drop_y, z_pad_drop], drop_yaw_deg, 90.0, 0.0, q_seed=q_above_box)
        if not self._move_joint(q_drop, 0.25, self.grasp_open, frame_cb=frame_cb, check_grasp=True):
            self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
            self._move_joint(q_above_box, 0.24, self.finger_open, frame_cb=frame_cb)
            self._move_joint(self.q_park, 0.34, self.finger_open, frame_cb=frame_cb)
            return False, "transit_grasp_lost_before_release"

        self._ramp_gripper(self.grasp_open, self.finger_open, 0.14, settle_s=0.08, frame_cb=frame_cb)
        self._move_joint(q_above_box, 0.24, self.finger_open, frame_cb=frame_cb)
        self._move_joint(self.q_park, 0.32, self.finger_open, frame_cb=frame_cb)
        self.zone_counts[target_zone] += 1
        return True, "ok"

    def _align_item_yaw_to_zero(
        self,
        det: DetectedItem,
        t_obs: float | None = None,
        other_dets: list[tuple[DetectedItem, float]] | None = None,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> tuple[bool, float, float]:
        """Top-down pick and re-place at yaw=0 (stationary or belt-tracked) before side-pinch flip."""
        t_ref = self.last_obs_time if t_obs is None else float(t_obs)
        vy = float(self.belt_vy_est)
        belt_z = self.cfg.conveyor_top_z
        z_pad_pick = belt_z + (0.046 if det.is_tall_cylinder else 0.018)
        z_pad_hover = belt_z + (0.130 if det.is_tall_cylinder else 0.105)
        place_x = float(self.cfg.conveyor_x)

        if abs(vy) < 1e-3:
            place_y = float(det.y_m)
            try:
                _, q_h1, q_p1, _ = self._select_topdown_grasp_plan(
                    det.x_m, det.y_m, z_pad_hover, z_pad_pick, z_pad_hover, det.yaw_rad
                )
            except Exception:
                self._move_joint(self.q_park, 0.32, self.finger_open, frame_cb=frame_cb)
                return False, det.x_m, det.y_m

            self._move_joint(q_h1, 0.35, self.finger_open, frame_cb=frame_cb)
            self._move_joint(q_p1, 0.25, self.finger_open, frame_cb=frame_cb)
            self._ramp_gripper(self.finger_open, self.grasp_open, 0.22, settle_s=0.04, frame_cb=frame_cb)
            held, _ = self._check_held_grasp()
            if not held:
                self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
                self._move_joint(q_h1, 0.24, self.finger_open, frame_cb=frame_cb)
                self._move_joint(self.q_park, 0.32, self.finger_open, frame_cb=frame_cb)
                return False, det.x_m, det.y_m

            q_l1 = self._solve_pad_6d([place_x, place_y, z_pad_hover], 0.0, 90.0, 0.0, q_seed=q_p1)
            self._move_joint(q_l1, 0.32, self.grasp_open, frame_cb=frame_cb)
            q_d1 = self._solve_pad_6d([place_x, place_y, z_pad_pick + 0.002], 0.0, 90.0, 0.0, q_seed=q_l1)
            self._move_joint(q_d1, 0.24, self.grasp_open, frame_cb=frame_cb)
            self._ramp_gripper(self.grasp_open, self.finger_open, 0.14, settle_s=0.06, frame_cb=frame_cb)
            self.last_action_time = float(self.data.time)
            self._move_joint(q_l1, 0.22, self.finger_open, frame_cb=frame_cb)
            self._move_joint(self.q_park, 0.30, self.finger_open, frame_cb=frame_cb)
            return True, place_x, place_y

        # Moving-belt align: tracked pick -> choose collision-free Y -> tracked belt release
        t_h = float(self.data.time) + 0.34
        y_h = float(det.y_m + vy * (t_h - t_ref))
        y_p_est = float(det.y_m + vy * (t_h + 0.24 - t_ref))
        try:
            jaw_deg, _, _, _ = self._select_topdown_grasp_plan(
                det.x_m, y_p_est, z_pad_hover, z_pad_pick, z_pad_hover, det.yaw_rad
            )
            q_h1 = self._solve_pad_6d([det.x_m, y_h, z_pad_hover], jaw_deg, 90.0, 0.0, q_seed=self.q_park, allow_branch_jump=False)
        except Exception:
            self._move_joint(self.q_park, 0.30, self.finger_open, frame_cb=frame_cb)
            return False, det.x_m, float(det.y_m + vy * (float(self.data.time) - t_ref))

        self._move_joint(q_h1, 0.34, self.finger_open, frame_cb=frame_cb)
        self._move_pad_tracking_belt(
            det.x_m, det.y_m, t_ref, z_pad_hover, z_pad_pick, jaw_deg, 90.0, 0.0,
            duration_s=0.24, finger_target=self.finger_open, lead_s=0.035, frame_cb=frame_cb,
        )
        y_pick_now = self._ramp_gripper_tracking_belt(
            det.x_m, det.y_m, t_ref, z_pad_pick, jaw_deg, 90.0, 0.0,
            self.finger_open, self.grasp_open, duration_s=0.22, settle_s=0.04, lead_s=0.025, frame_cb=frame_cb,
        )
        held, _ = self._check_held_grasp()
        if not held:
            self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
            self._move_joint(q_h1, 0.24, self.finger_open, frame_cb=frame_cb)
            self._move_joint(self.q_park, 0.30, self.finger_open, frame_cb=frame_cb)
            return False, det.x_m, y_pick_now

        t_drop_est = float(self.data.time) + 0.56
        y_slot = float(det.y_m + vy * (t_drop_est - t_ref))
        align_min_y = 0.08 if self.realtime_perception else 0.02
        y_drop_hover = self._choose_belt_reposition_y(y_slot - vy * 0.24, t_drop_est, other_dets or [], min_safe_y=align_min_y)

        q_l1 = self._solve_pad_6d([place_x, y_drop_hover, z_pad_hover], 0.0, 90.0, 0.0, q_seed=self.q_cmd_prev)
        self._move_joint(q_l1, 0.32, self.grasp_open, frame_cb=frame_cb)
        t_drop_ref = float(self.data.time)
        self._move_pad_tracking_belt(
            place_x, y_drop_hover, t_drop_ref, z_pad_hover, z_pad_pick + 0.002,
            0.0, 90.0, 0.0, duration_s=0.22, finger_target=self.grasp_open, lead_s=0.015, frame_cb=frame_cb,
        )
        y_rel = self._ramp_gripper_tracking_belt(
            place_x, y_drop_hover, t_drop_ref, z_pad_pick + 0.002,
            0.0, 90.0, 0.0, self.grasp_open, self.finger_open, duration_s=0.14, settle_s=0.05, lead_s=0.015, frame_cb=frame_cb,
        )
        self.last_action_time = float(self.data.time)
        q_ret = self._solve_pad_6d([place_x, y_rel, z_pad_hover], 0.0, 90.0, 0.0, q_seed=self.q_cmd_prev)
        self._move_joint(q_ret, 0.20, self.finger_open, frame_cb=frame_cb)
        self._move_joint(self.q_park, 0.28, self.finger_open, frame_cb=frame_cb)
        return True, place_x, y_rel

    def _flip_item_180(
        self,
        det: DetectedItem,
        t_obs: float | None = None,
        other_dets: list[tuple[DetectedItem, float]] | None = None,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> tuple[bool, float, float, str]:
        """Grasps item, rolls 180 deg, and places it back onto the re-observable conveyor spot."""
        t_cur = self.last_obs_time if t_obs is None else float(t_obs)
        vy = float(self.belt_vy_est)
        x_cur, y_cur = det.x_m, det.y_m
        yaw_err = abs(_wrap_half_pi(det.yaw_rad))

        if (not det.is_tall_cylinder) and (yaw_err > 0.28 or abs(x_cur - self.cfg.conveyor_x) > 0.025):
            ok_align, x_cur, y_rel = self._align_item_yaw_to_zero(
                det, t_obs=t_cur, other_dets=other_dets, frame_cb=frame_cb
            )
            if not ok_align:
                self.last_action_time = float(self.data.time)
                return False, x_cur, y_rel, "flip_align_grasp_failed"
            t_rel_al = self.last_action_time
            dets_al = self._observe_belt(classify=False, frame_cb=frame_cb)
            t_al = self.last_obs_time
            y_exp = float(y_rel + vy * (t_al - t_rel_al))
            cands_al = [d for d in dets_al if np.hypot(d.x_m - x_cur, d.y_m - y_exp) < 0.095]
            if cands_al:
                nearest = min(cands_al, key=lambda d: np.hypot(d.x_m - x_cur, d.y_m - y_exp))
                x_cur, y_cur, t_cur = nearest.x_m, nearest.y_m, t_al
            else:
                y_cur, t_cur = y_exp, t_al

        belt_z = self.cfg.conveyor_top_z
        if det.is_tall_cylinder:
            pitch_flip = 0.0
            z_pad_pick = belt_z + 0.044
            z_pad_above = belt_z + 0.145
        else:
            pitch_flip = 22.0
            z_pad_pick = belt_z + 0.015
            z_pad_above = belt_z + 0.110

        y_check = y_cur if abs(vy) < 1e-3 else float(y_cur + vy * ((float(self.data.time) + 0.65) - t_cur))
        flip_yaw = 0.0
        roll_target = -178.0
        q_above_init: np.ndarray | None = None

        if abs(vy) < 1e-3:
            if det.is_tall_cylinder:
                for cand_yaw in (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0):
                    try:
                        qa = self._solve_pad_6d([x_cur, y_check, z_pad_above], cand_yaw, pitch_flip, 0.0)
                        qp = self._solve_pad_6d([x_cur, y_check, z_pad_pick], cand_yaw, pitch_flip, 0.0, q_seed=qa)
                        ql = self._solve_pad_6d([x_cur, y_check, 0.225], cand_yaw, pitch_flip, 0.0, q_seed=qp)
                        qm = self._solve_pad_6d([x_cur, y_check, 0.225], cand_yaw, pitch_flip, -90.0, q_seed=ql)
                        qf = self._solve_pad_6d([x_cur, y_check, 0.225], cand_yaw, pitch_flip, -178.0, q_seed=qm)
                        self._solve_pad_6d([x_cur, y_check, z_pad_pick + 0.003], cand_yaw, pitch_flip, -178.0, q_seed=qf)
                        flip_yaw = cand_yaw
                        break
                    except Exception:
                        continue
            try:
                q_above = self._solve_pad_6d([x_cur, y_cur, z_pad_above], flip_yaw, pitch_flip, 0.0)
                self._move_joint(q_above, 0.42, self.finger_open, frame_cb=frame_cb)
                q_pick = self._solve_pad_6d([x_cur, y_cur, z_pad_pick], flip_yaw, pitch_flip, 0.0, q_seed=q_above)
                self._move_joint(q_pick, 0.28, self.finger_open, frame_cb=frame_cb)

                self._ramp_gripper(self.finger_open, self.grasp_open, 0.24, settle_s=0.05, frame_cb=frame_cb)
                held, gap = self._check_held_grasp()
                if not held:
                    self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
                    self._move_joint(q_above, 0.25, self.finger_open, frame_cb=frame_cb)
                    self._move_joint(self.q_park, 0.34, self.finger_open, frame_cb=frame_cb)
                    return False, x_cur, y_cur, f"flip_empty_grasp(gap={gap:.4f})"

                q_lift = self._solve_pad_6d([x_cur, y_cur, 0.225], flip_yaw, pitch_flip, 0.0, q_seed=q_pick)
                self._move_joint(q_lift, 0.32, self.grasp_open, frame_cb=frame_cb)
                q_mid = self._solve_pad_6d([x_cur, y_cur, 0.225], flip_yaw, pitch_flip, -90.0, q_seed=q_lift)
                self._move_joint(q_mid, 0.32, self.grasp_open, frame_cb=frame_cb)
                q_flip = self._solve_pad_6d([x_cur, y_cur, 0.225], flip_yaw, pitch_flip, -178.0, q_seed=q_mid)
                self._move_joint(q_flip, 0.32, self.grasp_open, frame_cb=frame_cb)
                q_drop = self._solve_pad_6d([x_cur, y_cur, z_pad_pick + 0.003], flip_yaw, pitch_flip, -178.0, q_seed=q_flip)
                self._move_joint(q_drop, 0.32, self.grasp_open, frame_cb=frame_cb)
                self._ramp_gripper(self.grasp_open, self.finger_open, 0.16, settle_s=0.08, frame_cb=frame_cb)
                self._move_joint(
                    self._solve_pad_6d([x_cur, y_cur, z_pad_above], flip_yaw, pitch_flip, -178.0, q_seed=q_drop),
                    0.28, self.finger_open, frame_cb=frame_cb,
                )
                self._move_joint(self.q_park, 0.36, self.finger_open, frame_cb=frame_cb)
            except Exception as exc:
                self._move_joint(self.q_park, 0.36, self.finger_open, frame_cb=frame_cb)
                return False, x_cur, y_cur, f"flip_motion_error:{exc}"

            for _ in range(int(round(0.30 / self.dt))):
                self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)
            self.last_action_time = float(self.data.time)
            return True, x_cur, y_cur, "ok"

        # Moving-belt flip: pre-select a continuous arm branch (prefer q_park branch to avoid approach swing)
        y_above_est = float(y_cur + vy * ((float(self.data.time) + 0.40) - t_cur))
        y_pick_est = float(y_cur + vy * ((float(self.data.time) + 0.66) - t_cur))
        y_drop_floor = 0.145 if det.is_tall_cylinder else (0.06 if self.realtime_perception else -0.04)
        y_drop_est = max(y_drop_floor, float(y_cur + vy * ((float(self.data.time) + 1.80) - t_cur)))
        y_drop_tail = float(y_drop_est + vy * 0.50)
        z_drop_flip = z_pad_pick + (0.006 if det.is_tall_cylinder else 0.003)

        branch_seeds = [
            self.q_park,
            np.array([-1.204, -0.6622, 0.2572, -2.957, 2.2126, 0.437, 0.651], dtype=np.float64),
            np.array([-0.3, -0.5, 0.2, -2.2, 1.6, 0.0, 1.2], dtype=np.float64),
            np.array([0.3, -0.6, -0.2, -2.0, -1.2, 0.5, -0.8], dtype=np.float64),
        ]
        cand_yaws = (0.0, 15.0, -15.0, 30.0, -30.0) if det.is_tall_cylinder else (0.0,)
        best_score = -1.0
        for cyaw in cand_yaws:
            for rtgt in (-178.0, 178.0):
                for s_idx, s0 in enumerate(branch_seeds):
                    try:
                        qa = self._solve_pad_6d([x_cur, y_above_est, z_pad_above], cyaw, pitch_flip, 0.0, q_seed=s0, allow_branch_jump=False)
                        qp = self._solve_pad_6d([x_cur, y_pick_est, z_pad_pick], cyaw, pitch_flip, 0.0, q_seed=qa, allow_branch_jump=False)
                        ql = self._solve_pad_6d([x_cur, y_pick_est, 0.225], cyaw, pitch_flip, 0.0, q_seed=qp, allow_branch_jump=False)
                        q_s = ql
                        chain_qs = [qa, qp, ql]
                        for ri in range(1, 9):
                            u_r = ri / 8.0
                            y_r = (1.0 - u_r) * y_pick_est + u_r * y_drop_est
                            q_s = self._solve_pad_6d(
                                [x_cur, y_r, 0.225], cyaw, pitch_flip, rtgt * u_r, q_seed=q_s, allow_branch_jump=False
                            )
                            chain_qs.append(q_s)
                        qd = self._solve_pad_6d([x_cur, y_drop_est, z_drop_flip], cyaw, pitch_flip, rtgt, q_seed=q_s, allow_branch_jump=False)
                        qd_tail = self._solve_pad_6d([x_cur, y_drop_tail, z_drop_flip], cyaw, pitch_flip, rtgt, q_seed=qd, allow_branch_jump=False)
                        qr = self._solve_pad_6d([x_cur, y_drop_tail, z_pad_above], cyaw, pitch_flip, rtgt, q_seed=qd_tail, allow_branch_jump=False)
                        chain_qs.extend([qd, qd_tail, qr])
                        margin = min(
                            float(np.min(np.minimum(qc - self.ik.limits[:, 0], self.ik.limits[:, 1] - qc)))
                            for qc in chain_qs
                        )
                        score = margin + (0.05 if cyaw == 0.0 else 0.0) + (0.30 if (s_idx == 0 and margin >= 0.05) else 0.0)
                        if score > best_score:
                            best_score = score
                            flip_yaw, roll_target, q_above_init = cyaw, rtgt, qa
                    except ValueError:
                        continue

        try:
            y_above = float(y_cur + vy * ((float(self.data.time) + 0.40) - t_cur))
            q_above = (
                q_above_init
                if q_above_init is not None
                else self._solve_pad_6d([x_cur, y_above, z_pad_above], flip_yaw, pitch_flip, 0.0)
            )
            self._move_joint(q_above, 0.40, self.finger_open, frame_cb=frame_cb)
            self._move_pad_tracking_belt(
                x_cur, y_cur, t_cur, z_pad_above, z_pad_pick, flip_yaw, pitch_flip, 0.0,
                duration_s=0.26, finger_target=self.finger_open, lead_s=0.035, frame_cb=frame_cb,
            )
            y_pick_now = self._ramp_gripper_tracking_belt(
                x_cur, y_cur, t_cur, z_pad_pick, flip_yaw, pitch_flip, 0.0,
                self.finger_open, self.grasp_open, duration_s=0.22, settle_s=0.05, lead_s=0.025, frame_cb=frame_cb,
            )
            held, gap = self._check_held_grasp()
            if not held:
                self._ramp_gripper(self.grasp_open, self.finger_open, 0.12, settle_s=0.02, frame_cb=frame_cb)
                self._move_joint(q_above, 0.25, self.finger_open, frame_cb=frame_cb)
                self._move_joint(self.q_park, 0.34, self.finger_open, frame_cb=frame_cb)
                self.last_action_time = float(self.data.time)
                return False, x_cur, y_pick_now, f"flip_empty_grasp(gap={gap:.4f})"

            t_drop_end_est = float(self.data.time) + 1.18
            y_slot_end = float(y_cur + vy * (t_drop_end_est - t_cur))
            flip_min_y = 0.145 if det.is_tall_cylinder else (0.08 if self.realtime_perception else 0.00)
            y_drop_start = self._choose_belt_reposition_y(
                y_slot_end - vy * 0.28,
                t_drop_end_est,
                other_dets or [],
                min_safe_y=flip_min_y,
            )

            q_lift = self._solve_pad_6d(
                [x_cur, y_pick_now, 0.225], flip_yaw, pitch_flip, 0.0,
                q_seed=self.q_cmd_prev, allow_branch_jump=False,
            )
            self._move_joint(q_lift, 0.28, self.grasp_open, frame_cb=frame_cb)

            # Smooth 8-waypoint Cartesian roll (0 -> roll_target) on the same continuous branch
            n_roll = 8
            roll_qs: list[np.ndarray] = []
            q_rs = q_lift
            for ri in range(1, n_roll + 1):
                u_r = ri / n_roll
                r_deg = roll_target * u_r
                y_r = (1.0 - u_r) * y_pick_now + u_r * y_drop_start
                q_rn = self._solve_pad_6d(
                    [x_cur, y_r, 0.225], flip_yaw, pitch_flip, r_deg, q_seed=q_rs, allow_branch_jump=False
                )
                roll_qs.append(q_rn)
                q_rs = q_rn
            seg_r = 0.68 / n_roll
            for q_rn in roll_qs:
                self._move_joint(q_rn, seg_r, self.grasp_open, frame_cb=frame_cb)

            t_drop_ref = float(self.data.time)
            self._move_pad_tracking_belt(
                x_cur, y_drop_start, t_drop_ref, 0.225, z_drop_flip,
                flip_yaw, pitch_flip, roll_target, duration_s=0.28, finger_target=self.grasp_open,
                lead_s=0.015, frame_cb=frame_cb,
            )
            y_rel = self._ramp_gripper_tracking_belt(
                x_cur, y_drop_start, t_drop_ref, z_drop_flip,
                flip_yaw, pitch_flip, roll_target, self.grasp_open, self.finger_open,
                duration_s=0.16, settle_s=0.06, lead_s=0.015, frame_cb=frame_cb,
            )
            t_rel = float(self.data.time)
            self._move_pad_tracking_belt(
                x_cur, y_rel, t_rel, z_drop_flip, z_pad_above,
                flip_yaw, pitch_flip, roll_target, duration_s=0.24, finger_target=self.finger_open,
                lead_s=0.015, frame_cb=frame_cb,
            )
            self._move_joint(self.q_park, 0.32, self.finger_open, frame_cb=frame_cb)
        except Exception as exc:
            self._move_joint(self.q_park, 0.34, self.finger_open, frame_cb=frame_cb)
            self.last_action_time = float(self.data.time)
            return False, x_cur, float(y_cur + vy * (float(self.data.time) - t_cur)), f"flip_motion_error:{exc}"

        for _ in range(int(round(0.30 / self.dt))):
            self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)
        self.last_action_time = float(self.data.time)
        return True, x_cur, float(y_rel + vy * (self.last_action_time - t_rel)), "ok"

    def run_episode(
        self,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> MultiItemEpisodeResult:
        """Executes Detect -> Direct Sort / Flip -> Re-inspect -> Sort / Exception on stationary or moving belt."""
        self.data.qpos[self.arm_qpos] = self.q_park
        self.data.qpos[self.grip_r_qadr] = self.finger_open
        self.data.qpos[self.grip_l_qadr] = self.finger_open
        self.data.ctrl[self.arm_act] = self.q_park
        self.data.ctrl[self.grip_act] = self.finger_open
        self.q_cmd_prev = self.q_park.copy()
        self.zone_counts = {zname: 0 for zname in self.zone_centers}
        self.belt_vy_est = 0.0
        mujoco.mj_forward(self.model, self.data)

        for _ in range(int(round(0.25 / self.dt))):
            self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)

        # Online camera-only belt speed check: wait briefly if upstream items are just entering FOV
        self.current_phase = "speed_probe"
        dets_p1 = self._observe_belt(classify=False, frame_cb=frame_cb)
        t_p1 = self.last_obs_time
        for _ in range(8):
            if dets_p1:
                break
            for _ in range(int(round(0.25 / self.dt))):
                self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)
            dets_p1 = self._observe_belt(classify=False, frame_cb=frame_cb)
            t_p1 = self.last_obs_time

        if dets_p1:
            if float(self.data.time) - t_p1 < 0.36:
                for _ in range(int(round((0.36 - (float(self.data.time) - t_p1)) / self.dt))):
                    self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)
            dets_p2 = self._observe_belt(
                classify=True,
                max_classify=1 if self.realtime_perception else None,
                frame_cb=frame_cb,
            )
            t_p2 = self.last_obs_time
            vy_meas = self._estimate_belt_vy_from_pair(dets_p1, t_p1, dets_p2, t_p2)
            self.belt_vy_est = 0.0 if vy_meas is None else vy_meas
        else:
            dets_p2 = []
            t_p2 = t_p1

        records: list[ItemOutcomeRecord] = []
        exceptions: list[dict[str, Any]] = []
        paused_items: list[tuple[float, float, float]] = []

        if abs(self.belt_vy_est) < 1e-3:
            # --- Stationary conveyor loop (preserves exact stationary regression behavior) ---
            initial_dets = dets_p2 if dets_p2 else self._observe_belt(classify=True, frame_cb=frame_cb)
            for idx in range(len(initial_dets)):
                dets = self._observe_belt(
                    classify=True,
                    max_classify=1,
                    paused_items=paused_items,
                    frame_cb=frame_cb,
                )
                t_obs = self.last_obs_time
                active = [d for d in dets if not self._is_paused_item(d, t_obs, paused_items)]
                if not active:
                    break
                self._handle_single_item(
                    active[0], idx, t_obs, active[1:], records, exceptions, paused_items, frame_cb=frame_cb
                )
            total_det = len(initial_dets)
            ep_ok = len(records) == len(initial_dets)
        else:
            # --- Moving conveyor queue loop ---
            idx = 0
            empty_elapsed = 0.0
            prev_idle_dets: list[DetectedItem] | None = dets_p2 if dets_p2 else None
            prev_idle_t: float = t_p2
            pending_initial_obs: tuple[list[DetectedItem], float] | None = (
                (dets_p2, t_p2) if (self.realtime_perception and dets_p2) else None
            )
            while empty_elapsed < 1.4:
                t_loop_start = float(self.data.time)
                if pending_initial_obs is not None:
                    dets, t_obs = pending_initial_obs
                    pending_initial_obs = None
                else:
                    dets = self._observe_belt(
                        classify=True,
                        max_classify=1,
                        paused_items=paused_items,
                        frame_cb=frame_cb,
                    )
                    t_obs = self.last_obs_time
                if prev_idle_dets is not None and (t_obs - prev_idle_t) >= 0.18:
                    vy_upd = self._estimate_belt_vy_from_pair(prev_idle_dets, prev_idle_t, dets, t_obs)
                    if vy_upd is not None and abs(vy_upd) >= 0.004:
                        self.belt_vy_est = 0.7 * self.belt_vy_est + 0.3 * vy_upd
                active = [d for d in dets if not self._is_paused_item(d, t_obs, paused_items)]
                if not active:
                    self.current_phase = "wait_belt"
                    prev_idle_dets, prev_idle_t = dets, t_obs
                    for _ in range(int(round(0.25 / self.dt))):
                        self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)
                    empty_elapsed += max(0.25, float(self.data.time) - t_loop_start)
                    continue

                empty_elapsed = 0.0
                det = active[0]
                y_now = float(det.y_m + self.belt_vy_est * (float(self.data.time) - t_obs))
                if y_now > 0.22:
                    self.current_phase = "wait_belt"
                    prev_idle_dets, prev_idle_t = dets, t_obs
                    for _ in range(int(round(0.18 / self.dt))):
                        self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)
                    continue

                prev_idle_dets = None
                if y_now < -0.175:
                    init_xy = (round(det.x_m, 4), round(det.y_m, 4))
                    item_key = f"detected_item_{idx}"
                    idx += 1
                    paused_items.append((det.x_m, det.y_m, t_obs))
                    reason = "exited_workspace_before_pick"
                    exceptions.append({"item_key": item_key, "init_xy": init_xy, "reason": reason, "label_id": det.label_id})
                    records.append(
                        ItemOutcomeRecord(
                            item_key=item_key, init_xy=init_xy, route="exception",
                            initial_label_id=det.label_id, final_label_id=det.label_id,
                            category=None, target_zone=None,
                            flipped_attempted=False, flip_succeeded=False, placed_in_zone=False,
                            exception_reason=reason,
                        )
                    )
                    continue

                self._handle_single_item(
                    det, idx, t_obs, active[1:], records, exceptions, paused_items, frame_cb=frame_cb
                )
                idx += 1

            total_det = len(records)
            ep_ok = len(records) > 0

        # Final 1.0 s settle before reporting
        self.current_phase = "settle"
        for _ in range(int(round(1.0 / self.dt))):
            self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)

        direct_cnt = sum(1 for r in records if r.route == "direct_sort")
        flip_cnt = sum(1 for r in records if r.route == "flipped_and_sorted")
        exc_cnt = sum(1 for r in records if r.route == "exception")
        return MultiItemEpisodeResult(
            total_detected=total_det,
            sorted_count=direct_cnt + flip_cnt,
            direct_sorted_count=direct_cnt,
            flipped_sorted_count=flip_cnt,
            exception_count=exc_cnt,
            sim_duration_s=round(float(self.data.time), 2),
            success=ep_ok,
            records=records,
            exceptions=exceptions,
        )

    def _handle_single_item(
        self,
        det: DetectedItem,
        idx: int,
        t_obs: float,
        other_active: list[DetectedItem],
        records: list[ItemOutcomeRecord],
        exceptions: list[dict[str, Any]],
        paused_items: list[tuple[float, float, float]],
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> None:
        """Executes Detect -> Direct Sort / Flip -> Re-inspect -> Sort / Exception for one item."""
        item_key = f"detected_item_{idx}"
        init_xy = (round(det.x_m, 4), round(det.y_m, 4))
        other_timed = [(o, t_obs) for o in other_active]

        # --- Branch 1: Visible face already has a recognizable Label ---
        if det.label_present:
            cat, zone, map_reason = self._resolve_label_mapping(det.label_id, det.failure_reason)
            if zone is not None:
                self.current_phase = f"direct_sort:{zone}"
                placed, pick_reason = self._pick_and_place_to_zone(det, zone, t_obs=t_obs, frame_cb=frame_cb)
                if placed:
                    records.append(
                        ItemOutcomeRecord(
                            item_key=item_key,
                            init_xy=init_xy,
                            route="direct_sort",
                            initial_label_id=det.label_id,
                            final_label_id=det.label_id,
                            category=cat,
                            target_zone=zone,
                            flipped_attempted=False,
                            flip_succeeded=False,
                            placed_in_zone=True,
                        )
                    )
                    return
                map_reason = pick_reason

            # Label present but unrecognized or unmapped or grasp lost -> Exception
            paused_items.append((det.x_m, det.y_m, t_obs))
            exceptions.append({"item_key": item_key, "init_xy": init_xy, "reason": map_reason, "label_id": det.label_id})
            records.append(
                ItemOutcomeRecord(
                    item_key=item_key, init_xy=init_xy, route="exception",
                    initial_label_id=det.label_id, final_label_id=det.label_id,
                    category=cat, target_zone=zone,
                    flipped_attempted=False, flip_succeeded=False, placed_in_zone=False,
                    exception_reason=map_reason,
                )
            )
            return

        # --- Branch 2: No Label on visible face -> Flip 180 deg & Re-inspect ---
        self.current_phase = "flip_180"
        flip_ok, rx, ry, flip_msg = self._flip_item_180(det, t_obs=t_obs, other_dets=other_timed, frame_cb=frame_cb)
        t_after_flip = self.last_action_time
        if not flip_ok:
            paused_items.append((rx, ry, t_after_flip))
            exceptions.append({"item_key": item_key, "init_xy": init_xy, "reason": flip_msg, "label_id": None})
            records.append(
                ItemOutcomeRecord(
                    item_key=item_key, init_xy=init_xy, route="exception",
                    initial_label_id=None, final_label_id=None,
                    category=None, target_zone=None,
                    flipped_attempted=True, flip_succeeded=False, placed_in_zone=False,
                    exception_reason=flip_msg,
                )
            )
            return

        # Re-capture overhead image after placement settled and locate the same item
        ry_est_cap = float(ry + self.belt_vy_est * (float(self.data.time) - t_after_flip))
        dets_after = self._observe_belt(
            classify=True,
            classify_near_xy=(rx, ry_est_cap),
            paused_items=paused_items,
            frame_cb=frame_cb,
        )
        t_re = self.last_obs_time
        ry_pred = float(ry + self.belt_vy_est * (t_re - t_after_flip))
        candidates = [
            d for d in dets_after
            if (not self._is_paused_item(d, t_re, paused_items)) and np.hypot(d.x_m - rx, d.y_m - ry_pred) < 0.10
        ]
        if not candidates:
            paused_items.append((rx, ry_pred, t_re))
            reason = "reinspection_item_lost_after_flip"
            exceptions.append({"item_key": item_key, "init_xy": init_xy, "reason": reason, "label_id": None})
            records.append(
                ItemOutcomeRecord(
                    item_key=item_key, init_xy=init_xy, route="exception",
                    initial_label_id=None, final_label_id=None,
                    category=None, target_zone=None,
                    flipped_attempted=True, flip_succeeded=True, placed_in_zone=False,
                    exception_reason=reason,
                )
            )
            return

        det_re = min(candidates, key=lambda d: np.hypot(d.x_m - rx, d.y_m - ry_pred))
        cat, zone, map_reason = self._resolve_label_mapping(det_re.label_id, det_re.failure_reason)
        if det_re.label_present and zone is not None:
            y_re_now = float(det_re.y_m + self.belt_vy_est * (float(self.data.time) - t_re))
            if abs(self.belt_vy_est) >= 1e-3 and y_re_now < -0.175:
                map_reason = "post_flip_exited_workspace"
            else:
                self.current_phase = f"post_flip_sort:{zone}"
                placed, pick_reason = self._pick_and_place_to_zone(det_re, zone, t_obs=t_re, frame_cb=frame_cb)
                if placed:
                    records.append(
                        ItemOutcomeRecord(
                            item_key=item_key,
                            init_xy=init_xy,
                            route="flipped_and_sorted",
                            initial_label_id=None,
                            final_label_id=det_re.label_id,
                            category=cat,
                            target_zone=zone,
                            flipped_attempted=True,
                            flip_succeeded=True,
                            placed_in_zone=True,
                        )
                    )
                    return
                map_reason = pick_reason

        # --- Branch 3: Exception (re-inspection failed or unmapped Label/zone) ---
        paused_items.append((det_re.x_m, det_re.y_m, t_re))
        reason = f"post_flip_{map_reason}"
        exceptions.append({"item_key": item_key, "init_xy": init_xy, "reason": reason, "label_id": det_re.label_id})
        records.append(
            ItemOutcomeRecord(
                item_key=item_key, init_xy=init_xy, route="exception",
                initial_label_id=None, final_label_id=det_re.label_id,
                category=cat, target_zone=zone,
                flipped_attempted=True, flip_succeeded=True, placed_in_zone=False,
                exception_reason=reason,
            )
        )


SequenceLike = Any
