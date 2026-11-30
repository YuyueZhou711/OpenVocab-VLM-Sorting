"""Unprivileged sim-to-real controller for paper-cup pick-and-invert."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from litearm_sim2real.config_cal import CalibrationBundle, load_calibration_bundle
from litearm_sim2real.constants import (
    ARM_JOINTS,
    CONTROL_PERIOD_S,
    DEFAULT_CONFIG_DIR,
    GOAL_POSITION_KEYS,
    GRIPPER_JOINT,
    JOINT_POSITION_KEYS,
    JOINTS,
    OVERHEAD_CAM,
    OVERHEAD_CAM_DEPTH,
    PARK_Q,
)
from litearm_sim2real.cup_perception import CupDetection, localize_cup_rgbd
from litearm_sim2real.safety import LiteArmSafetyAndIk


def _smoothstep_cos(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 0.5 * (1.0 - float(np.cos(np.pi * u)))


def _make_side_rot(phi_rad: float, roll_rad: float) -> np.ndarray:
    """Orientation where pad_tcp +Z points horizontally at yaw `phi`, and +X starts UP (+Z_base) before roll."""
    z_ax = np.array([np.cos(phi_rad), np.sin(phi_rad), 0.0], dtype=np.float64)
    x_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    y_ax = np.cross(z_ax, x_ax)
    r0 = np.column_stack([x_ax, y_ax, z_ax])
    return r0 @ Rotation.from_euler("z", roll_rad).as_matrix()


@dataclass(frozen=True)
class CupInvertPlan:
    """Pre-validated joint trajectory plan for picking & inverting a cup."""

    detection: CupDetection
    place_xy: tuple[float, float]
    phi_rad: float
    roll_sign: float
    grip_norm_closed: float
    q_pre: np.ndarray
    q_grasp: np.ndarray
    q_lift: np.ndarray
    q_flip_waypoints: tuple[np.ndarray, ...]
    q_above_place: np.ndarray
    q_place: np.ndarray
    q_retract: np.ndarray
    q_lift_waypoints: tuple[np.ndarray, ...] = ()
    q_approach_waypoints: tuple[np.ndarray, ...] = ()


class CupInvertController:
    """Drives any LiteArm+D435i DeviceLayer (sim or real) through cup pick & invert."""

    def __init__(
        self,
        *,
        mode: str = "sim",
        config_dir: str | Any = DEFAULT_CONFIG_DIR,
        place_offset_xy: tuple[float, float] = (0.12, 0.0),
        dt_s: float = CONTROL_PERIOD_S,
        sam3_url: str | None = None,
        sam3_prompts: Sequence[str] = ("white paper cup", "paper cup", "upside down cup"),
    ) -> None:
        self.mode = str(mode)
        self.cal: CalibrationBundle = load_calibration_bundle(config_dir)
        self.cam_cal = (
            self.cal.camera.without_scale_drift()
            if self.mode == "sim"
            else self.cal.camera
        )
        self.safety = LiteArmSafetyAndIk(
            mount_plane=self.cal.mount_plane,
            table_z_m=self.cal.table_z_m,
        )
        self.place_offset_xy = tuple(float(v) for v in place_offset_xy)
        self.dt_s = float(dt_s)
        self.sam3_prompts = tuple(str(p) for p in sam3_prompts)
        self.sam3_client = None
        if sam3_url:
            from conveyor_sorting.perception.sam3_client import SAM3RemoteClient

            self.sam3_client = SAM3RemoteClient(sam3_url, encode_fmt="png")
        self._last_meas: Mapping[str, Any] = {}
        self._last_q_cmd: np.ndarray | None = None
        self._ticks = 0

    def _read_q_arm(self, meas: Mapping[str, Any]) -> np.ndarray:
        return np.array([float(meas[JOINT_POSITION_KEYS[j]]) for j in ARM_JOINTS], dtype=np.float64)

    def _read_gripper(self, meas: Mapping[str, Any]) -> float:
        return float(meas[JOINT_POSITION_KEYS[GRIPPER_JOINT]])

    def _cmd_dict(self, q_arm: Sequence[float], grip_norm: float) -> dict[str, np.ndarray]:
        cmd = {
            GOAL_POSITION_KEYS[j]: np.float32(q_arm[i])
            for i, j in enumerate(ARM_JOINTS)
        }
        cmd[GOAL_POSITION_KEYS[GRIPPER_JOINT]] = np.float32(np.clip(grip_norm, 0.0, 1.0))
        return cmd

    def _move_joint_segment(
        self,
        dl: Any,
        q_target: np.ndarray,
        grip_start: float,
        grip_end: float,
        duration_s: float,
    ) -> Mapping[str, Any]:
        q_start = (
            self._last_q_cmd.copy()
            if self._last_q_cmd is not None
            else self._read_q_arm(self._last_meas)
        )
        max_delta = float(np.max(np.abs(q_target - q_start)))
        # Keep real-arm joint velocity <= ~0.85 rad/s so tracking lag stays well below max_step_rad
        eff_duration_s = max(float(duration_s), max_delta / 0.85)
        n_steps = max(2, int(round(eff_duration_s / self.dt_s)))
        meas = self._last_meas
        for k in range(1, n_steps + 1):
            u = _smoothstep_cos(k / n_steps)
            q_cmd = (1.0 - u) * q_start + u * q_target
            g_cmd = (1.0 - u) * grip_start + u * grip_end
            meas = dl.step(self._cmd_dict(q_cmd, g_cmd))
            self._last_meas = meas
            self._last_q_cmd = q_cmd.copy()
            self._ticks += 1
        return meas

    def _hold(
        self,
        dl: Any,
        q_arm: np.ndarray,
        grip_norm: float,
        duration_s: float,
    ) -> Mapping[str, Any]:
        n_steps = max(1, int(round(duration_s / self.dt_s)))
        meas = self._last_meas
        cmd = self._cmd_dict(q_arm, grip_norm)
        for _ in range(n_steps):
            meas = dl.step(cmd)
            self._last_meas = meas
            self._last_q_cmd = np.asarray(q_arm, dtype=np.float64).copy()
            self._ticks += 1
        return meas

    def _wait_fresh_camera_step(self, dl: Any, q_hold: np.ndarray, grip_norm: float) -> Mapping[str, Any]:
        """Advances enough ticks for 10 Hz camera refresh and validates non-frozen RGB."""
        prev_rgb = np.array(self._last_meas[OVERHEAD_CAM], copy=True)
        meas = self._hold(dl, q_hold, grip_norm, 0.14)
        cur_rgb = np.asarray(meas[OVERHEAD_CAM])
        if cur_rgb.shape != prev_rgb.shape or np.all(cur_rgb == 0):
            raise RuntimeError("Overhead camera produced empty frame")
        return meas

    def plan_for_detection(self, det: CupDetection) -> CupInvertPlan:
        """Computes & safety-checks the 7-DoF pick -> lift -> 180° flip -> inverted place path."""
        cx, cy = float(det.center_base[0]), float(det.center_base[1])
        z_tbl = float(det.table_z_m)
        h_cup = float(np.clip(det.height_m, 0.065, 0.130))
        h_grasp = 0.58 * h_cup
        z_comp = 0.008 if self.mode == "real" else 0.0
        z_grasp = z_tbl + h_grasp + z_comp
        z_lift = z_grasp + 0.135

        # Choose placement point safely inside camera/arm workspace
        px = float(np.clip(cx + self.place_offset_xy[0], -0.18, 0.18))
        py = float(np.clip(cy + self.place_offset_xy[1], 0.22, 0.35))
        if np.hypot(px - cx, py - cy) < 0.08:
            px = float(cx - 0.12 if cx > 0.0 else cx + 0.12)
        # Cup rim sits (h_cup - h_grasp) below pad_tcp once inverted 180 deg
        z_place = z_tbl + (h_cup - h_grasp) + 0.002 + z_comp

        phi_radial = float(np.arctan2(cy, max(1e-4, cx) if abs(cx) < 1e-4 else cx))
        candidate_phis = [phi_radial + d for d in (0.0, 0.35, -0.35, 0.7, -0.7)]

        # Target pinch width slightly narrower than perceived diameter for firm friction hold
        grip_norm_closed = float(np.clip((det.diameter_m - 0.015) / 0.085, 0.18, 0.70))

        for phi in candidate_phis:
            dir_xy = np.array([np.cos(phi), np.sin(phi)], dtype=np.float64)
            p_pre = np.array([cx - 0.095 * dir_xy[0], cy - 0.095 * dir_xy[1], z_grasp])
            p_grasp = np.array([cx, cy, z_grasp])
            p_lift = np.array([cx, cy, z_lift])
            p_above_place = np.array([px, py, z_lift])
            p_place = np.array([px, py, z_place])
            p_retract = np.array([px - 0.095 * dir_xy[0], py - 0.095 * dir_xy[1], z_place])

            j1_aim = float(np.arctan2(-cx, max(0.05, cy)))
            seed_candidates: list[np.ndarray | None] = [
                np.clip(
                    np.array([j1_aim, 0.45, 0.0, -1.65, j5_s, -0.45, j7_s], dtype=np.float64),
                    self.safety.q_min,
                    self.safety.q_max,
                )
                for j5_s in (-1.2, 0.0, 1.2)
                for j7_s in (-1.1, 1.1)
            ]
            seed_candidates.append(None)  # fallback to solve_se3_ik multi-seed solver
            for seed in seed_candidates:
                    try:
                        r0 = _make_side_rot(phi, 0.0)
                        q_pre = self.safety.solve_se3_ik(
                            p_pre,
                            r0,
                            q_seed=seed,
                            max_iters=140 if seed is None else 100,
                            only_given_seed=(seed is not None),
                        )
                        q_approach = []
                        q_prev_a = q_pre
                        for alpha in (1.0 / 3.0, 2.0 / 3.0, 1.0):
                            p_a = (1.0 - alpha) * p_pre + alpha * p_grasp
                            q_a = self.safety.solve_se3_ik(
                                p_a, r0, q_seed=q_prev_a, q_posture=q_prev_a, max_iters=80, only_given_seed=True
                            )
                            if self.safety.check_path_safe(q_prev_a, q_a, steps=6) is not None:
                                raise ValueError("Approach segment safety failure")
                            if float(np.max(np.abs(q_a - q_prev_a))) > 0.65:
                                raise ValueError("Approach branch jump")
                            q_approach.append(q_a)
                            q_prev_a = q_a
                        q_grasp = q_approach[-1]
                        # Multi-step Cartesian vertical lift to prevent elbow/wrist branch jumps
                        q_lifts = []
                        q_prev_l = q_grasp
                        for z_wp in np.linspace(z_grasp, z_lift, 5)[1:]:
                            q_l = self.safety.solve_se3_ik(
                                np.array([cx, cy, float(z_wp)]),
                                r0,
                                q_seed=q_prev_l,
                                q_posture=q_prev_l,
                                max_iters=80,
                                only_given_seed=True,
                            )
                            if self.safety.check_path_safe(q_prev_l, q_l, steps=6) is not None:
                                raise ValueError("Lift segment safety failure")
                            if float(np.max(np.abs(q_l - q_prev_l))) > 0.55:
                                raise ValueError("Lift branch jump")
                            q_lifts.append(q_l)
                            q_prev_l = q_l
                        q_lift = q_lifts[-1]
                    except ValueError:
                        continue

                    for sgn in (-1.0, 1.0):
                        try:
                            q_flips = []
                            q_cur = q_lift
                            for ang in np.linspace(0.0, sgn * np.pi, 9)[1:]:
                                q_nxt = self.safety.solve_se3_ik(
                                    p_lift, _make_side_rot(phi, float(ang)), q_seed=q_cur, max_iters=80, only_given_seed=True
                                )
                                if self.safety.check_path_safe(q_cur, q_nxt, steps=6) is not None:
                                    raise ValueError("Flip segment safety failure")
                                q_flips.append(q_nxt)
                                q_cur = q_nxt
                            r_inv = _make_side_rot(phi, sgn * np.pi)
                            q_above_place = self.safety.solve_se3_ik(p_above_place, r_inv, q_seed=q_cur, max_iters=80, only_given_seed=True)
                            q_place = self.safety.solve_se3_ik(p_place, r_inv, q_seed=q_above_place, max_iters=80, only_given_seed=True)
                            q_retract = self.safety.solve_se3_ik(p_retract, r_inv, q_seed=q_place, max_iters=80, only_given_seed=True)
                            for a, b in ((q_cur, q_above_place), (q_above_place, q_place), (q_place, q_retract)):
                                if self.safety.check_path_safe(a, b, steps=8) is not None:
                                    raise ValueError("Place/retract path safety failure")
                            return CupInvertPlan(
                                detection=det,
                                place_xy=(px, py),
                                phi_rad=float(phi),
                                roll_sign=float(sgn),
                                grip_norm_closed=grip_norm_closed,
                                q_pre=q_pre,
                                q_grasp=q_grasp,
                                q_lift=q_lift,
                                q_flip_waypoints=tuple(q_flips),
                                q_above_place=q_above_place,
                                q_place=q_place,
                                q_retract=q_retract,
                                q_lift_waypoints=tuple(q_lifts),
                                q_approach_waypoints=tuple(q_approach),
                            )
                        except ValueError:
                            continue

        raise RuntimeError(
            f"No collision-free 180° flip trajectory found for cup at {np.round(det.center_base, 4).tolist()}"
        )

    def run(self, dl: Any) -> dict[str, Any]:
        """Executes full unprivileged perception + pick-and-invert sequence on `dl`."""
        meas = dl.begin_stepping()
        self._last_meas = meas
        self._last_q_cmd = self._read_q_arm(meas)
        self._ticks = 0

        # 1. Move to folded park pose clear of camera FOV and capture observation
        q_park = self.cal.home_q
        self._move_joint_segment(dl, q_park, self._read_gripper(meas), 1.0, 0.8)
        meas = self._wait_fresh_camera_step(dl, q_park, 1.0)

        rgb = np.asarray(meas[OVERHEAD_CAM], dtype=np.uint8)
        depth = np.asarray(meas[OVERHEAD_CAM_DEPTH], dtype=np.float32)
        det = localize_cup_rgbd(
            rgb,
            depth,
            self.cam_cal,
            sam3_client=self.sam3_client,
            prompts=self.sam3_prompts,
            safety=self.safety,
            q_arm=self._read_q_arm(meas),
            gripper_norm=1.0,
            nominal_table_z_m=self.cal.table_z_m,
        )
        if det is None:
            return {"status": "abort", "fault": "cup_not_detected"}

        plan = self.plan_for_detection(det)

        # 2. Approach -> gentle pinch -> lift
        self._move_joint_segment(dl, plan.q_pre, 1.0, 1.0, 1.6)
        self._hold(dl, plan.q_pre, 1.0, 0.30)
        approach_wps = plan.q_approach_waypoints or (plan.q_grasp,)
        for q_aw in approach_wps:
            self._move_joint_segment(dl, q_aw, 1.0, 1.0, 0.95)
        self._move_joint_segment(dl, plan.q_grasp, 1.0, plan.grip_norm_closed, 0.85)
        self._hold(dl, plan.q_grasp, plan.grip_norm_closed, 0.45)
        lift_wps = plan.q_lift_waypoints or (plan.q_lift,)
        for q_lw in lift_wps:
            self._move_joint_segment(dl, q_lw, plan.grip_norm_closed, plan.grip_norm_closed, 0.35)

        # 3. 180-degree wrist inversion in free air
        for q_wp in plan.q_flip_waypoints:
            self._move_joint_segment(dl, q_wp, plan.grip_norm_closed, plan.grip_norm_closed, 0.35)

        # 4. Translate above placement spot -> descend -> release -> retract horizontally
        self._move_joint_segment(
            dl, plan.q_above_place, plan.grip_norm_closed, plan.grip_norm_closed, 1.0
        )
        self._move_joint_segment(
            dl, plan.q_place, plan.grip_norm_closed, plan.grip_norm_closed, 1.1
        )
        self._move_joint_segment(dl, plan.q_place, plan.grip_norm_closed, 1.0, 0.6)
        self._hold(dl, plan.q_place, 1.0, 0.2)
        self._move_joint_segment(dl, plan.q_retract, 1.0, 1.0, 0.8)

        # 5. Lift back cleanly and park in robot_home
        q_retract_up = plan.q_retract.copy()
        q_retract_up[1] -= 0.25
        q_retract_up = np.clip(q_retract_up, self.safety.q_min, self.safety.q_max)
        if self.safety.check_joints_safe(q_retract_up) is None:
            self._move_joint_segment(dl, q_retract_up, 1.0, 1.0, 0.6)
        self._move_joint_segment(dl, q_park, 1.0, 1.0, 1.5)
        meas_final = self._wait_fresh_camera_step(dl, q_park, 1.0)

        # Post-release unprivileged visual check on tabletop
        det_after = localize_cup_rgbd(
            np.asarray(meas_final[OVERHEAD_CAM], dtype=np.uint8),
            np.asarray(meas_final[OVERHEAD_CAM_DEPTH], dtype=np.float32),
            self.cam_cal,
            sam3_client=self.sam3_client,
            prompts=self.sam3_prompts,
            safety=self.safety,
            q_arm=self._read_q_arm(meas_final),
            gripper_norm=1.0,
            nominal_table_z_m=self.cal.table_z_m,
        )
        if det_after is None:
            return {"status": "abort", "fault": "post_place_cup_missing"}
        return {"status": "done", "fault": ""}
