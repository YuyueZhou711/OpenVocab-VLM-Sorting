"""Closed-loop RGB-guided moving-belt dynamic pick-and-place controller for YAM Pro."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional
import mujoco
import numpy as np

from conveyor_sorting.robotics_plugin import add_skill_scripts
from conveyor_sorting.simulation.scene_builder import SceneConfig
from conveyor_sorting.perception.rgb import (
    BeltCookieTracker,
    TrackedCookie,
    build_robot_mask_from_fk,
    camera_intrinsics,
    camera_world_pose_opencv,
    detect_cookies_on_belt,
)

add_skill_scripts("i2rt-yam-ik", "yam_ik.py")
from yam_ik import YamIk


def _smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _minimum_jerk(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


@dataclass
class RunMetrics:
    total_cookies: int
    placed_cookies: int
    success: bool
    sim_duration_s: float
    details: list[dict] = field(default_factory=list)
    belt_vy_est_mps: float = 0.0
    abort_reason: str = ""


class MovingBeltSorter:
    """Perception-driven YAM Pro controller that tracks moving cookies and sorts them into boxes.

    Strictly avoids reading privileged simulation object states (`mj_data.xpos` of cookies)
    inside control decisions; relies solely on joint encoders and overhead RGB frames.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cfg: SceneConfig,
        ik: YamIk | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.cfg = cfg
        self.ik = ik if ik is not None else YamIk(arm_type="yam_pro", gripper_type="linear_4310")

        self.belt_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "conveyor_belt_slide")])
        self.belt_dof = int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "conveyor_belt_slide")])
        self.belt_act = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_conveyor_belt"))

        self.over_cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_camera"))
        self.over_w, self.over_h = 960, 720
        self.over_k = camera_intrinsics(model, self.over_cam_id, self.over_w, self.over_h)
        self.over_renderer = mujoco.Renderer(model, height=self.over_h, width=self.over_w)
        self.dt = float(model.opt.timestep)
        self.finger_open = 0.0475
        self.finger_close = 0.0

        # Placement slots inside the 15.5x15.5 cm interior of each box (avoid collisions when >=2 cookies placed)
        # Note cookies are 8.6 cm (X) x 6.6 cm (Y), so separating slots in Y by >= 7.2 cm lets 2 sit side-by-side flat on z=0.018!
        self.box_slots_orange = [
            (cfg.box_orange_center[0], cfg.box_orange_center[1] + 0.036),
            (cfg.box_orange_center[0], cfg.box_orange_center[1] - 0.036),
            (cfg.box_orange_center[0], cfg.box_orange_center[1]),
        ]
        self.box_slots_brown = [
            (cfg.box_brown_center[0], cfg.box_brown_center[1] - 0.036),
            (cfg.box_brown_center[0], cfg.box_brown_center[1] + 0.036),
            (cfg.box_brown_center[0], cfg.box_brown_center[1]),
        ]
        self.placed_counts = {"orange": 0, "brown": 0}

        # Park pose keeps arm over table/boxes clear of overhead belt view
        self.q_park = self.ik.solve(
            self.ik.make_topdown_grasp_pose(0.185, -0.025, 0.175, obj_yaw_rad=0.0, tilt_deg=0.0)
        )
        self.q_cmd_prev = self.q_park.copy()

        # Perception tracker
        self.tracker = BeltCookieTracker(initial_vy_mps=cfg.belt_speed_y)
        self.last_percept_t = -1.0
        self.percept_period_s = 0.10

    def reset_to_park(self) -> None:
        self.data.qpos[:6] = self.q_park
        self.data.qpos[6] = self.finger_open
        self.data.qpos[7] = self.finger_open
        self.data.ctrl[:6] = self.q_park
        self.data.ctrl[6] = self.finger_open
        self.q_cmd_prev = self.q_park.copy()
        mujoco.mj_forward(self.model, self.data)

    def _observe_overhead(self) -> None:
        t_now = float(self.data.time)
        if t_now - self.last_percept_t < self.percept_period_s - 1e-9:
            return
        self.last_percept_t = t_now
        self.over_renderer.update_scene(self.data, camera="overhead_camera")
        rgb = self.over_renderer.render()
        t_wc = camera_world_pose_opencv(self.data, self.over_cam_id)
        rmask = build_robot_mask_from_fk(
            self.ik.model,
            self.ik.data,
            self.data.qpos[:6],
            float(self.data.qpos[6]),
            self.over_k,
            t_wc,
            self.over_w,
            self.over_h,
            radius_pad_m=0.026,
        )
        dets = detect_cookies_on_belt(
            rgb,
            self.over_k,
            t_wc,
            belt_x_range=(self.cfg.conveyor_x - 0.075, self.cfg.conveyor_x + 0.075),
            belt_y_range=(-self.cfg.conveyor_half_len_y + 0.03, self.cfg.conveyor_half_len_y - 0.03),
            z_plane_m=self.cfg.conveyor_top_z + self.cfg.cookie_h * 0.5,
            robot_mask=rmask,
        )
        self.tracker.update(dets, t_now)
        self.tracker.prune_exited(t_now, min_y=-0.38)

    def _step_sim(
        self,
        q_arm_target: np.ndarray,
        finger_target: float,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
        observe: bool = True,
    ) -> None:
        self.data.ctrl[:6] = q_arm_target
        self.data.ctrl[6] = float(np.clip(finger_target, self.finger_close, self.finger_open))
        # Treadmill belt surface velocity boundary condition
        self.data.qpos[self.belt_qadr] = 0.0
        self.data.qvel[self.belt_dof] = self.cfg.belt_speed_y
        self.data.ctrl[self.belt_act] = self.cfg.belt_speed_y
        mujoco.mj_step(self.model, self.data)
        self.q_cmd_prev = q_arm_target.copy()
        if observe:
            self._observe_overhead()
        if frame_cb is not None:
            frame_cb(self.data)

    def _move_joint_smooth(
        self,
        q_goal: np.ndarray,
        duration_s: float,
        finger_target: float,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> None:
        q_start = self.q_cmd_prev.copy()
        steps = max(1, int(round(duration_s / self.dt)))
        for s in range(1, steps + 1):
            u = _minimum_jerk(s / steps)
            q_cmd = (1.0 - u) * q_start + u * q_goal
            self._step_sim(q_cmd, finger_target, frame_cb=frame_cb)

    def _solve_cartesian(
        self,
        x: float,
        y: float,
        z: float,
        yaw_rad: float = 0.0,
        tilt_deg: float = 0.0,
        q_seed: np.ndarray | None = None,
    ) -> np.ndarray:
        pose = self.ik.make_topdown_grasp_pose(x, y, z, obj_yaw_rad=yaw_rad, tilt_deg=tilt_deg)
        seed = self.q_cmd_prev if q_seed is None else q_seed
        return self.ik.solve(pose, q_seed=seed, max_iters=180)

    def _select_next_cookie(self, t_now: float) -> TrackedCookie | None:
        """Selects the most downstream tracked cookie that has >=1 observation and is reachable."""
        candidates: list[tuple[float, TrackedCookie]] = []
        for tr in self.tracker.tracks.values():
            if tr.hits < 2 and t_now > 0.25:
                continue
            _, y_pred = tr.predict_xy(t_now)
            # Only intercept cookies between y = -0.14 and +0.42
            if -0.14 <= y_pred <= 0.42:
                candidates.append((y_pred, tr))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def run_episode(
        self,
        max_time_s: float = 22.0,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> RunMetrics:
        """Runs the full dynamic sorting episode until all belt cookies are sorted or timeout."""
        self.reset_to_park()
        # Initial observation burst (0.35s) to acquire tracks and belt speed estimate
        init_steps = int(round(0.35 / self.dt))
        for _ in range(init_steps):
            self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)

        pick_z = self.cfg.conveyor_top_z + 0.011  # 0.079 m: distal pads clamp cleanly across the 6.6cm cookie waist
        hover_z = self.cfg.conveyor_top_z + self.cfg.cookie_h + 0.056  # ~0.152 m: safely clears cookie top (0.096) during fast XY approach
        lift_z = 0.156

        idle_since_t: float | None = None
        while float(self.data.time) < max_time_s:
            t_now = float(self.data.time)
            tr = self._select_next_cookie(t_now)
            if tr is None:
                # Hold park & observe; if no cookies remain on belt for 1.8s, check done
                if not self.tracker.tracks:
                    if idle_since_t is None:
                        idle_since_t = t_now
                    elif t_now - idle_since_t > 1.8:
                        break
                else:
                    idle_since_t = None
                self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)
                continue

            idle_since_t = None
            tx, ty_now = tr.predict_xy(t_now)

            # Wait briefly if cookie is still upstream (> +0.20 m) so we intercept in YAM Pro sweet spot y <= +0.16
            if ty_now > 0.21:
                self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)
                continue

            # Clamp yaw near 0 if cookie is nearly aligned across belt (keeps jaws across narrow width)
            jaw_yaw = float(np.arctan2(np.sin(tr.yaw_rad), np.cos(tr.yaw_rad)))
            if abs(jaw_yaw) > np.pi * 0.5:
                jaw_yaw = float(np.arctan2(np.sin(jaw_yaw + np.pi), np.cos(jaw_yaw + np.pi)))
            jaw_yaw = float(np.clip(jaw_yaw, -0.45, 0.45))

            # --- Phase 1: Move to predicted pre-grasp hover over moving cookie ---
            # Keep cycle crisp (~2.2s per cookie) so even tightly spaced cookies at 0.06 m/s never slip past y=-0.15!
            t_approach = 0.42
            t_descend = 0.28
            t_close = 0.26
            # Target hover point where cookie will be at end of approach
            x_hover, y_hover = tr.predict_xy(t_now + t_approach)
            y_hover = float(np.clip(y_hover, -0.15, 0.21))
            q_hover = self._solve_cartesian(x_hover, y_hover, hover_z, yaw_rad=jaw_yaw)
            self._move_joint_smooth(q_hover, t_approach, self.finger_open, frame_cb=frame_cb)

            # Re-query latest RGB-updated track prediction right after approach!
            tr_latest = self.tracker.tracks.get(tr.track_id, tr)
            jaw_yaw = float(np.arctan2(np.sin(tr_latest.yaw_rad), np.cos(tr_latest.yaw_rad)))
            if abs(jaw_yaw) > np.pi * 0.5:
                jaw_yaw = float(np.arctan2(np.sin(jaw_yaw + np.pi), np.cos(jaw_yaw + np.pi)))
            jaw_yaw = float(np.clip(jaw_yaw, -0.45, 0.45))

            # --- Phase 2: Dynamically track belt velocity while descending smoothly from hover_z -> pick_z ---
            t_desc_start = float(self.data.time)
            desc_steps = max(1, int(round(t_descend / self.dt)))
            q_seed = self.q_cmd_prev.copy()
            # Re-solve IK every 5 physics steps (100 Hz) with small lead time (0.04s) for servo phase lag
            q_track = q_seed
            x_cur, y_cur = tr_latest.predict_xy(t_desc_start)
            for s in range(1, desc_steps + 1):
                u = _minimum_jerk(s / desc_steps)
                z_cur = hover_z + u * (pick_z - hover_z)
                if s % 5 == 1 or s == desc_steps:
                    x_cur, y_cur = tr_latest.predict_xy(t_desc_start + s * self.dt + 0.04)
                    y_cur = float(np.clip(y_cur, -0.17, 0.22))
                    q_track = self._solve_cartesian(x_cur, y_cur, z_cur, yaw_rad=jaw_yaw, q_seed=q_seed)
                    q_seed = q_track
                self._step_sim(q_track, self.finger_open, frame_cb=frame_cb)

            # --- Phase 3: Synchronous belt-tracking gripper closure ---
            close_steps = max(1, int(round(t_close / self.dt)))
            t_close_start = float(self.data.time)
            for s in range(1, close_steps + 1):
                if s % 5 == 1 or s == close_steps:
                    x_cur, y_cur = tr_latest.predict_xy(t_close_start + s * self.dt + 0.025)
                    y_cur = float(np.clip(y_cur, -0.18, 0.22))
                    q_track = self._solve_cartesian(x_cur, y_cur, pick_z, yaw_rad=jaw_yaw, q_seed=q_seed)
                    q_seed = q_track
                u_grip = _smoothstep(s / min(close_steps, int(round(0.20 / self.dt))))
                # Drive smoothly to 0.015m squeeze target (tight firm grip on 6.6cm pillow without over-crushing)
                f_cmd = self.finger_open - u_grip * (self.finger_open - 0.012)
                self._step_sim(q_track, f_cmd, frame_cb=frame_cb)

            # Check grasp success from joint7 finger encoder:
            held_gap = float(self.data.qpos[6])
            if held_gap < 0.018:
                q_ret = self._solve_cartesian(x_cur, y_cur, hover_z, yaw_rad=jaw_yaw, q_seed=q_seed)
                self._move_joint_smooth(q_ret, 0.22, self.finger_open, frame_cb=frame_cb)
                self.tracker.drop_track(tr.track_id)
                self._move_joint_smooth(self.q_park, 0.30, self.finger_open, frame_cb=frame_cb)
                continue

            # Pick confirmed: drop track from belt queue
            cookie_kind = tr.kind
            self.tracker.drop_track(tr.track_id)

            # --- Phase 4: Lift straight up while keeping firm grip ---
            x_lift, y_lift = tr_latest.predict_xy(float(self.data.time))
            y_lift = float(np.clip(y_lift, -0.18, 0.22))
            q_lift = self._solve_cartesian(x_lift, y_lift, lift_z, yaw_rad=jaw_yaw, q_seed=q_seed)
            self._move_joint_smooth(q_lift, 0.26, 0.012, frame_cb=frame_cb)

            # --- Phase 5: Transit to matching cardboard box slot ---
            if cookie_kind == "orange":
                slot_idx = min(self.placed_counts["orange"], len(self.box_slots_orange) - 1)
                bx, by = self.box_slots_orange[slot_idx]
            else:
                slot_idx = min(self.placed_counts["brown"], len(self.box_slots_brown) - 1)
                bx, by = self.box_slots_brown[slot_idx]

            q_box_hover = self._solve_cartesian(bx, by, lift_z, yaw_rad=0.0, q_seed=q_lift)
            self._move_joint_smooth(q_box_hover, 0.48, 0.012, frame_cb=frame_cb)

            # Lower gently into box cavity (if placing 3rd cookie in box, drop slightly higher at z=0.068)
            drop_z = 0.068 if slot_idx >= 2 else 0.045
            q_box_drop = self._solve_cartesian(bx, by, drop_z, yaw_rad=0.0, q_seed=q_box_hover)
            self._move_joint_smooth(q_box_drop, 0.26, 0.012, frame_cb=frame_cb)

            # Open gripper over 0.12s, then settle 0.12s
            for s_o in range(1, int(round(0.24 / self.dt)) + 1):
                f_open_cmd = 0.012 + _smoothstep(s_o / int(round(0.12 / self.dt))) * (self.finger_open - 0.012)
                self._step_sim(q_box_drop, f_open_cmd, frame_cb=frame_cb)

            self.placed_counts[cookie_kind] += 1

            # Lift straight up out of box cleanly BEFORE moving laterally or returning to park!
            self._move_joint_smooth(q_box_hover, 0.26, self.finger_open, frame_cb=frame_cb)
            if self._select_next_cookie(float(self.data.time)) is None:
                self._move_joint_smooth(self.q_park, 0.26, self.finger_open, frame_cb=frame_cb)

        # Return to park and let everything settle for 1.0 s before final physical evaluation
        # Check whether fingers accidentally retained anything (if open failed), ensure full open
        self._move_joint_smooth(self.q_park, 0.35, self.finger_open, frame_cb=frame_cb)
        for _ in range(int(round(1.0 / self.dt))):
            self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb, observe=False)

        return self.evaluate_settled_state()

    def evaluate_settled_state(self) -> RunMetrics:
        """Evaluates final 3D cookie poses in MuJoCo AFTER release and 1.0 s settle."""
        details: list[dict] = []
        placed = 0
        # Box interior bounds (wall thickness 0.005, half_size 0.0825 -> inner half-width = 0.0775; cookie half=0.043/0.033)
        inner_lim = 0.072
        for ck in self.cfg.cookies:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, ck.name)
            pos = self.data.xpos[bid].copy()
            target_box = self.cfg.box_orange_center if ck.kind == "orange" else self.cfg.box_brown_center
            dx = abs(float(pos[0]) - target_box[0])
            dy = abs(float(pos[1]) - target_box[1])
            inside = (dx < inner_lim) and (dy < inner_lim) and (0.004 <= float(pos[2]) <= 0.055)
            if inside:
                placed += 1
            details.append(
                {
                    "name": ck.name,
                    "kind": ck.kind,
                    "final_pos": [round(float(v), 4) for v in pos],
                    "target_box": list(target_box),
                    "in_matching_box": bool(inside),
                }
            )
        return RunMetrics(
            total_cookies=len(self.cfg.cookies),
            placed_cookies=placed,
            success=(placed == len(self.cfg.cookies)),
            sim_duration_s=float(self.data.time),
            details=details,
            belt_vy_est_mps=float(self.tracker.belt_vy_mps),
        )
