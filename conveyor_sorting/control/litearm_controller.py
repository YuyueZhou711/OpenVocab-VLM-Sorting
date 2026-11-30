"""Closed-loop RGB-guided moving-belt dynamic pick-and-place controller for LiteArm SE + LiteGrip."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Callable, Optional

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import yaml

from conveyor_sorting.control.litearm_ik import LiteArmIk
from conveyor_sorting.paths import CONFIG_DIR
from conveyor_sorting.perception.rgb import (
    BeltCookieTracker,
    PerceptionThresholds,
    TrackedCookie,
    camera_intrinsics,
    camera_world_pose_opencv,
    detect_cookies_on_belt,
)
from conveyor_sorting.simulation.scene_builder import LITEARM_COOKIE_HOME_QPOS, SceneConfig

DEFAULT_PARAMS_PATH = CONFIG_DIR / "litearm_controller_params.yaml"


def _smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _minimum_jerk(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def validate_controller_params(params: dict[str, Any]) -> None:
    """Fails fast on unsafe or malformed parameter values edited by a developer/Hydrogen."""
    required_sections = ("robot", "grasp", "heights", "sorting", "motion", "perception")
    for sec in required_sections:
        if sec not in params or not isinstance(params[sec], dict):
            raise ValueError(f"Missing or invalid config section {sec!r}")

    gp = params["grasp"]
    hp = params["heights"]
    sp = params["sorting"]
    mp = params["motion"]
    pp = params["perception"]

    f_open = float(gp["finger_open_m"])
    g_open = float(gp["grasp_opening_m"])
    f_lim = float(gp["grasp_force_limit_n"])
    if not (0.025 <= f_open <= 0.0425):
        raise ValueError(f"grasp.finger_open_m={f_open} out of safe range [0.025, 0.0425]")
    if not (0.0 <= g_open <= f_open):
        raise ValueError(f"grasp.grasp_opening_m={g_open} must be in [0.0, finger_open_m={f_open}]")
    if not (1.0 <= f_lim <= 28.0):
        raise ValueError(f"grasp.grasp_force_limit_n={f_lim} out of actuator limit [1.0, 28.0]")
    if float(gp["min_held_opening_m"]) >= float(gp["max_held_opening_m"]):
        raise ValueError("grasp.min_held_opening_m must be < grasp.max_held_opening_m")

    pick_z = float(hp["pick_tcp_z_m"])
    hover_z = float(hp["hover_tcp_z_m"])
    lift_z = float(hp["lift_tcp_z_m"])
    drop_z = float(hp["box_drop_tcp_z_m"])
    if not (0.114 <= pick_z <= 0.145):
        raise ValueError(f"heights.pick_tcp_z_m={pick_z} out of safe range [0.114, 0.145] (belt collision risk below 0.114)")
    if not (pick_z + 0.02 <= hover_z <= lift_z <= 0.30):
        raise ValueError(f"heights must satisfy pick_z+0.02 <= hover_z <= lift_z <= 0.30")
    if not (0.095 <= drop_z <= hover_z):
        raise ValueError(f"heights.box_drop_tcp_z_m={drop_z} out of safe range [0.095, {hover_z}]")

    valid_boxes = {"box_orange", "box_brown"}
    c2b = sp["class_to_box"]
    for kind in ("orange", "brown"):
        if kind not in c2b or c2b[kind] not in valid_boxes:
            raise ValueError(f"sorting.class_to_box[{kind!r}]={c2b.get(kind)!r} must be one of {sorted(valid_boxes)}")
    valid_policies = {"most_downstream", "upstream_first", "orange_first", "brown_first"}
    if sp["selection_policy"] not in valid_policies:
        raise ValueError(f"sorting.selection_policy={sp['selection_policy']!r} must be in {sorted(valid_policies)}")
    if int(sp["max_per_box"]) < 1:
        raise ValueError("sorting.max_per_box must be >= 1")

    if float(mp["intercept_min_y_m"]) >= float(mp["intercept_max_y_m"]):
        raise ValueError("motion.intercept_min_y_m must be < motion.intercept_max_y_m")
    if float(pp["period_s"]) <= 0.0:
        raise ValueError("perception.period_s must be > 0")


def apply_param_overrides(params: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Applies `section.key=value` CLI/agent overrides cleanly without editing disk YAML."""
    import copy
    out = copy.deepcopy(params)
    for item in overrides:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise ValueError(f"Override {item!r} must have form section.key=value")
        key_path, raw_val = item.split("=", 1)
        sec, key = key_path.split(".", 1)
        if sec not in out or key not in out[sec]:
            raise ValueError(f"Unknown parameter {sec}.{key}")
        out[sec][key] = yaml.safe_load(raw_val)
    validate_controller_params(out)
    return out


def load_controller_params(path: str | Path | None = None) -> dict[str, Any]:
    p = DEFAULT_PARAMS_PATH if path is None else Path(path)
    params = yaml.safe_load(p.read_text(encoding="utf-8"))
    validate_controller_params(params)
    return params


@dataclass
class LiteArmRunMetrics:
    total_cookies: int
    placed_cookies: int
    success: bool
    sim_duration_s: float
    details: list[dict[str, Any]] = field(default_factory=list)
    belt_vy_est_mps: float = 0.0
    abort_reason: str = ""
    missed_picks: int = 0
    pick_attempts: int = 0


class LiteArmCookieSorter:
    """Perception-driven 7-DOF LiteArm controller for moving-belt cookie sorting."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cfg: SceneConfig,
        params: dict[str, Any] | str | Path | None = None,
        ik: LiteArmIk | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.cfg = cfg
        if isinstance(params, (str, Path)) or params is None:
            self.params = load_controller_params(params)
        else:
            validate_controller_params(params)
            self.params = params

        rp = self.params["robot"]
        gp = self.params["grasp"]
        hp = self.params["heights"]
        sp = self.params["sorting"]
        mp = self.params["motion"]
        pp = self.params["perception"]

        prefix = str(rp["prefix"])
        self.ik = ik if ik is not None else LiteArmIk(model, prefix=prefix, site_name=str(rp["eef_site"]))

        # Joint & actuator indices
        self.arm_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}joint{i}") for i in range(1, 8)]
        self.arm_qpos = model.jnt_qposadr[self.arm_jids].copy()
        self.arm_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}joint{i}") for i in range(1, 8)]

        self.grip_r_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}gripper")])
        self.grip_l_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}gripper_left")])
        self.grip_act = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}gripper"))

        # Check conveyor_x and force range safely from validated params
        f_lim = float(gp["grasp_force_limit_n"])
        model.actuator_forcerange[self.grip_act] = [-f_lim, f_lim]

        # Belt treadmill joint/actuator
        belt_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "conveyor_belt_slide")
        self.belt_qadr = int(model.jnt_qposadr[belt_jid])
        self.belt_dof = int(model.jnt_dofadr[belt_jid])
        self.belt_act = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_conveyor_belt"))

        # Overhead camera & renderer
        self.over_cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, str(pp["camera_name"])))
        self.over_w = int(pp["width"])
        self.over_h = int(pp["height"])
        self.over_k = camera_intrinsics(model, self.over_cam_id, self.over_w, self.over_h)
        self.over_renderer = mujoco.Renderer(model, height=self.over_h, width=self.over_w)
        self.dt = float(model.opt.timestep)

        # Home & park poses
        self.q_home = np.array([LITEARM_COOKIE_HOME_QPOS[f"{prefix}joint{i}"] for i in range(1, 8)], dtype=np.float64)
        self.finger_open = float(gp["finger_open_m"])
        self.grasp_open = float(gp["grasp_opening_m"])
        self.topdown_pitch = float(rp["topdown_pitch_deg"])
        self.jaw_offset = float(rp["jaw_yaw_offset_rad"])
        px, py, pz = [float(v) for v in rp["park_xyz_m"]]
        self.q_park = self.ik.solve([px, py, pz], yaw_rad=self.jaw_offset, pitch_deg=self.topdown_pitch, q_seed=self.q_home)
        self.q_cmd_prev = self.q_park.copy()

        # Box slot layout
        self.class_to_box: dict[str, str] = dict(sp["class_to_box"])
        offsets = [(float(dx), float(dy)) for dx, dy in sp["box_slot_offsets_m"]]
        self.box_centers = {
            "box_orange": cfg.box_orange_center,
            "box_brown": cfg.box_brown_center,
        }
        self.box_slots = {
            bname: [(c[0] + dx, c[1] + dy) for dx, dy in offsets]
            for bname, c in self.box_centers.items()
        }
        self.placed_counts = {"box_orange": 0, "box_brown": 0}
        self.placed_by_kind = {"orange": 0, "brown": 0}

        # Perception & tracker
        self.thresh = PerceptionThresholds(
            min_area_px=float(pp["min_area_px"]),
            orange_min_r=int(pp["orange_min_r"]),
            orange_min_rb_diff=int(pp["orange_min_rb_diff"]),
            orange_min_rg_diff=int(pp["orange_min_rg_diff"]),
            orange_min_frac=float(pp["orange_min_frac"]),
            orange_vs_brown_ratio=float(pp["orange_vs_brown_ratio"]),
            brown_max_r=int(pp["brown_max_r"]),
            brown_max_b=int(pp["brown_max_b"]),
        )
        self.tracker = BeltCookieTracker(initial_vy_mps=cfg.belt_speed_y)
        self.tracker.full_blob_min_area_px = float(pp.get("full_blob_min_area_px", 1650.0))
        self.last_percept_t = -1.0
        self.percept_period_s = float(pp["period_s"])
        self.pick_attempts = 0
        self.missed_picks = 0

    def reset_to_park(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos] = self.q_park
        self.data.qpos[self.grip_r_qadr] = self.finger_open
        self.data.qpos[self.grip_l_qadr] = self.finger_open
        self.data.ctrl[self.arm_act] = self.q_park
        self.data.ctrl[self.grip_act] = self.finger_open
        self.q_cmd_prev = self.q_park.copy()
        self.placed_counts = {"box_orange": 0, "box_brown": 0}
        self.placed_by_kind = {"orange": 0, "brown": 0}
        self.tracker = BeltCookieTracker(initial_vy_mps=self.cfg.belt_speed_y)
        self.tracker.full_blob_min_area_px = float(self.params["perception"].get("full_blob_min_area_px", 1650.0))
        self.last_percept_t = -1.0
        self.pick_attempts = 0
        self.missed_picks = 0
        mujoco.mj_forward(self.model, self.data)

    def _observe_overhead(self) -> None:
        t_now = float(self.data.time)
        if t_now - self.last_percept_t < self.percept_period_s - 1e-9:
            return
        self.last_percept_t = t_now
        pp = self.params["perception"]
        self.over_renderer.update_scene(self.data, camera=str(pp["camera_name"]))
        rgb = self.over_renderer.render()
        t_wc = camera_world_pose_opencv(self.data, self.over_cam_id)
        rmask = self.ik.build_robot_mask_from_fk(
            self.data.qpos[self.arm_qpos],
            float(self.data.qpos[self.grip_r_qadr]),
            self.over_k,
            t_wc,
            self.over_w,
            self.over_h,
            radius_pad_m=float(pp["robot_mask_pad_m"]),
        )
        bx_m = float(pp["belt_x_margin_m"])
        by_m = float(pp["belt_y_margin_m"])
        dets = detect_cookies_on_belt(
            rgb,
            self.over_k,
            t_wc,
            belt_x_range=(self.cfg.conveyor_x - bx_m, self.cfg.conveyor_x + bx_m),
            belt_y_range=(-self.cfg.conveyor_half_len_y + by_m, self.cfg.conveyor_half_len_y - by_m),
            z_plane_m=self.cfg.conveyor_top_z + self.cfg.cookie_h * 0.5,
            robot_mask=rmask,
            thresholds=self.thresh,
        )
        self.tracker.update(dets, t_now, max_match_dist_m=float(pp["match_dist_m"]))
        self.tracker.prune_exited(t_now, min_y=float(pp["prune_min_y_m"]))

    def _step_sim(
        self,
        q_arm_target: np.ndarray,
        finger_target: float,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
        observe: bool = True,
    ) -> None:
        self.data.ctrl[self.arm_act] = q_arm_target
        self.data.ctrl[self.grip_act] = float(np.clip(finger_target, 0.0, self.finger_open))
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
        observe: bool = True,
    ) -> None:
        q_start = self.q_cmd_prev.copy()
        steps = max(1, int(round(duration_s / self.dt)))
        for s in range(1, steps + 1):
            u = _minimum_jerk(s / steps)
            q_cmd = (1.0 - u) * q_start + u * q_goal
            self._step_sim(q_cmd, finger_target, frame_cb=frame_cb, observe=observe)

    def _solve_cartesian(
        self,
        x: float,
        y: float,
        z: float,
        yaw_rad: float = 0.0,
        q_seed: np.ndarray | None = None,
    ) -> np.ndarray:
        seed = self.q_cmd_prev if q_seed is None else q_seed
        return self.ik.solve(
            [x, y, z],
            yaw_rad=yaw_rad + self.jaw_offset,
            pitch_deg=self.topdown_pitch,
            q_seed=seed,
        )

    def _compute_jaw_yaw(self, raw_yaw_rad: float) -> float:
        max_yaw = float(self.params["motion"]["max_jaw_yaw_rad"])
        jaw_yaw = float(np.arctan2(np.sin(raw_yaw_rad), np.cos(raw_yaw_rad)))
        if abs(jaw_yaw) > np.pi * 0.5:
            jaw_yaw = float(np.arctan2(np.sin(jaw_yaw + np.pi), np.cos(jaw_yaw + np.pi)))
        return float(np.clip(jaw_yaw, -max_yaw, max_yaw))

    def _select_next_cookie(self, t_now: float) -> TrackedCookie | None:
        mp = self.params["motion"]
        sp = self.params["sorting"]
        pp = self.params["perception"]
        min_hits = int(pp["min_track_hits"])
        y_lo = float(mp["intercept_min_y_m"])
        y_hi = float(mp["intercept_max_y_m"])
        policy = str(sp["selection_policy"])
        max_per_box = int(sp["max_per_box"])

        candidates: list[tuple[tuple[float, float], TrackedCookie]] = []
        for tr in self.tracker.tracks.values():
            if tr.hits < min_hits and t_now > float(pp["initial_observe_s"]):
                continue
            target_box = self.class_to_box.get(tr.kind)
            if target_box is None or target_box not in self.box_centers:
                continue
            if self.placed_counts[target_box] >= max_per_box:
                continue
            _, y_pred = tr.predict_xy(t_now)
            if y_lo <= y_pred <= y_hi:
                if policy == "upstream_first":
                    score = (-y_pred, 0.0)
                elif policy == "orange_first":
                    score = (0.0 if tr.kind == "orange" else 1.0, y_pred)
                elif policy == "brown_first":
                    score = (0.0 if tr.kind == "brown" else 1.0, y_pred)
                else:  # most_downstream
                    score = (y_pred, 0.0)
                candidates.append((score, tr))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def run_episode(
        self,
        max_time_s: float = 28.0,
        frame_cb: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> LiteArmRunMetrics:
        gp = self.params["grasp"]
        hp = self.params["heights"]
        mp = self.params["motion"]
        pp = self.params["perception"]

        self.reset_to_park()
        init_steps = int(round(float(pp["initial_observe_s"]) / self.dt))
        for _ in range(init_steps):
            self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)

        pick_z = float(hp["pick_tcp_z_m"])
        hover_z = float(hp["hover_tcp_z_m"])
        lift_z = float(hp["lift_tcp_z_m"])
        y_lo = float(mp["intercept_min_y_m"])
        y_hi = float(mp["intercept_max_y_m"])
        wait_y = float(mp["wait_trigger_y_m"])
        stride = max(1, int(mp["ik_update_stride_steps"]))

        idle_since_t: float | None = None
        while float(self.data.time) < max_time_s:
            t_now = float(self.data.time)
            tr = self._select_next_cookie(t_now)
            if tr is None:
                if not self.tracker.tracks:
                    if idle_since_t is None:
                        idle_since_t = t_now
                    elif t_now - idle_since_t > float(pp["idle_exit_s"]):
                        break
                else:
                    idle_since_t = None
                self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)
                continue

            idle_since_t = None
            _, ty_now = tr.predict_xy(t_now)
            if ty_now > wait_y:
                self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb)
                continue

            self.pick_attempts += 1
            jaw_yaw = self._compute_jaw_yaw(tr.yaw_rad)

            # Phase 1: Approach to predicted hover pose above cookie
            t_app = float(mp["t_approach_s"])
            x_h, y_h = tr.predict_xy(t_now + t_app)
            y_h = float(np.clip(y_h, y_lo, y_hi))
            q_hover = self._solve_cartesian(x_h, y_h, hover_z, yaw_rad=jaw_yaw)
            self._move_joint_smooth(q_hover, t_app, self.finger_open, frame_cb=frame_cb)

            # Re-query RGB-updated track right after approach
            tr_cur = self.tracker.tracks.get(tr.track_id, tr)
            jaw_yaw = self._compute_jaw_yaw(tr_cur.yaw_rad)

            # Phase 2: Dynamic belt-tracking descent hover_z -> pick_z
            t_desc = float(mp["t_descend_s"])
            t_desc_start = float(self.data.time)
            desc_steps = max(1, int(round(t_desc / self.dt)))
            q_seed = self.q_cmd_prev.copy()
            q_track = q_seed
            x_cur, y_cur = tr_cur.predict_xy(t_desc_start)
            desc_lead = float(mp["descend_lead_s"])
            for s in range(1, desc_steps + 1):
                u = _minimum_jerk(s / desc_steps)
                z_cur = hover_z + u * (pick_z - hover_z)
                if s % stride == 1 or s == desc_steps:
                    x_cur, y_cur = tr_cur.predict_xy(t_desc_start + s * self.dt + desc_lead)
                    y_cur = float(np.clip(y_cur, y_lo - 0.02, y_hi + 0.02))
                    q_track = self._solve_cartesian(x_cur, y_cur, z_cur, yaw_rad=jaw_yaw, q_seed=q_seed)
                    q_seed = q_track
                self._step_sim(q_track, self.finger_open, frame_cb=frame_cb)

            # Phase 3: Synchronous belt-tracking gripper closure
            t_close = float(gp["close_duration_s"])
            t_close_settle = float(gp["close_settle_s"])
            close_steps = max(1, int(round((t_close + t_close_settle) / self.dt)))
            ramp_steps = max(1, int(round(t_close / self.dt)))
            t_close_start = float(self.data.time)
            close_lead = float(mp["close_lead_s"])
            for s in range(1, close_steps + 1):
                if s % stride == 1 or s == close_steps:
                    x_cur, y_cur = tr_cur.predict_xy(t_close_start + s * self.dt + close_lead)
                    y_cur = float(np.clip(y_cur, y_lo - 0.03, y_hi + 0.02))
                    q_track = self._solve_cartesian(x_cur, y_cur, pick_z, yaw_rad=jaw_yaw, q_seed=q_seed)
                    q_seed = q_track
                u_grip = _smoothstep(s / ramp_steps)
                f_cmd = self.finger_open - u_grip * (self.finger_open - self.grasp_open)
                self._step_sim(q_track, f_cmd, frame_cb=frame_cb)

            held_gap = float(self.data.qpos[self.grip_r_qadr])
            if held_gap < float(gp["min_held_opening_m"]) or held_gap > float(gp["max_held_opening_m"]):
                self.missed_picks += 1
                q_ret = self._solve_cartesian(x_cur, y_cur, hover_z, yaw_rad=jaw_yaw, q_seed=q_seed)
                self._move_joint_smooth(q_ret, float(mp["t_retreat_s"]), self.finger_open, frame_cb=frame_cb)
                self.tracker.drop_track(tr.track_id)
                self._move_joint_smooth(self.q_park, float(mp["t_return_park_s"]), self.finger_open, frame_cb=frame_cb)
                continue

            cookie_kind = tr.kind
            self.tracker.drop_track(tr.track_id)

            # Phase 4: Lift straight up
            x_lift, y_lift = tr_cur.predict_xy(float(self.data.time))
            y_lift = float(np.clip(y_lift, y_lo - 0.03, y_hi + 0.02))
            q_lift = self._solve_cartesian(x_lift, y_lift, lift_z, yaw_rad=jaw_yaw, q_seed=q_seed)
            self._move_joint_smooth(q_lift, float(mp["t_lift_s"]), self.grasp_open, frame_cb=frame_cb)

            # Phase 5: Transit to target box slot
            target_box = self.class_to_box[cookie_kind]
            slots = self.box_slots[target_box]
            slot_idx = min(self.placed_counts[target_box], len(slots) - 1)
            bx, by = slots[slot_idx]

            q_box_hover = self._solve_cartesian(bx, by, lift_z, yaw_rad=0.0, q_seed=q_lift)
            self._move_joint_smooth(q_box_hover, float(mp["t_transit_s"]), self.grasp_open, frame_cb=frame_cb)

            drop_z = float(hp["box_drop_stack_tcp_z_m"] if slot_idx >= 2 else hp["box_drop_tcp_z_m"])
            q_box_drop = self._solve_cartesian(bx, by, drop_z, yaw_rad=0.0, q_seed=q_box_hover)
            self._move_joint_smooth(q_box_drop, float(mp["t_lower_s"]), self.grasp_open, frame_cb=frame_cb)

            # Release & settle in box
            rel_steps = max(1, int(round(float(gp["release_duration_s"]) / self.dt)))
            settle_steps = max(1, int(round(float(gp["release_settle_s"]) / self.dt)))
            for s_o in range(1, rel_steps + settle_steps + 1):
                f_cmd = self.grasp_open + _smoothstep(s_o / rel_steps) * (self.finger_open - self.grasp_open)
                self._step_sim(q_box_drop, f_cmd, frame_cb=frame_cb)

            self.placed_counts[target_box] += 1
            self.placed_by_kind[cookie_kind] = self.placed_by_kind.get(cookie_kind, 0) + 1

            # Lift straight up out of box
            self._move_joint_smooth(q_box_hover, float(mp["t_retreat_s"]), self.finger_open, frame_cb=frame_cb)
            if self._select_next_cookie(float(self.data.time)) is None:
                self._move_joint_smooth(self.q_park, float(mp["t_return_park_s"]), self.finger_open, frame_cb=frame_cb)

        # Return to park & let scene settle before final physical verification
        self._move_joint_smooth(self.q_park, float(mp["t_return_park_s"]), self.finger_open, frame_cb=frame_cb)
        for _ in range(int(round(float(mp["final_settle_s"]) / self.dt))):
            self._step_sim(self.q_park, self.finger_open, frame_cb=frame_cb, observe=False)

        return self.evaluate_settled_state()

    def evaluate_settled_state(self) -> LiteArmRunMetrics:
        """Evaluates final 3D cookie poses in MuJoCo AFTER release and settle."""
        details: list[dict[str, Any]] = []
        placed = 0
        inner_lim = 0.072
        for ck in self.cfg.cookies:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, ck.name)
            pos = self.data.xpos[bid].copy()
            target_box_name = self.class_to_box.get(ck.kind, f"box_{ck.kind}")
            target_center = self.box_centers[target_box_name]
            dx = abs(float(pos[0]) - target_center[0])
            dy = abs(float(pos[1]) - target_center[1])
            inside = (dx < inner_lim) and (dy < inner_lim) and (0.004 <= float(pos[2]) <= 0.085)
            if inside:
                placed += 1
            details.append(
                {
                    "name": ck.name,
                    "kind": ck.kind,
                    "expected_box": target_box_name,
                    "final_pos": [round(float(v), 4) for v in pos],
                    "target_box_xy": list(target_center),
                    "in_expected_box": bool(inside),
                }
            )
        return LiteArmRunMetrics(
            total_cookies=len(self.cfg.cookies),
            placed_cookies=placed,
            success=(placed == len(self.cfg.cookies)),
            sim_duration_s=float(self.data.time),
            details=details,
            belt_vy_est_mps=float(self.tracker.belt_vy_mps),
            missed_picks=self.missed_picks,
            pick_attempts=self.pick_attempts,
        )
