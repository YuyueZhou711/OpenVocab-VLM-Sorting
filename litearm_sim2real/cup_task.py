"""`robosim_gauntlet.task.Task` implementation for paper-cup pick-and-invert."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from pathlib import Path
from typing import Any

import mujoco
from mujoco_playground import real as mp_real
from mujoco_playground import wrapper
import numpy as np
from robosim_gauntlet import perturb
from robosim_gauntlet import task as task_lib

from litearm_sim2real.config_cal import CalibrationBundle, load_calibration_bundle
from litearm_sim2real.constants import (
    CONTROL_PERIOD_S,
    DEFAULT_CONFIG_DIR,
    FOLLOWER_COMMAND_TIMESTAMP,
    GOAL_POSITION_KEYS,
    JOINT_POSITION_KEYS,
    OVERHEAD_CAM,
    OVERHEAD_CAM_DEPTH,
    PARK_Q,
)
from litearm_sim2real.real_devices import (
    LiteArmRealFollowerDevice,
    RealSenseD435Device,
    create_real_device_layer,
)
from litearm_sim2real.safety import LiteArmSafetyAndIk
from litearm_sim2real.sim_devices import (
    build_cup_invert_spec,
    build_sim_config,
    reset_sim_to_home,
)


def _body_z_axis_z_component(pose7: np.ndarray) -> float:
    """Computes world Z component of the body's local +Z axis from [x,y,z,qw,qx,qy,qz]."""
    qw, qx, qy, qz = [float(v) for v in pose7[3:7]]
    del qw, qz
    return float(1.0 - 2.0 * (qx * qx + qy * qy))


def _goal_setter_invert(sim: Any, poses0: Any) -> Mapping[str, Any] | None:
    """Preflight positive control: places paper_cup inverted upright-down on tabletop."""
    del poses0
    m, d = sim.mj_model, sim.mj_data
    jid = int(m.body_jntadr[m.body("paper_cup").id])
    qadr = int(m.jnt_qposadr[jid])
    tbl_geom_id = int(m.geom("table_top").id)
    tz = float(d.geom_xpos[tbl_geom_id][2] + m.geom_size[tbl_geom_id][2])
    d.qpos[qadr : qadr + 3] = [0.06, 0.28, tz + 0.092]
    d.qpos[qadr + 3 : qadr + 7] = [0.0, 1.0, 0.0, 0.0]  # 180-deg flip
    vadr = int(m.jnt_dofadr[jid])
    d.qvel[vadr : vadr + 6] = 0.0
    sim.forward()
    return None


@dataclasses.dataclass(frozen=True)
class LiteArmCupInvertTask:
    """Unified sim/real paper-cup pick-and-invert task on LiteArm SE + LiteGrip."""

    config_dir: Path = DEFAULT_CONFIG_DIR
    cup_xy: tuple[float, float] = (-0.04, 0.28)
    cup_yaw_rad: float = 0.0
    cup_height_m: float = 0.090
    cup_r_bot_m: float = 0.025
    cup_r_top_m: float = 0.0365
    task_id: str = "litearm_cup_invert"
    robot: str = "litearm"
    prompt: str = "Pick the paper cup and place it upside-down cleanly on the tabletop."
    target_body: str = "paper_cup"
    support_body: str = "table"
    bystander_bodies: tuple[str, ...] = ()
    control_dt_s: float = CONTROL_PERIOD_S
    episode_s: float = 35.0
    robot_pattern: str = r"^robot/"
    pad_pattern: str = r"^robot/gripper_slider_link[12]$"
    safety: task_lib.SafetyLimits = dataclasses.field(
        default_factory=lambda: task_lib.SafetyLimits(
            max_grasp_force_n=28.0,
            max_contact_force_n=40.0,
            max_impact_force_n=120.0,
            max_self_contact_force_n=20.0,
            max_joint_speed=3.5,
            joint_limit_margin=0.03,
            max_command_step_frac=0.25,
            drop_z_tol_m=0.02,
            require_release=True,
            arm_prefixes=("follower/",),
            goal_setter=_goal_setter_invert,
        )
    )
    real_devices: tuple[Any, ...] = ()
    real_time_homing: bool = True
    homing_s: float = 1.5
    enable_real_motion: bool = True

    def calibration(self) -> CalibrationBundle:
        return load_calibration_bundle(self.config_dir)

    def deployment_keys(self) -> tuple[frozenset[str], frozenset[str]]:
        return (
            frozenset(JOINT_POSITION_KEYS.values())
            | {FOLLOWER_COMMAND_TIMESTAMP, OVERHEAD_CAM, OVERHEAD_CAM_DEPTH},
            frozenset(GOAL_POSITION_KEYS.values()),
        )

    def success(self, poses: Mapping[str, np.ndarray], poses0: Any) -> bool:
        del poses0
        if self.target_body not in poses:
            return False
        pose = np.asarray(poses[self.target_body], dtype=np.float64)
        nz = _body_z_axis_z_component(pose)
        tz = self.calibration().table_z_m
        # Cup body origin is at cup base: when inverted upside-down on its rim,
        # nz <= -0.90 (tilt >= 154 deg) and cup base sits near table_z + cup_height_m.
        return bool(nz <= -0.90 and (tz + 0.045) <= float(pose[2]) <= (tz + 0.135))

    def build_device_layer(
        self,
        *,
        mode: str,
        extra_devices: Mapping[str, Any] = {},  # pylint: disable=dangerous-default-value
        real_devices: Sequence[Any] = (),
    ) -> tuple[Any, Callable[[], None], Callable[[], None]]:
        cal = self.calibration()
        if mode == "sim":
            return self._build_sim(cal, extra_devices)
        if mode == "real":
            return self._build_real(cal, real_devices)
        raise ValueError(f"Unsupported mode {mode!r}; expected 'sim' or 'real'")

    def _build_sim(
        self, cal: CalibrationBundle, extra_devices: Mapping[str, Any]
    ) -> tuple[Any, Callable[[], None], Callable[[], None]]:
        spec = build_cup_invert_spec(
            cal,
            cup_xy=self.cup_xy,
            cup_yaw_rad=self.cup_yaw_rad,
            cup_height_m=self.cup_height_m,
            cup_r_bot_m=self.cup_r_bot_m,
            cup_r_top_m=self.cup_r_top_m,
        )
        cfg = build_sim_config(spec, control_period_s=self.control_dt_s, extra_devices=extra_devices)
        from reaf.simulation import torch as reaf_sim

        raw = reaf_sim.flat_scene.build_device_layer(cfg)
        dl = wrapper.NumpyDeviceLayerWrapper(wrapper.SingleDeviceLayerWrapper(raw))

        def reset() -> None:
            reset_sim_to_home(raw, PARK_Q, gripper_norm=1.0)

        def close() -> None:
            for d in raw.devices:
                if hasattr(d, "close"):
                    try:
                        d.close()
                    except Exception:  # noqa: BLE001
                        pass

        return dl, reset, close

    def _build_real(
        self, cal: CalibrationBundle, override_devices: Sequence[Any]
    ) -> tuple[Any, Callable[[], None], Callable[[], None]]:
        if override_devices or self.real_devices:
            devs = list(override_devices or self.real_devices)
        else:
            safety = LiteArmSafetyAndIk(mount_plane=cal.mount_plane, table_z_m=cal.table_z_m)
            follower = LiteArmRealFollowerDevice(
                safety=safety,
                enable_motion=self.enable_real_motion,
            )
            cam = RealSenseD435Device(config_dir=self.config_dir if (self.config_dir / "camera_config.json").exists() else None)
            follower.connect()
            try:
                cam.connect()
                cal.camera.validate_camera_match(
                    live_serial=cam.camera_serial,
                    live_k=cam.k_matrix,
                )
            except Exception:
                cam.close()
                follower.close()
                raise
            devs = [follower, cam]

        dl = create_real_device_layer(*devs, control_period_seconds=self.control_dt_s)
        jkeys = [JOINT_POSITION_KEYS[j] for j in (*[f"joint{i}" for i in range(1, 8)], "gripper")]
        gkeys = [GOAL_POSITION_KEYS[j] for j in (*[f"joint{i}" for i in range(1, 8)], "gripper")]
        park_target = np.append(cal.home_q, 1.0)

        def _interp(meas: Mapping[str, Any], tgt: np.ndarray) -> None:
            start_q = np.array([float(meas[k]) for k in jkeys], dtype=np.float64)
            if devs and hasattr(devs[0], "current_arm_target_q"):
                start_q[:7] = devs[0].current_arm_target_q
            max_delta = float(np.max(np.abs(tgt[:7] - start_q[:7])))
            dur_s = max(float(self.homing_s), max_delta / 0.85)
            mp_real.cosine_interpolate(
                lambda p: dl.step({k: np.float32(v) for k, v in zip(gkeys, p)}),
                start_pose=start_q,
                target_pose=tgt,
                duration_secs=dur_s,
                control_timestep=self.control_dt_s,
                real_time=self.real_time_homing,
            )

        def reset() -> None:
            if not self.enable_real_motion:
                return
            meas = dl.begin_stepping()
            _interp(meas, park_target)
            dl.end_stepping()

        def close() -> None:
            try:
                if self.enable_real_motion:
                    meas = dl.begin_stepping()
                    _interp(meas, park_target)
                    dl.end_stepping()
            finally:
                for d in devs:
                    if hasattr(d, "close"):
                        d.close()

        return dl, reset, close


def build_tasks(robot: str = "litearm") -> list[LiteArmCupInvertTask]:
    """Entry-point factory for `robosim-gauntlet --task_py`."""
    if robot not in ("litearm", ""):
        raise ValueError(f"Unsupported robot {robot!r}; expected 'litearm'")
    return [LiteArmCupInvertTask()]
