"""MuJoCo REAF simulation scene & DeviceLayer mirroring real LiteArm + D435i."""

from __future__ import annotations

import time
from typing import Mapping, Sequence

from dm_env import specs
import mujoco
import numpy as np
from reaf.simulation import torch as reaf_sim
from reaf.simulation.torch import device as device_base
from reaf.simulation.torch import flat_scene as sim_config
from reaf.simulation.torch import simulator as simulator_module
from scipy.spatial.transform import Rotation
import torch
from typing_extensions import override

from litearm_sim2real.config_cal import CalibrationBundle
from litearm_sim2real.constants import (
    ARM_JOINTS,
    CAM_H,
    CAM_RENDER_HZ,
    CAM_W,
    CONTROL_PERIOD_S,
    FOLLOWER,
    FOLLOWER_COMMAND_TIMESTAMP,
    GOAL_POSITION_KEYS,
    GRIPPER_CLOSED,
    GRIPPER_JOINT,
    GRIPPER_MAX,
    GRIPPER_MIN,
    GRIPPER_MJ_STROKE_M,
    JOINT_BOUNDS,
    JOINT_POSITION_KEYS,
    JOINTS,
    OVERHEAD_CAM,
    PARK_Q,
)
from litearm_sim2real.safety import build_calibrated_litearm_spec

ATTACHMENT_PREFIX = "robot/"
GRIPPER_SQUEEZE_M = 0.004
_CV_FROM_MJ_CAM = np.diag([1.0, -1.0, -1.0])


def _add_paper_cup_body(
    spec: mujoco.MjSpec,
    *,
    name: str = "paper_cup",
    pos_xy: tuple[float, float] = (0.04, 0.28),
    table_z_m: float = -0.0151,
    yaw_rad: float = 0.0,
    cup_height_m: float = 0.090,
    r_bot_m: float = 0.025,
    r_top_m: float = 0.0365,
    wall_t_m: float = 0.0022,
    mass_kg: float = 0.020,
) -> None:
    """Adds a hollow frustum paper cup with flat base and rolled rim (stable upright & inverted)."""
    cup = spec.worldbody.add_body(
        name=name,
        pos=[float(pos_xy[0]), float(pos_xy[1]), float(table_z_m) + 0.0005],
        quat=[float(np.cos(0.5 * yaw_rad)), 0.0, 0.0, float(np.sin(0.5 * yaw_rad))],
    )
    cup.add_freejoint(name=f"{name}_free")

    n_staves = 16
    dr = r_top_m - r_bot_m
    slant_len = float(np.hypot(cup_height_m, dr))
    tilt = float(np.arctan2(dr, cup_height_m))
    mid_r = 0.5 * (r_bot_m + r_top_m)
    stave_half_w = float(mid_r * np.pi / n_staves * 1.05)

    # Bottom solid disc inside cup base
    base_thick = 0.004
    solimp5 = [0.95, 0.995, 0.001, 0.5, 2.0]
    cup.add_geom(
        name=f"{name}_bottom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[r_bot_m, base_thick * 0.5, 0.0],
        pos=[0.0, 0.0, base_thick * 0.5],
        rgba=[0.93, 0.90, 0.84, 1.0],
        mass=mass_kg * 0.35,
        friction=[0.9, 0.02, 0.002],
        solref=[0.004, 1.0],
        solimp=solimp5,
        condim=4,
    )

    stave_mass = (mass_kg * 0.45) / n_staves
    lip_mass = (mass_kg * 0.20) / n_staves
    for k in range(n_staves):
        ang = 2.0 * np.pi * k / n_staves
        r_mat = (
            Rotation.from_euler("z", ang)
            * Rotation.from_euler("y", tilt)
        ).as_matrix()
        q_xyzw = Rotation.from_matrix(r_mat).as_quat()
        q_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
        cup.add_geom(
            name=f"{name}_wall_{k}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[wall_t_m * 0.5, stave_half_w, slant_len * 0.5],
            pos=[mid_r * float(np.cos(ang)), mid_r * float(np.sin(ang)), 0.5 * cup_height_m],
            quat=q_wxyz,
            rgba=[0.95, 0.93, 0.88, 1.0] if k % 2 == 0 else [0.92, 0.89, 0.83, 1.0],
            mass=stave_mass,
            friction=[0.95, 0.02, 0.002],
            solref=[0.004, 1.0],
            solimp=solimp5,
            condim=4,
        )
        # Coral/orange rim band at top so upright vs inverted is crisp visually
        q_rim_xyzw = Rotation.from_euler("z", ang).as_quat()
        q_rim_wxyz = [float(q_rim_xyzw[3]), float(q_rim_xyzw[0]), float(q_rim_xyzw[1]), float(q_rim_xyzw[2])]
        lip_r = r_top_m
        cup.add_geom(
            name=f"{name}_rim_{k}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.0022, float(lip_r * np.pi / n_staves * 1.08), 0.005],
            pos=[lip_r * float(np.cos(ang)), lip_r * float(np.sin(ang)), cup_height_m - 0.005],
            quat=q_rim_wxyz,
            rgba=[0.85, 0.34, 0.14, 1.0],
            mass=lip_mass,
            friction=[0.95, 0.02, 0.002],
            solref=[0.004, 1.0],
            solimp=solimp5,
            condim=4,
        )


def build_cup_invert_spec(
    cal: CalibrationBundle,
    *,
    cup_xy: tuple[float, float] = (0.04, 0.28),
    cup_yaw_rad: float = 0.0,
    cup_height_m: float = 0.090,
    cup_r_bot_m: float = 0.025,
    cup_r_top_m: float = 0.0365,
) -> mujoco.MjSpec:
    """Builds calibrated MuJoCo scene matching D435i rig, tabletop, and paper cup."""
    spec = mujoco.MjSpec()
    spec.modelname = "litearm_cup_invert_sim2real"
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.gravity = [0.0, 0.0, -9.81]

    spec.visual.global_.offwidth = CAM_W
    spec.visual.global_.offheight = CAM_H

    # Studio lighting matching desktop rig
    spec.worldbody.add_light(pos=[0.0, 0.1, 1.8], dir=[0.0, 0.0, -1.0], diffuse=[0.85, 0.85, 0.85])
    spec.worldbody.add_light(pos=[-0.6, -0.4, 1.4], dir=[0.4, 0.3, -0.8], diffuse=[0.45, 0.45, 0.45])

    tz = float(cal.table_z_m)
    # Dark desk floor well below tabletop
    spec.worldbody.add_geom(
        name="room_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.01],
        pos=[0.0, 0.0, tz - 0.15],
        rgba=[0.12, 0.13, 0.15, 1.0],
        contype=0,
        conaffinity=0,
    )
    # Green desk mat tabletop at calibrated z_table (-0.0151 m)
    table = spec.worldbody.add_body(name="table", pos=[0.05, 0.28, tz - 0.02])
    table.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.55, 0.42, 0.02],
        rgba=[0.08, 0.27, 0.25, 1.0],
        friction=[0.85, 0.02, 0.002],
        condim=4,
    )
    # Robot riser base plate bridging base z=0 down to tabletop z=-0.0151
    spec.worldbody.add_geom(
        name="robot_riser",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.08, max(0.002, -tz * 0.5), 0.0],
        pos=[0.0, 0.0, tz * 0.5],
        rgba=[0.22, 0.23, 0.26, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Visual-only translucent camera-mount keepout marker on unsafe side of mount_plane
    n = cal.mount_plane.normal
    # Build orthonormal frame with local +Z = n
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_mp = np.cross(ref, n); x_mp /= np.linalg.norm(x_mp)
    y_mp = np.cross(n, x_mp)
    q_mp_xyzw = Rotation.from_matrix(np.column_stack([x_mp, y_mp, n])).as_quat()
    q_mp_wxyz = [float(q_mp_xyzw[3]), float(q_mp_xyzw[0]), float(q_mp_xyzw[1]), float(q_mp_xyzw[2])]
    spec.worldbody.add_geom(
        name="mount_plane_keepout_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.28, 0.25, 0.005],
        pos=(cal.mount_plane.point - 0.015 * n).tolist(),
        quat=q_mp_wxyz,
        rgba=[0.85, 0.15, 0.15, 0.22],
        contype=0,
        conaffinity=0,
    )

    # Calibrated overhead camera matching K + R_base_cam + p_base_cam (with principal_pixel)
    r_mj_cam = cal.camera.r_base_cam @ _CV_FROM_MJ_CAM
    q_cam_xyzw = Rotation.from_matrix(r_mj_cam).as_quat()
    q_cam_wxyz = [float(q_cam_xyzw[3]), float(q_cam_xyzw[0]), float(q_cam_xyzw[1]), float(q_cam_xyzw[2])]
    spec.worldbody.add_camera(
        name=OVERHEAD_CAM,
        pos=cal.camera.p_base_cam.tolist(),
        quat=q_cam_wxyz,
        resolution=[CAM_W, CAM_H],
        sensor_size=[0.0128, 0.0072],
        focal_pixel=[cal.camera.fx, cal.camera.fy],
        principal_pixel=[CAM_W * 0.5 - cal.camera.cx, CAM_H * 0.5 - cal.camera.cy],
    )
    # Auxiliary viewer/hero camera for intuitive 3D inspection
    spec.worldbody.add_camera(
        name="hero_cam",
        pos=[0.62, -0.32, 0.52],
        xyaxes=[0.60, 0.80, 0.0, -0.32, 0.24, 0.91],
        fovy=48.0,
    )

    # Attach calibrated LiteArm SE + LiteGrip at (0, 0, 0)
    robot_spec = build_calibrated_litearm_spec()
    robot_spec.option.timestep = spec.option.timestep
    robot_frame = spec.worldbody.add_frame(pos=[0.0, 0.0, 0.0])
    spec.attach(robot_spec, frame=robot_frame, prefix=ATTACHMENT_PREFIX)

    # Add bystander small cube far corner? Optional; keep clean paper-cup table by default
    _add_paper_cup_body(
        spec,
        name="paper_cup",
        pos_xy=cup_xy,
        table_z_m=tz,
        yaw_rad=cup_yaw_rad,
        cup_height_m=cup_height_m,
        r_bot_m=cup_r_bot_m,
        r_top_m=cup_r_top_m,
    )
    return spec


class LiteArmSimFollower(device_base.Device):
    """Simulated 8-DOF LiteArm SE + LiteGrip REAF device mirroring real hardware."""

    def __init__(self, name: str = "", nworld: int = 1, xpu_device: str = "cpu") -> None:
        del nworld
        self._name = name or FOLLOWER
        self._xpu_device = xpu_device
        self._qpos_ids: torch.Tensor | None = None
        self._actuator_ids: torch.Tensor | None = None
        self._gripper_ctrl_range: tuple[float, float] = (-GRIPPER_SQUEEZE_M, GRIPPER_MJ_STROKE_M)
        self._last_cmd_timestamp_ns: int = 0

    @property
    @override
    def name(self) -> str:
        return self._name

    @override
    def initialize(self, simulator: simulator_module.Simulator) -> None:
        m = simulator.mj_model
        mj_joints = (*ARM_JOINTS, GRIPPER_JOINT)
        joints = [m.joint(f"{ATTACHMENT_PREFIX}{j}") for j in mj_joints]
        self._qpos_ids = torch.tensor([j.qposadr.item() for j in joints], device=self._xpu_device)
        self._actuator_ids = torch.tensor(
            [m.actuator(f"{ATTACHMENT_PREFIX}{j}").id for j in JOINTS], device=self._xpu_device
        )
        gact = m.actuator(f"{ATTACHMENT_PREFIX}{GRIPPER_JOINT}")
        self._gripper_ctrl_range = (float(gact.ctrlrange[0]), float(gact.ctrlrange[1]))

    @override
    def reset(self, simulator: simulator_module.Simulator, env_mask: torch.Tensor | None = None) -> None:
        del simulator, env_mask

    @override
    def substep_commands_spec(self) -> Mapping[str, specs.Array]:
        return {
            GOAL_POSITION_KEYS[j]: specs.BoundedArray(
                shape=(), dtype=np.float32, minimum=lo, maximum=hi
            )
            for j, (lo, hi) in JOINT_BOUNDS.items()
        }

    @override
    def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
        out = {
            key: specs.Array(shape=(), dtype=np.float32)
            for key in JOINT_POSITION_KEYS.values()
        }
        out[FOLLOWER_COMMAND_TIMESTAMP] = specs.Array(shape=(), dtype=np.int64)
        return out

    @override
    def set_substep_commands(
        self,
        simulator: simulator_module.Simulator,
        consumed_substep_commands: Mapping[str, torch.Tensor],
    ) -> None:
        low, high = self._gripper_ctrl_range
        goals = dict(consumed_substep_commands)
        gkey = GOAL_POSITION_KEYS[GRIPPER_JOINT]
        goals[gkey] = low + goals[gkey] / GRIPPER_MAX * (high - low)
        goal = torch.stack([goals[k] for k in GOAL_POSITION_KEYS.values()], dim=-1)
        simulator.data.ctrl[:, self._actuator_ids] = goal.to(dtype=simulator.data.ctrl.dtype)
        self._last_cmd_timestamp_ns = time.time_ns()

    @override
    def get_measurements(self, simulator: simulator_module.Simulator) -> Mapping[str, torch.Tensor]:
        joints = simulator.data.qpos[:, self._qpos_ids]
        values = {
            JOINT_POSITION_KEYS[j]: joints[:, i]
            for i, j in enumerate(JOINTS)
        }
        gkey = JOINT_POSITION_KEYS[GRIPPER_JOINT]
        values[gkey] = torch.clamp(
            values[gkey] / GRIPPER_MJ_STROKE_M * GRIPPER_MAX,
            GRIPPER_MIN,
            GRIPPER_MAX,
        )
        values[FOLLOWER_COMMAND_TIMESTAMP] = torch.tensor(
            self._last_cmd_timestamp_ns, device=self._xpu_device, dtype=torch.int64
        ).expand(simulator.data.qpos.shape[0])
        return values


def build_sim_config(
    spec: mujoco.MjSpec,
    *,
    control_period_s: float = CONTROL_PERIOD_S,
    extra_devices: Mapping[str, sim_config.Component] | None = None,
) -> sim_config.Environment:
    """Creates `reaf_sim.flat_scene.Environment` config with follower + D435i camera."""
    cfg = sim_config.Environment(base_scene=spec)
    cfg.sim.nworld = 1
    cfg.sim.xpu_device = "cpu"
    cfg.sim.impl = reaf_sim.Impl.CPP.value
    cfg.sim.simulation_timestep = float(spec.option.timestep)
    cfg.sim.control_timestep = float(control_period_s)

    cfg.device_layer.devices[FOLLOWER] = sim_config.Component(LiteArmSimFollower, name=FOLLOWER)
    cfg.device_layer.devices[OVERHEAD_CAM] = sim_config.Component(
        reaf_sim.MujocoCameraDevice,
        camera_name=OVERHEAD_CAM,
        width=CAM_W,
        height=CAM_H,
        render_rate_hz=CAM_RENDER_HZ,
        render_mode=reaf_sim.RenderMode.RGB | reaf_sim.RenderMode.DEPTH,
        image_output_name_prefix=OVERHEAD_CAM,
        rgb_output_name_suffix="",
    )
    if extra_devices:
        cfg.device_layer.devices.update(extra_devices)
    return cfg


def reset_sim_to_home(raw: sim_config.FlatScene, q_arm: Sequence[float] = PARK_Q, gripper_norm: float = 1.0) -> None:
    """Resets sim state and positions LiteArm at calibrated `robot_home` park pose."""
    raw.reset()
    mjm, d = raw.sim.mj_model, raw.sim.mj_data
    for idx, jname in enumerate(ARM_JOINTS):
        q = float(q_arm[idx])
        d.qpos[mjm.joint(f"{ATTACHMENT_PREFIX}{jname}").qposadr[0]] = q
        d.ctrl[mjm.actuator(f"{ATTACHMENT_PREFIX}{jname}").id] = q
    slide = float(np.clip(gripper_norm, 0.0, 1.0)) * GRIPPER_MJ_STROKE_M
    d.qpos[mjm.joint(f"{ATTACHMENT_PREFIX}gripper").qposadr[0]] = slide
    d.qpos[mjm.joint(f"{ATTACHMENT_PREFIX}gripper_left").qposadr[0]] = slide
    ctrl_g = -GRIPPER_SQUEEZE_M + float(gripper_norm) * (GRIPPER_MJ_STROKE_M + GRIPPER_SQUEEZE_M)
    d.ctrl[mjm.actuator(f"{ATTACHMENT_PREFIX}gripper").id] = ctrl_g
    # Let paper cup settle for a few ms without moving arm
    for _ in range(30):
        mujoco.mj_step(mjm, d)
    raw.forward()
