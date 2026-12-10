"""Canonical joint, camera, and DeviceLayer constants for LiteArm SE + LiteGrip.

Mirrors the `@[plugin:robotics]` `mujoco_playground.robots.yam.real.constant`
contract so sim (`reaf_sim`) and real (`reaf`) share identical keys, units,
and limits.
"""

from __future__ import annotations

import math
from pathlib import Path
import types

import numpy as np

ROBOT = "litearm"
FOLLOWER = "follower"
ASSET_ROOT = Path(__file__).resolve().parent.parent / "assets" / "litearm"
ROBOT_XML_PATH = ASSET_ROOT / "mjcf" / "robot.xml"
LEGACY_D435I_CONFIG_DIR = Path(__file__).resolve().parent.parent / "hardware_config" / "config"
D405_CONFIG_DIR = Path(__file__).resolve().parent.parent / "hardware_config" / "d405"
D435I_CONFIG_DIR = Path(__file__).resolve().parent.parent / "hardware_config" / "d435i"
DEFAULT_CONFIG_DIR = D435I_CONFIG_DIR

# Hardware buses
ARM_PORT_DEFAULT: str | None = None  # auto-discover USB CDC 1d50:606f
CAN_CHANNEL = "can0"
CAN_BITRATE = 1_000_000
REALSENSE_MODEL_DEFAULT = "RealSense D435I"
REALSENSE_SERIAL_DEFAULT = "406122071187"

# Canonical 8-DOF order: 7 revolute joints (rad) + normalized gripper [0, 1]
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
GRIPPER_JOINT = "gripper"
JOINTS = ARM_JOINTS + (GRIPPER_JOINT,)
NUM_ARM_JOINTS = len(ARM_JOINTS)

# Firmware soft limits (~1 deg inside URDF hard limits, matching litearm-stm32)
ARM_JOINT_LIMITS = types.MappingProxyType({
    "joint1": (-2.809, 2.809),
    "joint2": (-1.727, 1.727),
    "joint3": (-2.809, 2.809),
    "joint4": (-3.071, 0.017),
    "joint5": (-2.809, 2.809),
    "joint6": (-1.553, 1.553),
    "joint7": (-1.553, 1.553),
})
GRIPPER_MIN = 0.0
GRIPPER_MAX = 1.0
GRIPPER_CLOSED = 0.0
GRIPPER_OPEN = 1.0
GRIPPER_MJ_STROKE_M = 0.0425  # per-finger slide joint travel in robot.xml
GRIPPER_WORK_STROKE_MM = 80.0  # LiteGrip factory work_stroke_mm (full jaw opening)
GRIPPER_MAX_STROKE_MM = 85.0

JOINT_BOUNDS = types.MappingProxyType(
    {**ARM_JOINT_LIMITS, GRIPPER_JOINT: (GRIPPER_MIN, GRIPPER_MAX)}
)

# REAF measurement & command keys (identical between sim and real DeviceLayers)
OVERHEAD_CAM = "overhead_cam"
OVERHEAD_CAM_DEPTH = "overhead_cam_depth"
FOLLOWER_COMMAND_TIMESTAMP = f"{FOLLOWER}/command_timestamp"
JOINT_POSITION_KEYS = {j: f"{FOLLOWER}/joint_position/{j}" for j in JOINTS}
GOAL_POSITION_KEYS = {j: f"{FOLLOWER}/goal_position/{j}" for j in JOINTS}

# RealSense stream geometry (D405 native aligned RGB+Depth at 1280x720@30fps)
CAM_W = 1280
CAM_H = 720
CAM_FPS = 30
CAM_VISUAL_PRESET_DEFAULT = "Default"
CAM_RENDER_HZ = 10.0
CONTROL_PERIOD_S = 0.02  # 50 Hz host loop (satisfies >=10 Hz firmware watchdog)

# Real physical LiteGrip is mounted at +90 deg around ee_link Z relative to robot.xml.
# PyRUA-Lean-hw 2026-11-11 head-depth calibration + 2026-11-27 live D405 verification:
# physical fingertip midpoint is 0.1626 m along ee_link +Z (14 mm shorter than 0.176629 CAD mesh);
# grasp pad center is ~15.8 mm behind the fingertip at 0.1468 m.
REAL_GRIPPER_FLANGE_YAW_RAD = math.pi * 0.5
CAD_PAD_TCP_OFFSET_Z_M = 0.160835
CAD_TIP_TCP_OFFSET_Z_M = 0.176629
PAD_TCP_OFFSET_Z_M = 0.1468
TIP_TCP_OFFSET_Z_M = 0.1626

# Verified gains for joint_follow (<= firmware mit_kp_max; gentle wrist gains)
ARM_FOLLOW_KP = (80.0, 80.0, 70.0, 70.0, 40.0, 40.0, 35.0)
ARM_FOLLOW_KD = (3.0, 3.0, 2.5, 2.5, 2.0, 2.0, 1.8)

# LiteGrip end-effector payload for LiteArm firmware gravity feedforward (`arm.set_payload`).
# Matches robot.xml gripper_base (0.5063 kg) + 2x sliders (0.0710 kg) = 0.577 kg at ee_link +Z ~55 mm;
# verified on live LiteArm1.11.0-7J to cut J2/J4/J6 torque error >60% and eliminate -40 mm drop overshoot.
LITEGRIP_PAYLOAD_MASS_KG = 0.58
LITEGRIP_PAYLOAD_COM_M = (0.0, 0.0, 0.055)

# Park pose from hardware_config/config/robot_home.json (folded UP above camera FOV)
PARK_Q = np.array(
    [0.072875, -1.514974, 0.034624, -2.217592, -0.008567, -1.111574, -0.1063],
    dtype=np.float64,
)
# Conservative rest / startup pose near live resting reading
REST_Q = np.array(
    [0.0385, -1.68, -0.045, -2.98, -0.08, -0.28, -0.02],
    dtype=np.float64,
)
# Forward intermediate posture above workspace (elbow bent, clear of mount plane)
PRE_GRASP_READY_Q = np.array(
    [-1.25, -0.45, 0.0, -2.10, 0.0, -0.45, 0.0],
    dtype=np.float64,
)

# Hardware safety thresholds
MOUNT_MARGIN_M = 0.035  # >= 35 mm clearance from camera mount plane
TABLE_LINK_MARGIN_M = 0.015  # non-tip links & wrist stay >= 15 mm above table
TABLE_TIP_MARGIN_M = 0.002   # fingertip pads allowed down to z_table + 2 mm
