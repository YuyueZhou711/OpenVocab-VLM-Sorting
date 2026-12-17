<div align="center">

# Conveyor Sorting · Open-Vocabulary Sim-to-Real Manipulation

**Autonomous multi-box & multi-compartment sorting on LiteArm SE + LiteGrip (and I2RT YAM Pro in sim)**  
**100% local Jetson Thor edge stack (`SAM 3` + `Qwen3.5-9B` + `GraspGen 6-DoF`) · Built with MuJoCo & Antigravity Robotics Plugin**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![MuJoCo](https://img.shields.io/badge/Sim-MuJoCo-00599C)](https://mujoco.org/) [![Jetson Thor](https://img.shields.io/badge/Edge-Jetson%20Thor-76B900?logo=nvidia&logoColor=white)](thor_vlm_graspgen_server/README.md) [![Antigravity Robotics](https://img.shields.io/badge/Plugin-Robotics-4285F4)](https://github.com/google-deepmind/robotics-antigravity-plugin)

English | [简体中文](README.zh-CN.md)

</div>

---

## Overview

This repository implements an end-to-end **open-vocabulary robotic sorting and conveyor manipulation** stack bridging **MuJoCo simulation** and **real-world hardware** (**LiteArm SE 7-DoF arm + LiteGrip 80 mm compliant gripper + RealSense D405 / D435i**).

At runtime on the real robot, **zero cloud VLM calls** are needed: segmentation (`SAM 3`), semantic routing (`Qwen3.5-9B`), RGB-D streaming (`RealSense`), and 6-DoF grasp generation (`GraspGen`) all run locally on **Jetson Thor**, paired with asynchronous background scene monitoring so the robot discovers and classifies newly placed items while executing picks.

---

## Demo Showcase

### Real-Robot Open-Vocabulary Sorting (Overhead D405 Head Camera)

<table>
  <tr>
    <td align="center" width="50%">
      <strong>1. Food Sorting (食品分类)</strong><br />
      <sub>Soft foods → clear glass plate · Drinks → wooden tray</sub><br /><br />
      <img src="outputs/previews/food_sorting.gif" alt="Food Sorting Demo" width="420" /><br />
      <a href="outputs/sorting/headcamera/食品分类.mp4">▶ Full 720p Video (37s)</a>
    </td>
    <td align="center" width="50%">
      <strong>2. Toy Sorting (玩具分类)</strong><br />
      <sub>Open-vocabulary plush &amp; squishy toy routing</sub><br /><br />
      <img src="outputs/previews/toy_sorting.gif" alt="Toy Sorting Demo" width="420" /><br />
      <a href="outputs/sorting/headcamera/玩具分拣.mp4">▶ Full 720p Video (41s)</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>3. Tool Compartment Organization (工具分格收纳)</strong><br />
      <sub>Multi-cell organizer slot assignment (<code>cell_1</code>, ...)</sub><br /><br />
      <img src="outputs/previews/tool_organization.gif" alt="Tool Compartment Organization Demo" width="420" /><br />
      <a href="outputs/sorting/headcamera/工具收纳.mp4">▶ Full 720p Video (31s)</a>
    </td>
    <td align="center" width="50%">
      <strong>4. Cosmetics Boxing (化妆品入盒)</strong><br />
      <sub>Centroid-compensated placement into round gift box</sub><br /><br />
      <img src="outputs/previews/cosmetics_boxing.gif" alt="Cosmetics Boxing Demo" width="420" /><br />
      <a href="outputs/sorting/headcamera/化妆品收纳.mp4">▶ Full 720p Video (23s)</a>
    </td>
  </tr>
</table>

### Side-View Real Hardware & MuJoCo Conveyor Simulation

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Real-Robot Dual-Box Sorting (Side View)</strong><br />
      <sub>LiteArm SE + LiteGrip sorting desktop items on workstation</sub><br /><br />
      <img src="outputs/previews/litearm_sorting_demo.gif" alt="LiteArm Real Sorting Side View" height="320" /><br />
      <a href="outputs/litearm_sorting_demo.mp4">▶ Full Video (41s)</a>
    </td>
    <td align="center" width="50%">
      <strong>MuJoCo Conveyor Belt Multi-Item Simulation</strong><br />
      <sub>Dynamic belt interception into 4 color-coded bins</sub><br /><br />
      <img src="outputs/previews/sim_conveyor_sorting.gif" alt="MuJoCo Conveyor Simulation" width="420" /><br />
      <a href="outputs/sim_conveyor_sorting.mp4">▶ Full 720p Video (19s)</a>
    </td>
  </tr>
</table>

---

## System Architecture

```mermaid
flowchart LR
  subgraph WS["Workstation (Control & Safety)"]
    CLI["sort_items_boxes_live.py"]
    BG["BackgroundSceneAnalyzer<br/>Level-1 RGB-D Change + Level-2 Worker"]
    STATE["SharedWorldState<br/>Boxes · Queue · Semantic Cache"]
    CTRL["PickPlaceBoxController<br/>MuJoCo FK Fence · Gravity Sag · Soft Grasp"]
    HW["LiteArm SE (USB CDC) + LiteGrip (can0)"]
    CLI --> STATE
    BG <--> STATE
    CLI --> CTRL --> HW
  end

  subgraph THOR["Jetson Thor Edge Stack (0s Cloud Latency)"]
    CAM[":8766 RealSense D405 / D435i<br/>1280×720@30fps RGB-D"]
    SAM[":8765 SAM 3<br/>Open-Vocabulary Masks"]
    QWEN[":8767 Qwen3.5-9B (BF16)<br/>Item ID &amp; Bin Routing"]
    GG[":8768 GraspGen 6-DoF<br/>Point-Cloud Grasp Poses"]
  end

  CAM --> BG
  CAM --> CLI
  SAM --> BG
  SAM --> CLI
  QWEN --> BG
  QWEN --> CLI
  GG --> BG
  GG --> CTRL
```

### Core Capabilities

- **3-Stage Local Perception & Grasp Stack**:
  1. **SAM 3 (`:8765`)** segments tabletop objects and arbitrary containers (cardboard boxes, glass plates, wooden trays, round gift boxes, multi-compartment organizers).
  2. **Qwen3.5-9B (`:8767`)** performs open-vocabulary recognition, infers container themes (`box_themes`), and follows natural-language routing instructions (`--vlm-instruction`).
  3. **GraspGen (`:8768`)** generates 6-DoF grasp candidates transformed from `franka_panda` to LiteGrip `pad_tcp`, with GPU collision filtering.
- **Three Execution Modes** in [`conveyor_sorting/cli/sort_items_boxes_live.py`](conveyor_sorting/cli/sort_items_boxes_live.py):
  - **Async Background Qwen + Express (Default)**: CPU `NovelForegroundTracker` (`~10.8 ms` LUT projection) + `BackgroundSceneAnalyzer` detects and routes newly placed items *while the robot is picking*, precomputing GraspGen poses during motion (`gg = 0.000 s` on cached picks).
  - **Continuous Watch (`--continuous`)**: Parks at occlusion-free `OBSERVE_POSE_Q` when the table is clear and automatically resumes when new items arrive.
  - **Synchronous (`--no-async-qwen` + optional `--fast-chain`)**: Sequential scan-pick-place for deterministic comparison and debugging.
- **Physical Safety & Adaptive Manipulation**:
  - **Compliant Soft-Item Grasping**: Force-controlled partial closure (`4.5 N` target) prevents crushing compressible foods (burgers, bread, cakes) while keeping full-close (`80 mm` stroke) for rigid items.
  - **Centroid-Compensated Placement**: Accounts for eccentric grasp offsets along elongated objects so bottles and tools land centered in target bins/cells.
  - **Safety Stack**: Dual-`MjData` thread-safe arm masking, radial gravity-sag compensation, firmware payload feedforward (`0.58 kg`), lift-force empty-grasp abort (`--min-lift-force-n 5.0`), and joint speed limits (`1.20 rad/s`).
- **Observed Real-Robot Cycle Timing** (from [HANDOFF_SORTING.md](HANDOFF_SORTING.md)):
  - Motion per pick-and-place cycle: **`7.0–9.0 s`** (`7.06–8.62 s` on D405 `4/4` zero-abort run).
  - IK planning: **`0.23–0.67 s`** · On-demand GraspGen: **`0.375–0.432 s`** (`0.000 s` when precomputed in background).

---

## Quick Start

### 1. Environment Setup

Run from the repository root with Python 3.12 and `uv`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Optional: I2RT YAM Pro simulation environment (adds i2rt + Mink)
uv venv --python 3.12 .venv-yam
uv pip install --python .venv-yam/bin/python -r requirements-yam.txt
```

> **Antigravity Robotics Plugin**: Controllers load skill helpers (`rgb-object-localization`, `i2rt-yam-ik`) from `~/.gemini/config/plugins/robotics` by default. Set `ROBOTICS_PLUGIN_DIR` if using another checkout of [robotics-antigravity-plugin](https://github.com/google-deepmind/robotics-antigravity-plugin).

If `assets/litearm/` is not present locally, restore it from the local export bundle:

```bash
mkdir -p assets/litearm
tar -xzf ../PhyAgentOS/exports/litearm_full_20261124.tar.gz --strip-components=1 -C assets/litearm
(cd assets/litearm && sha256sum -c SHA256SUMS)
```

### 2. Jetson Thor Services & Hardware Check

Start Qwen3.5-9B & GraspGen on Thor (see [thor_vlm_graspgen_server/README.md](thor_vlm_graspgen_server/README.md); leave port `:8000` untouched) and verify all four endpoints:

```bash
THOR_IP=192.168.55.1  # or your LAN Thor IP, e.g. 192.168.31.180
for p in 8765 8766 8767 8768; do echo -n ":$p -> "; curl -sS http://$THOR_IP:$p/health; echo; done
```

Bring up the CAN bus for LiteGrip (`1 Mbps`):

```bash
sudo ip link set can0 type can bitrate 1000000 && sudo ip link set can0 up
```

### 3. Run Real-Robot Sorting (D405)

> **Important**: `DEFAULT_CONFIG_DIR` currently points to `hardware_config/d435i`, so pass `--config-dir hardware_config/d405` and `--camera-url` explicitly when running with the D405 camera. Always run a read-only `--mode probe` check first!

```bash
# 1) Read-only visual & IK preflight (no motor motion)
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode probe \
  --config-dir hardware_config/d405 \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen --use-graspgen

# 2) Async Background Qwen + Express mode (recommended default)
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode real --go \
  --config-dir hardware_config/d405 \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen --use-graspgen

# 3) Continuous watch mode (waits at OBSERVE_POSE_Q for new items)
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode real --go \
  --config-dir hardware_config/d405 \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen --use-graspgen --continuous --idle-timeout-s 120

# 4) Synchronous + --fast-chain with custom natural-language routing
MUJOCO_GL=egl .venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode real --go --no-async-qwen --fast-chain \
  --config-dir hardware_config/d405 \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen --use-graspgen \
  --vlm-instruction "Put food/bread/snacks into white_box, and put beverages/bottles into brown_box."
```

### 4. MuJoCo Simulation, Studio & Tests

```bash
# LiteArm & YAM cookie-pack simulation / evaluation / video render
.venv/bin/python -m conveyor_sorting.cli.stage_verify_litearm --stage all
.venv/bin/python -m conveyor_sorting.cli.eval_litearm
.venv/bin/python -m conveyor_sorting.cli.viewer_litearm --demo
.venv/bin/python -m conveyor_sorting.cli.viewer_litearm --multi-item --seed 42
MUJOCO_GL=egl .venv-yam/bin/python -m conveyor_sorting.cli.eval_yam

# GraspGen / SAM 3 / Cup Sim-to-Real & MuJoCo Studio
.venv/bin/python -m conveyor_sorting.cli.verify_graspgen_conveyor
.venv/bin/python -m conveyor_sorting.cli.verify_sam3_conveyor
.venv/bin/python -m conveyor_sorting.cli.verify_cup_sim2real --mode sim
.venv/bin/python -m mujoco.studio.viewer \
  --plugins=integrations/mujoco_studio/sim_plugin.py,integrations/mujoco_studio/viewer_plugin.py

# Unit tests (sorting, async analyzer, Qwen routing, GraspGen adapter: 63/63 passing)
MUJOCO_GL=egl .venv/bin/python -m pytest -v \
  tests/test_async_scene_analyzer.py tests/test_graspgen_adapter.py \
  tests/test_qwen_vlm_routing.py tests/test_sim2real_adapter.py
```

---

## Repository Structure

| Directory | Role |
| --- | --- |
| [`conveyor_sorting/perception/`](conveyor_sorting/perception/) | `BackgroundSceneAnalyzer` & `SharedWorldState` (`async_scene_analyzer.py`), `QwenVLMRemoteClient`, `GraspGenRemoteClient`, `SAM3RemoteClient`, RGB belt tracking. |
| [`conveyor_sorting/control/`](conveyor_sorting/control/) | LiteArm & YAM cookie controllers, `LiteArmIk`, and multi-item conveyor sorting controller. |
| [`conveyor_sorting/simulation/`](conveyor_sorting/simulation/) | MuJoCo cookie-pack and multi-item conveyor scene builders, procedural assets, and sorting zones. |
| [`conveyor_sorting/cli/`](conveyor_sorting/cli/) | Real-robot sorting (`sort_items_boxes_live.py`), hand-eye calibration (`calibrate_handeye_live.py`), viewers, eval, and verification scripts. |
| [`litearm_sim2real/`](litearm_sim2real/) | `PickPlaceBoxController`, MuJoCo FK safety fences, real/sim device adapters (`real_devices.py`, `sim_devices.py`), calibration loader (`config_cal.py`), and cup task. |
| [`thor_sam3_server/`](thor_sam3_server/) & [`thor_vlm_graspgen_server/`](thor_vlm_graspgen_server/) | Jetson Thor edge servers for SAM 3 (`:8765`), RealSense RGB-D (`:8766`), Qwen3.5-9B Docker (`:8767`), and GraspGen 6-DoF Docker (`:8768`). |
| [`hardware_config/`](hardware_config/) & [`config/`](config/) | D405 (`hardware_config/d405/`) and D435i (`hardware_config/d435i/`) hand-eye calibrations; controller & scene configs in `config/`. |
| [`integrations/`](integrations/) | MuJoCo Studio sidecar plugins and PhyAgentOS runtime profile installer. |
| [`tests/`](tests/) & [`docs/`](docs/) | Unit tests, [LiteArm architecture](docs/litearm-architecture.md), [controller parameters](docs/litearm-controller.md), [user guide](README_SORTING_USER.md), and [handoff notes](HANDOFF_SORTING.md). |
| [`outputs/`](outputs/) | Curated simulation & real-robot demos (`headcamera/`, `previews/`, `sam3_real/`, `graspgen_real/`, `simulation/`); new local runs remain git-ignored. |
