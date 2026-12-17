English | [简体中文](README.zh-CN.md)

This project provides MuJoCo conveyor sorting for developers using LiteArm SE
with LiteGrip or I2RT YAM Pro. It includes cookie-pack and multi-item scenes,
vision-guided sorting, and a separate LiteArm cup inversion task that shares
its controller between simulation and hardware.

# Conveyor pick-and-sort

| Directory | Role |
| --- | --- |
| [`conveyor_sorting/simulation/`](conveyor_sorting/simulation/) | Builds the cookie-pack and multi-item workstations, generates scene assets, and places items and sorting zones. |
| [`conveyor_sorting/perception/`](conveyor_sorting/perception/) | RGB localization, belt tracking, item recognition, and the SAM 3 client shared with cup perception. |
| [`conveyor_sorting/control/`](conveyor_sorting/control/) | LiteArm and YAM cookie controllers, LiteArm IK, and the multi-item sorting controller. |
| [`conveyor_sorting/cli/`](conveyor_sorting/cli/) | Viewers, evaluation and verification scripts, video rendering, asset generation, and live hand-eye calibration. |
| [`litearm_sim2real/`](litearm_sim2real/) | Cup localization and inversion controller, safety and IK, plus simulated and real device adapters. |
| [`config/`](config/) and [`hardware_config/`](hardware_config/) | Conveyor controller parameters and item catalog in `config/`. Cup task calibration and poses in `hardware_config/config/`. |
| [`integrations/`](integrations/) and [`thor_sam3_server/`](thor_sam3_server/) | PhyAgentOS profile export, MuJoCo Studio plugins, and the separately deployed SAM 3 server. |
| [`assets/`](assets/), [`tests/`](tests/) and [`docs/`](docs/) | Models and textures, repository tests, and LiteArm controller references. |

## Real-machine sorting demos

Head-camera recordings of real-machine multi-item sorting with LiteArm SE + LiteGrip (SAM 3 + Qwen3.5-9B + GraspGen):

| # | Scenario | Video |
| --- | --- | --- |
| 1 | Food Sorting (食品分类) | [食品分类.mp4](outputs/sorting/headcamera/食品分类.mp4) |
| 2 | Toy Sorting (玩具分类) | [玩具分拣.mp4](outputs/sorting/headcamera/玩具分拣.mp4) |
| 3 | Tool Compartment Organization (工具分格收纳) | [工具收纳.mp4](outputs/sorting/headcamera/工具收纳.mp4) |
| 4 | Cosmetics Boxing (化妆品入盒) | [化妆品收纳.mp4](outputs/sorting/headcamera/化妆品收纳.mp4) |

## Run locally

Run from the project root with Python 3.12 and `uv`. The LiteArm environment
contains the simulator and controllers, and the YAM environment adds I2RT and
Mink.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

uv venv --python 3.12 .venv-yam
uv pip install --python .venv-yam/bin/python -r requirements-yam.txt
```

The controllers load skill scripts from `~/.gemini/config/plugins/robotics` by
default. Set `ROBOTICS_PLUGIN_DIR` to the directory that contains `skills/` if
you use another installation or an upstream checkout. For example, with a
checkout in `../robotics-antigravity-plugin`:

```bash
export ROBOTICS_PLUGIN_DIR="$(realpath ../robotics-antigravity-plugin/plugins/robotics)"
```

The cookie controllers use `rgb-object-localization` and, for YAM Pro,
`i2rt-yam-ik`. They run locally with the skill scripts on disk. To use
Antigravity as a development assistant, open this project as its workspace and
install the [Robotics plugin](https://github.com/google-deepmind/robotics-antigravity-plugin).

LiteArm needs the PyRUA-derived model at `assets/litearm/`. If the directory is
missing in this workspace, restore it from the local export and check its
manifest. Keep the model bundle local while its redistribution terms are
unresolved.

```bash
mkdir -p assets/litearm
tar -xzf ../PhyAgentOS/exports/litearm_full_20261124.tar.gz --strip-components=1 -C assets/litearm
(cd assets/litearm && sha256sum -c SHA256SUMS)
```

```bash
.venv/bin/python -m conveyor_sorting.cli.stage_verify_litearm --stage all
.venv/bin/python -m conveyor_sorting.cli.eval_litearm
.venv/bin/python -m conveyor_sorting.cli.viewer_litearm --demo
.venv/bin/python -m conveyor_sorting.cli.render_video --robot litearm
MUJOCO_GL=egl .venv-yam/bin/python -m conveyor_sorting.cli.eval_yam
```

The interactive viewer needs a display. Evaluation JSON and rendered video are
written to `outputs/`. See [LiteArm controller parameters](docs/litearm-controller.md)
and the [LiteArm design notes](docs/litearm-architecture.md).

## Multi-item and cup tasks

Run these commands from the project root. The Studio command opens an
interactive window. The SAM 3 experiment uses a running server configured by
`SAM3_SERVER_URL`. Its deployment files are in
[`thor_sam3_server/`](thor_sam3_server/).

```bash
.venv/bin/python -m conveyor_sorting.cli.viewer_litearm --multi-item --seed 42
.venv/bin/python -m mujoco.studio.viewer \
  --plugins=integrations/mujoco_studio/sim_plugin.py,integrations/mujoco_studio/viewer_plugin.py
.venv/bin/python -m conveyor_sorting.cli.verify_sam3_conveyor
```

The cup simulation requires the sim-to-real environment with
`robosim_gauntlet`, `mujoco_playground` and the device adapters used by
`litearm_sim2real/`. Use `--help` on the cup runner and calibration command
to inspect their options.

```bash
.venv/bin/python -m conveyor_sorting.cli.verify_cup_sim2real --mode sim
.venv/bin/python -m conveyor_sorting.cli.calibrate_handeye_live --help
```

With pytest and the sim-to-real dependencies installed, run the repository
tests with `.venv/bin/python -m pytest`.

## Connect to PhyAgentOS

Use a fresh `robot-control-sim-litearm` 0.1.16 PyRUA skill with the
`mujoco-litearm-stack-blocks` base profile. The sibling PhyAgentOS workspace
contains the [build instructions](../PhyAgentOS/PhyAgentOS-core/example/robot-control-sim-litearm-pyrua/README.md).
You also need an
`operator-simulator-mujoco` 1.1.1 source tree. Set `COOKIE_SIMULATOR_SOURCE` to
the path to that tree. Run these commands from the project root. The
generated dataflow records the runtime Python path, so the environment lives
under `~/.PhyAgentOS/venvs/`.

```bash
cookie_runtime="$HOME/.PhyAgentOS/venvs/litearm-cookie-sort"
if [ ! -x "$cookie_runtime/bin/python" ]; then
  uv venv --python 3.12 "$cookie_runtime" &&
    uv pip install --python "$cookie_runtime/bin/python" \
      'mujoco==4.0.1' 'dora-rs==0.4.1' 'forge-common==1.0.1' 'forge-msgs==1.2.0' \
      'PyYAML==6.0.3' 'opencv-python-headless==5.1.0.95'
fi

.venv/bin/python integrations/phyagentos/install_cookie_sorting_profile.py \
  --skill-dir "$HOME/.PhyAgentOS/skills/robot-control-sim-litearm" \
  --runtime-python "$cookie_runtime/bin/python" \
  --simulator-source "$COOKIE_SIMULATOR_SOURCE" \
  --belt-speed-mps -0.001

paos skill start robot-control-sim-litearm --profile mujoco-litearm-cookie-sorting
```

An installed copy with the cookie profile can use the start command directly.
Profile generation refuses to overwrite an existing cookie profile. The belt
defaults to stopped. The example speed starts the belt at 1 mm/s in the −Y
direction after the gripper enters the pickup zone. The moving profile emits
`mujoco/cookie_scene_state` for belt, target and contact telemetry. Both
profiles expose four PNG camera streams and the pack and box poses.

## Local experiment records

The two November 20 Antigravity / Astra runs are under `recordings/`. The
stationary-belt run contains prompts, image and grasp verification, and task
exports. The moving-belt run contains preflight checks, contact and belt
telemetry, verification scripts, and a task export. Recorded paths, runtime
state and logs are local artifacts. The curated 2026-11-30 real-machine records
already committed under `outputs/` remain in the repository; new run outputs,
`recordings/`, `backups/`, virtual environments, generated assets, the local
LiteArm model and local third-party checkouts are ignored.
