[English](README.md) | 简体中文

本项目为使用 LiteArm SE + LiteGrip 或 I2RT YAM Pro 的开发者提供 MuJoCo 传送带分拣。项目包含
饼干包装和多物品场景、视觉引导的分拣控制，以及一个可在仿真和真机上共用控制器的 LiteArm 翻杯任务。

# 传送带抓取与分拣

| 目录 | 职责 |
| --- | --- |
| [`conveyor_sorting/simulation/`](conveyor_sorting/simulation/) | 搭建饼干和多物品工位、生成场景资产、布置物品和分拣区。 |
| [`conveyor_sorting/perception/`](conveyor_sorting/perception/) | RGB 定位、传送带跟踪、物品识别，以及翻杯感知共用的 SAM 3 客户端。 |
| [`conveyor_sorting/control/`](conveyor_sorting/control/) | LiteArm 和 YAM 饼干控制器、LiteArm 逆运动学、多物品分拣控制器。 |
| [`conveyor_sorting/cli/`](conveyor_sorting/cli/) | 交互查看、评估验证、视频渲染、资产生成和在线手眼标定。 |
| [`litearm_sim2real/`](litearm_sim2real/) | 杯子定位、翻杯控制、安全与逆运动学，以及仿真和真机设备适配。 |
| [`config/`](config/) 和 [`hardware_config/`](hardware_config/) | `config/` 保存传送带控制参数及物品目录。`hardware_config/config/` 保存翻杯任务的标定与位姿。 |
| [`integrations/`](integrations/) 和 [`thor_sam3_server/`](thor_sam3_server/) | PhyAgentOS profile 导出、MuJoCo Studio 插件和独立部署的 SAM 3 服务。 |
| [`assets/`](assets/)、[`tests/`](tests/) 和 [`docs/`](docs/) | 模型与纹理、仓库测试和 LiteArm 控制器说明。 |

## 真机分拣演示视频

LiteArm SE + LiteGrip（SAM 3 + Qwen3.5-9B + GraspGen）头视角真机多物体分拣实录：

| 序号 | 场景 | 视频 |
| --- | --- | --- |
| 1 | 食品分类 | [食品分类.mp4](outputs/sorting/headcamera/食品分类.mp4) |
| 2 | 玩具分类 | [玩具分拣.mp4](outputs/sorting/headcamera/玩具分拣.mp4) |
| 3 | 工具分格收纳 | [工具收纳.mp4](outputs/sorting/headcamera/工具收纳.mp4) |
| 4 | 化妆品入盒 | [化妆品收纳.mp4](outputs/sorting/headcamera/化妆品收纳.mp4) |

## 本地运行

在项目根目录用 Python 3.12 和 `uv` 运行以下命令。LiteArm 环境包含仿真和控制器依赖，
YAM 环境额外包含 I2RT 和 Mink。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

uv venv --python 3.12 .venv-yam
uv pip install --python .venv-yam/bin/python -r requirements-yam.txt
```

控制器默认从 `~/.gemini/config/plugins/robotics` 加载 Skill 脚本。使用其他安装位置或上游
源码副本时，把 `ROBOTICS_PLUGIN_DIR` 设为包含 `skills/` 的目录。例如，上游源码位于
`../robotics-antigravity-plugin` 时运行：

```bash
export ROBOTICS_PLUGIN_DIR="$(realpath ../robotics-antigravity-plugin/plugins/robotics)"
```

饼干控制器使用 `rgb-object-localization`，YAM Pro 还使用 `i2rt-yam-ik`。有本地 Skill 脚本
即可运行这些控制器。用 Antigravity 协助开发时，将本项目作为工作区打开并安装
[Robotics Plugin](https://github.com/google-deepmind/robotics-antigravity-plugin)。

LiteArm 使用 `assets/litearm/` 中的 PyRUA 派生模型。如果当前工作区缺少该目录，从本地导出包
恢复并核对校验清单。模型的再分发许可尚待核实，资产包保留在本地。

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

交互 viewer 需要图形界面。评估 JSON 和渲染视频写入 `outputs/`。参见
[LiteArm 控制器参数](docs/litearm-controller.zh-CN.md)及[设计说明](docs/litearm-architecture.zh-CN.md)。

## 多物品和翻杯任务

在项目根目录运行以下命令。Studio 命令打开交互窗口。SAM 3 实验需要启动服务，并设置
`SAM3_SERVER_URL`。部署文件位于 [`thor_sam3_server/`](thor_sam3_server/)。

```bash
.venv/bin/python -m conveyor_sorting.cli.viewer_litearm --multi-item --seed 42
.venv/bin/python -m mujoco.studio.viewer \
  --plugins=integrations/mujoco_studio/sim_plugin.py,integrations/mujoco_studio/viewer_plugin.py
.venv/bin/python -m conveyor_sorting.cli.verify_sam3_conveyor
```

翻杯仿真需要 Sim-to-Real 环境，其中包括 `robosim_gauntlet`、`mujoco_playground`
及 `litearm_sim2real/` 使用的设备适配依赖。可用 `--help` 查看翻杯与标定命令的选项。

```bash
.venv/bin/python -m conveyor_sorting.cli.verify_cup_sim2real --mode sim
.venv/bin/python -m conveyor_sorting.cli.calibrate_handeye_live --help
```

安装 pytest 和 Sim-to-Real 依赖后，在项目根目录运行 `.venv/bin/python -m pytest`。

## 接入 PhyAgentOS

准备一份新的 PyRUA 版 `robot-control-sim-litearm` 0.1.16 Skill，包含
`mujoco-litearm-stack-blocks` 基础 profile。平级的 PhyAgentOS 工作区提供
[构建说明](../PhyAgentOS/PhyAgentOS-core/example/robot-control-sim-litearm-pyrua/README_zh.md)。
将 `COOKIE_SIMULATOR_SOURCE` 设为 `operator-simulator-mujoco` 1.1.1 源码目录。以下命令
从项目根目录运行。生成的 dataflow 会记录运行时 Python 路径，因此把运行环境放在
`~/.PhyAgentOS/venvs/` 下。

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

已包含饼干分拣 profile 的 Skill 可以直接使用启动命令。安装脚本会拒绝覆盖已有的任务
profile。传送带默认停止。示例速度让夹爪进入取料区后，传送带沿 −Y 方向以 1 mm/s 运转。
移动版通过 `mujoco/cookie_scene_state` 发布皮带速度、目标和接触遥测。两种配置均提供四路
PNG 相机图像，以及包装和料盒位姿。

## 本地实验记录

11 月 20 日的两轮 Antigravity / Astra 实验位于 `recordings/`。静止传送带实验包含提示词、
图像和抓稳验证及任务导出。移动传送带实验包含预检、接触与皮带遥测、验证脚本和任务导出。
其中的路径、运行时状态和日志均为本地记录。已随仓库提交的 2026-11-30 真机运行记录
保留在 `outputs/` 中；此后新生成的输出、`recordings/`、`backups/`、虚拟环境、生成资产、
本地 LiteArm 模型及第三方源码副本均由 Git 忽略。
