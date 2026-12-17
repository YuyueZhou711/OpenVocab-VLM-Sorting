<div align="center">

# Conveyor Sorting · 开放词汇 Sim-to-Real 智能分拣系统

**LiteArm SE + LiteGrip（真机）与 I2RT YAM Pro（仿真）多箱 / 多格自主视觉分拣**  
**100% 本地 Jetson Thor 边缘感知栈（`SAM 3` + `Qwen3.5-9B` + `GraspGen 6-DoF`）· 基于 MuJoCo 与 Antigravity Robotics Plugin 构建**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![MuJoCo](https://img.shields.io/badge/Sim-MuJoCo-00599C)](https://mujoco.org/) [![Jetson Thor](https://img.shields.io/badge/Edge-Jetson%20Thor-76B900?logo=nvidia&logoColor=white)](thor_vlm_graspgen_server/README.md) [![Antigravity Robotics](https://img.shields.io/badge/Plugin-Robotics-4285F4)](https://github.com/google-deepmind/robotics-antigravity-plugin)

[English](README.md) | 简体中文

</div>

---

## 项目简介

本项目面向桌面多物体与传送带分拣场景，提供从 **MuJoCo 物理仿真** 到 **真机端到端闭环抓取** 的完整解决方案（真机基于 **LiteArm SE 7-DoF 机械臂 + LiteGrip 80 mm 柔顺夹爪 + Intel RealSense D405 / D435i**，仿真同时支持 **LiteArm** 与 **I2RT YAM Pro**）。

真机运行时 **0.000 s 依赖云端 VLM**：目标分割（`SAM 3`）、开放词汇语义路由（`Qwen3.5-9B`）、RGB-D 相机流（`RealSense`）与 6-DoF 抓取姿态生成（`GraspGen`）全部本地部署于 **Jetson Thor**，并配合后台异步场景监听线程实现**边抓边识、中途加物自动衔接**。

---

## 演示展示

### 真机开放词汇分拣实录（头视角 D405）

<table>
  <tr>
    <td align="center" width="50%">
      <strong>1. 食品分类</strong><br />
      <sub>柔性食物柔顺抓取 → 玻璃盘 · 瓶装饮品 → 木托盘</sub><br /><br />
      <img src="outputs/previews/food_sorting.gif" alt="食品分类演示" width="420" /><br />
      <a href="outputs/sorting/headcamera/食品分类.mp4">▶ 查看完整 720p 原视频 (37s)</a>
    </td>
    <td align="center" width="50%">
      <strong>2. 玩具分类</strong><br />
      <sub>开放词汇语义识别与多类玩具自动分箱</sub><br /><br />
      <img src="outputs/previews/toy_sorting.gif" alt="玩具分类演示" width="420" /><br />
      <a href="outputs/sorting/headcamera/玩具分拣.mp4">▶ 查看完整 720p 原视频 (41s)</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>3. 工具分格收纳</strong><br />
      <sub>多格收纳盒独立格位精准分配（<code>cell_1</code> 等）</sub><br /><br />
      <img src="outputs/previews/tool_organization.gif" alt="工具分格收纳演示" width="420" /><br />
      <a href="outputs/sorting/headcamera/工具收纳.mp4">▶ 查看完整 720p 原视频 (31s)</a>
    </td>
    <td align="center" width="50%">
      <strong>4. 化妆品入盒</strong><br />
      <sub>偏心长物重心补偿，稳定居中放入圆形礼盒</sub><br /><br />
      <img src="outputs/previews/cosmetics_boxing.gif" alt="化妆品入盒演示" width="420" /><br />
      <a href="outputs/sorting/headcamera/化妆品收纳.mp4">▶ 查看完整 720p 原视频 (23s)</a>
    </td>
  </tr>
</table>

### 真机第三视角与 MuJoCo 传送带仿真

<table>
  <tr>
    <td align="center" width="50%">
      <strong>真机双箱分拣实拍（第三视角）</strong><br />
      <sub>LiteArm SE + LiteGrip 桌面多物体分拣</sub><br /><br />
      <img src="outputs/previews/litearm_sorting_demo.gif" alt="LiteArm 真机侧拍演示" height="320" /><br />
      <a href="outputs/litearm_sorting_demo.mp4">▶ 查看完整视频 (41s)</a>
    </td>
    <td align="center" width="50%">
      <strong>MuJoCo 传送带多物体仿真分拣</strong><br />
      <sub>动态传送带多类别物品抓取并投入四色料盒</sub><br /><br />
      <img src="outputs/previews/sim_conveyor_sorting.gif" alt="MuJoCo 传送带仿真演示" width="420" /><br />
      <a href="outputs/sim_conveyor_sorting.mp4">▶ 查看完整 720p 视频 (19s)</a>
    </td>
  </tr>
</table>

---

## 系统架构

```mermaid
flowchart LR
  subgraph WS["工作站（控制与安全校验）"]
    CLI["sort_items_boxes_live.py"]
    BG["BackgroundSceneAnalyzer<br/>Level-1 RGB-D 变化检测 + Level-2 后台识别"]
    STATE["SharedWorldState<br/>箱体 · 待抓队列 · 语义缓存"]
    CTRL["PickPlaceBoxController<br/>MuJoCo FK 围栏 · 重力下垂补偿 · 柔顺抓取"]
    HW["LiteArm SE (USB CDC) + LiteGrip (can0)"]
    CLI --> STATE
    BG <--> STATE
    CLI --> CTRL --> HW
  end

  subgraph THOR["Jetson Thor 本地四服务（0s 云端介入）"]
    CAM[":8766 RealSense D405 / D435i<br/>1280×720@30fps RGB-D"]
    SAM[":8765 SAM 3<br/>开放词汇分割掩码"]
    QWEN[":8767 Qwen3.5-9B (BF16)<br/>物品识别与分箱路由"]
    GG[":8768 GraspGen 6-DoF<br/>点云 6-DoF 抓取姿态生成"]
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

### 核心特性

- **本地三阶段感知与抓取管线**：
  1. **SAM 3（`:8765`）**：开放类别物体与多样容器分割（纸箱、玻璃盘、木托盘、圆形礼盒、多格收纳盒等）。
  2. **Qwen3.5-9B（`:8767`）**：开放词汇物体识别、自动归纳箱体主题（`box_themes`），支持自然语言路由规则（`--vlm-instruction`）。
  3. **GraspGen（`:8768`）**：基于点云生成 6-DoF 抓取姿态并转换至 LiteGrip `pad_tcp` 坐标系，支持 GPU 碰撞过滤。
- **三种运行模式**（[`conveyor_sorting/cli/sort_items_boxes_live.py`](conveyor_sorting/cli/sort_items_boxes_live.py)）：
  - **后台异步 Qwen + Express 极速模式（默认）**：`NovelForegroundTracker`（`~10.8 ms` 射线 LUT 投影）结合 `BackgroundSceneAnalyzer` 在机械臂运动期间自动发现/分类新放入物品，并按需在后台预计算 GraspGen（命中缓存时 `gg = 0.000 s`）。
  - **持续守候模式（`--continuous`）**：桌面清空后停在无遮挡观察位 `OBSERVE_POSE_Q`，放入新物品自动恢复分拣。
  - **同步扫描模式（`--no-async-qwen`，可选 `--fast-chain`）**：主线程顺序扫描与抓放，适合消融对比与调试。
- **物理安全与自适应抓取**：
  - **柔性物体力控抓取**：对面包、汉堡、蛋糕等可压缩物体采用力控半闭策略（`4.5 N` 目标夹持力），刚性物体保持全闭。
  - **偏心长物重心补偿**：沿夹持轴向修正 `drop_xy`，确保长瓶、喷雾与工具稳落容器中心。
  - **多层安全防护**：双 `MjData` 线程安全机械臂掩码、径向重力下垂补偿、固件载荷前馈（`0.58 kg`）、抬升力空抓拦截（`--min-lift-force-n 5.0`）及关节限速（`1.20 rad/s`）。
- **实机时延参考**（详见 [HANDOFF_SORTING.md](HANDOFF_SORTING.md)）：
  - 单次取放运动时长 `motion_s`：**`7.0–9.0 s`**（D405 `4/4` 零空抓实测 `7.06–8.62 s`）。
  - IK 规划耗时：**`0.23–0.67 s`** · 按需 GraspGen 耗时：**`0.375–0.432 s`**（后台预计算命中时 **`0.000 s`**）。

---

## 快速开始

### 1. 安装环境

在项目根目录使用 Python 3.12 与 `uv` 创建虚拟环境：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 可选：I2RT YAM Pro 仿真环境（额外包含 i2rt 与 Mink）
uv venv --python 3.12 .venv-yam
uv pip install --python .venv-yam/bin/python -r requirements-yam.txt
```

> **Antigravity Robotics Plugin**：控制器默认从 `~/.gemini/config/plugins/robotics` 加载 `rgb-object-localization` 与 `i2rt-yam-ik` 等 Skill 脚本；若使用其他本地路径，请设置环境变量 `ROBOTICS_PLUGIN_DIR` 指向 [robotics-antigravity-plugin](https://github.com/google-deepmind/robotics-antigravity-plugin)。

若本地缺少 `assets/litearm/` 模型包，可从本地导出包恢复并校验：

```bash
mkdir -p assets/litearm
tar -xzf ../PhyAgentOS/exports/litearm_full_20261124.tar.gz --strip-components=1 -C assets/litearm
(cd assets/litearm && sha256sum -c SHA256SUMS)
```

### 2. Jetson Thor 服务与真机硬件检查

在 Thor 上启动 Qwen3.5-9B 与 GraspGen 服务（详见 [thor_vlm_graspgen_server/README.md](thor_vlm_graspgen_server/README.md)，注意勿触碰 `:8000` 端口）并检查健康状态：

```bash
THOR_IP=192.168.55.1  # 或局域网 Thor IP，如 192.168.31.180
for p in 8765 8766 8767 8768; do echo -n ":$p -> "; curl -sS http://$THOR_IP:$p/health; echo; done
```

配置 LiteGrip CAN 总线（`1 Mbps`）：

```bash
sudo ip link set can0 type can bitrate 1000000 && sudo ip link set can0 up
```

### 3. 启动真机分拣（D405）

> **注意**：当前源码 `DEFAULT_CONFIG_DIR` 默认指向 `hardware_config/d435i`，使用 D405 时请务必显式传入 `--config-dir hardware_config/d405` 与 `--camera-url`。上真机前建议先运行只读 `--mode probe` 预检。

```bash
# 1) 只读视觉与安全围栏预检（不驱动电机）
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode probe \
  --config-dir hardware_config/d405 \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen --use-graspgen

# 2) 后台异步 Qwen + Express 模式（推荐默认）
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode real --go \
  --config-dir hardware_config/d405 \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen --use-graspgen

# 3) 持续监听模式（空桌停在 OBSERVE_POSE_Q 等待新物品）
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode real --go \
  --config-dir hardware_config/d405 \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen --use-graspgen --continuous --idle-timeout-s 120

# 4) 同步 + --fast-chain 模式并指定自然语言分箱规则
MUJOCO_GL=egl .venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode real --go --no-async-qwen --fast-chain \
  --config-dir hardware_config/d405 \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen --use-graspgen \
  --vlm-instruction "Put food/bread/snacks into white_box, and put beverages/bottles into brown_box."
```

### 4. MuJoCo 仿真、Studio 与单元测试

```bash
# LiteArm 与 YAM 仿真评估及可视化
.venv/bin/python -m conveyor_sorting.cli.stage_verify_litearm --stage all
.venv/bin/python -m conveyor_sorting.cli.eval_litearm
.venv/bin/python -m conveyor_sorting.cli.viewer_litearm --demo
.venv/bin/python -m conveyor_sorting.cli.viewer_litearm --multi-item --seed 42
MUJOCO_GL=egl .venv-yam/bin/python -m conveyor_sorting.cli.eval_yam

# GraspGen / SAM 3 / 翻杯 Sim-to-Real 与 MuJoCo Studio
.venv/bin/python -m conveyor_sorting.cli.verify_graspgen_conveyor
.venv/bin/python -m conveyor_sorting.cli.verify_sam3_conveyor
.venv/bin/python -m conveyor_sorting.cli.verify_cup_sim2real --mode sim
.venv/bin/python -m mujoco.studio.viewer \
  --plugins=integrations/mujoco_studio/sim_plugin.py,integrations/mujoco_studio/viewer_plugin.py

# 单元测试（异步分析、GraspGen 适配、Qwen 路由与 Sim2Real：63/63 通过）
MUJOCO_GL=egl .venv/bin/python -m pytest -v \
  tests/test_async_scene_analyzer.py tests/test_graspgen_adapter.py \
  tests/test_qwen_vlm_routing.py tests/test_sim2real_adapter.py
```

---

## 仓库目录结构

| 目录 | 说明 |
| --- | --- |
| [`conveyor_sorting/perception/`](conveyor_sorting/perception/) | `BackgroundSceneAnalyzer` 与 `SharedWorldState`（`async_scene_analyzer.py`）、`QwenVLMRemoteClient`、`GraspGenRemoteClient`、`SAM3RemoteClient` 及 RGB 传送带跟踪。 |
| [`conveyor_sorting/control/`](conveyor_sorting/control/) | LiteArm / YAM 饼干控制器、`LiteArmIk` 与多物品分拣控制器。 |
| [`conveyor_sorting/simulation/`](conveyor_sorting/simulation/) | MuJoCo 饼干与多物品传送带场景构建、程序化资产与分拣区。 |
| [`conveyor_sorting/cli/`](conveyor_sorting/cli/) | 真机分拣入口（`sort_items_boxes_live.py`）、手眼标定（`calibrate_handeye_live.py`）、交互查看与验证脚本。 |
| [`litearm_sim2real/`](litearm_sim2real/) | `PickPlaceBoxController`、MuJoCo FK 安全围栏、真机/仿真设备适配（`real_devices.py`、`sim_devices.py`）、标定加载（`config_cal.py`）与翻杯任务。 |
| [`thor_sam3_server/`](thor_sam3_server/) 与 [`thor_vlm_graspgen_server/`](thor_vlm_graspgen_server/) | Jetson Thor 边缘端服务：SAM 3（`:8765`）、RealSense RGB-D（`:8766`）、Qwen3.5-9B Docker（`:8767`）与 GraspGen 6-DoF Docker（`:8768`）。 |
| [`hardware_config/`](hardware_config/) 与 [`config/`](config/) | D405（`hardware_config/d405/`）与 D435i（`hardware_config/d435i/`）手眼标定；`config/` 保存控制器与场景参数。 |
| [`integrations/`](integrations/) | MuJoCo Studio 插件与 PhyAgentOS profile 导出工具。 |
| [`tests/`](tests/) 与 [`docs/`](docs/) | 单元测试、[LiteArm 架构说明](docs/litearm-architecture.zh-CN.md)、[控制器参数](docs/litearm-controller.zh-CN.md)、[用户手册](README_SORTING_USER.md)与[交接文档](HANDOFF_SORTING.md)。 |
| [`outputs/`](outputs/) | 已归档的真机与仿真演示（`headcamera/`、`previews/`、`sam3_real/`、`graspgen_real/`、`simulation/`）；本地新运行输出默认由 Git 忽略。 |
