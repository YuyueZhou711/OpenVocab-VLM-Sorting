[English](litearm-architecture.md) | 简体中文

本文记录 LiteArm 饼干分拣演示的播放速度、抓取流程，以及本地控制器与 Antigravity 的职责。

# LiteArm 演示视频倍速、抓取策略与 Agent / 控制器职责划分说明

## 一、演示视频倍速与当前抓取策略

### 1. 当前演示视频是一倍速（1x）的吗？

**是的，严格为 1x 实时速度。**

在 [render_video.py](../conveyor_sorting/cli/render_video.py) 中：
- 仿真步长 `dt = 0.002s`，视频帧率 `fps = 30`，因此每经过 `frame_period = 1/30 s` 的**仿真时间**才会抽取并写入 1 帧视频（[render_video.py](../conveyor_sorting/cli/render_video.py)）。
- 8 块饼干演示视频 [litearm_cookie_sorting.mp4](../outputs/simulation/litearm/litearm_cookie_sorting.mp4) 共渲染 **690 帧**，视频播放时长 `690 / 30 = 23.00s`，与物理仿真时长 `22.99s` 完全一致（即 `1x` 真实物理时间比例，右上角角标也标示为 `1x`）。

---

### 2. 当前抓取策略是如何实现的？

整套抓取策略属于 **“俯视 RGB 视觉伺服追踪 + 前馈预测拦截 + 同步随动顶抓”** 的闭环流程，核心实现在 [litearm_controller.py](../conveyor_sorting/control/litearm_controller.py)（参数全部外置在 [litearm_controller_params.yaml](../config/litearm_controller_params.yaml)）：

1. **俯视 RGB 感知与机械臂自遮挡过滤**（[litearm_controller.py](../conveyor_sorting/control/litearm_controller.py)、[perception.py](../conveyor_sorting/perception/rgb.py)）
   - 仅使用 `overhead_camera` 图像与机器人关节编码器（绝不读取饼干真值坐标）。
   - 每 `0.10s` 通过关节正运动学 `build_robot_mask_from_fk()` 将当前机械臂与夹爪投影到俯视图并挖除，避免误检自身；随后分割橘/棕色包装袋，并通过 `full_blob_min_area_px (1650 px)` 过滤被机械臂边缘局部遮挡的碎块，防止航向角和质心漂移。
   - `BeltCookieTracker` 持续匹配目标并在线估计传送带速度 `belt_vy_mps`，用 `predict_xy(t)` 外推未来任意时刻的位置。

2. **目标挑选与等待触发**（`_select_next_cookie`：[litearm_controller.py](../conveyor_sorting/control/litearm_controller.py)）
   - 在可拦截区间 `intercept_min_y_m (-0.18 m) .. intercept_max_y_m (+0.28 m)` 内，按 `selection_policy` 排序选取目标（默认为 `most_downstream`，即优先抓最下游、快离开工位的饼干；也可改为 `upstream_first` / `orange_first` / `brown_first`）。
   - 若目标还在上游 `y > wait_trigger_y_m (0.22 m)`，机械臂停在左侧停泊位 `park_xyz_m` 等待，避免遮挡视场。

3. **顶抓姿态与四阶段随动控制**（`run_episode`：[litearm_controller.py](../conveyor_sorting/control/litearm_controller.py)）
   - **抓取朝向（短边对称抓取）**：饼干宽 `6.6 cm`、长 `8.6 cm`，夹爪最大全开约 `8.5 cm`。控制器通过 `_compute_jaw_yaw()` 将识别到的饼干轴向角折叠到 `[-π/2, π/2]` 并限幅 `±0.45 rad`，通过 `LiteArmIk` 保持垂直顶抓（`topdown_pitch_deg: 90°`），使两指正好卡在较窄的 `6.6 cm` 两侧夹持。
   - **Phase 1 预测悬停接近（0.42s）**：按当前时刻 + 接近耗时 `t_approach_s` 预测饼干未来 `(x, y)`，以五次多项式（minimum-jerk）轨迹平滑移动到饼干上方 `hover_tcp_z_m = 0.172 m`；到达后再读取最新视觉跟踪位姿修正偏差。
   - **Phase 2 动态随动下降（0.28s）**：Z 轴从 `0.172 m` 平滑降到 `pick_tcp_z_m = 0.116 m`（指垫底面距传送带 `2 mm` 间隙，既不碰带又能稳稳包住饼干主体），同时每隔 5 个仿真步（`0.01s`）结合前瞻补偿 `descend_lead_s = 0.040s` 重算一次 7-DOF IK，让夹爪边下降边以传送带速度水平同步平移。
   - **Phase 3 随动柔顺闭合（0.24s + 0.04s 稳定）**：夹爪按 smoothstep 曲线从全开 `0.0425 m` 收拢到 `grasp_opening_m = 0.015 m`（同时受 `grasp_force_limit_n = 20.0 N` 执行器力限幅，防止捏坏），期间继续带前瞻 `close_lead_s = 0.025s` 随动追踪传送带，确保合拢瞬间手指与饼干相对静止。

4. **编码器抓稳校验与分拣落盒**（[litearm_controller.py](../conveyor_sorting/control/litearm_controller.py)）
   - 闭合后读取单指编码器开度 `held_gap`：若在 `[0.022, 0.039] m` 之间判定抓稳；若超出范围（空夹或滑脱），则张爪退回停泊位并计入 `missed_picks` 重新识别。
   - 抓稳后先垂直抬升至 `lift_tcp_z_m = 0.195 m` 避开其他饼干与纸盒侧壁，再按 `class_to_box` 与当前盒内已放数量选取多层槽位（前 2 块放底层 `box_drop_tcp_z_m = 0.107 m`，第 3 块起抬高到 `box_drop_stack_tcp_z_m = 0.132 m` 叠放），开爪释放后退出；若此时已有下一块可抓饼干则**直接连续衔接下一轮**，无需每次回停泊位。

---

## 二、Agent 与本地运动控制程序的职责边界

本节描述 **Antigravity + Hydrogen + Robotics Plugin + 本地运动控制器** 的开发流程。另有通过 PhyAgentOS Gateway 发出运动指令的实验路径，见[项目说明](../README.zh-CN.md#接入-phyagentos)。

一句话总结：**运行时的感知、规划、抓取全部由本地控制器确定性完成（Agent 不介入实时控制回路）；Agent 只在“编写代码、诊断问题、自然语言改参数、自动验证”时参与。**

### 1. 完全由【本地运动控制程序】参与的部分（实时闭环、零 Agent 介入）

当运行 [eval_litearm.py](../conveyor_sorting/cli/eval_litearm.py)、[viewer_conveyor_litearm.py](../conveyor_sorting/cli/viewer_litearm.py) 或 [render_video.py](../conveyor_sorting/cli/render_video.py) 时，**没有任何大模型或 Agent 参与决策或发送指令**，全过程在本地 Python + MuJoCo 中以毫秒级确定性运行：

1. **RGB 视觉感知与自遮挡过滤**（[perception.py](../conveyor_sorting/perception/rgb.py)、[litearm_ik.py](../conveyor_sorting/control/litearm_ik.py)）
   - 每 `0.10 s` 渲染一次 `overhead_camera` RGB 图像；
   - 通过编码器关节角 + 正运动学（`build_robot_mask_from_fk`）将机械臂投影并掩码遮挡；
   - 按传统 CV（HSV/RGB 颜色分割、形态学滤波、轮廓最小面积过滤 `full_blob_min_area_px`、射线-平面投影、PCA 求饼干偏航角）定位与分类饼干；
   - 通过 `BeltCookieTracker` 在线拟合传送带速度并预测未来位置。
2. **分拣决策与排队调度**（[litearm_controller.py](../conveyor_sorting/control/litearm_controller.py)）
   - `_select_next_cookie()` 根据 `litearm_controller_params.yaml` 中的规则（`selection_policy`、`class_to_box`、可拦截 Y 轴窗口、每盒上限）实时排序挑选下一块目标。
3. **7-DOF 逆运动学与随动轨迹控制**（[litearm_ik.py](../conveyor_sorting/control/litearm_ik.py)、[litearm_controller.py](../conveyor_sorting/control/litearm_controller.py)）
   - 阻尼最小二乘 7-DOF 雅可比 IK 实时解算关节角（约 0.15 ms/次）；
   - 五次多项式（minimum-jerk）生成悬停接近、带前瞻的随动下降、同步闭合、抬升、多槽位双层放盒轨迹；
   - 500 Hz 物理步进驱动执行器（并执行夹爪 `grasp_force_limit_n` 力限幅）。
4. **抓稳判定与物理验收**（[litearm_controller.py](../conveyor_sorting/control/litearm_controller.py)）
   - 仅读取夹爪编码器开度 `held_gap` 判断是否空夹或滑脱；
   - Episode 结束后静置 1.0 s，执行 `evaluate_settled_state()` 检查每块饼干是否落入对应纸盒。

### 2. 【Agent（Antigravity + Hydrogen + Plugin）】参与的部分（离线开发、调试与自然语言调参）

Agent 的角色是**开发者身边的机器人工程与调参助手**，在控制回路之外负责以下工作：

1. **初始程序构建与环境适配**
   - 分析场景结构、末端坐标系与工作空间可达性，编写 [litearm_ik.py](../conveyor_sorting/control/litearm_ik.py)、[litearm_controller.py](../conveyor_sorting/control/litearm_controller.py)、参数表 [litearm_controller_params.yaml](../config/litearm_controller_params.yaml) 及测试工具。
2. **闭环诊断与代码迭代修复**
   - 遵循 Robotics 插件的分阶段验证与视频核查流程，运行 [stage_verify_litearm.py](../conveyor_sorting/cli/stage_verify_litearm.py) 与 [eval_litearm.py](../conveyor_sorting/cli/eval_litearm.py)；
   - 通过诊断日志与俯视图像排查异常（例如定位出 `robot_mask` 局部遮挡引发航向角跳变的问题，并补齐 `full_blob_min_area_px` 过滤使 `missed` 从 1 降为 0）；
   - 查看渲染视频和采样拼图（如 [litearm_video_contact_sheet.png](../outputs/simulation/litearm/litearm_video_contact_sheet.png)），检查是否碰撞、过抓、叠放倾倒或 UI 遮挡。
3. **自然语言驱动的参数修改与需求响应**
   - **参数级需求**（例如：“降低夹爪力度防压坏”、“先抓橘色”、“把两类盒对调”、“增大/减小采样周期”）：Agent 将自然语言映射为 [litearm_controller_params.yaml](../config/litearm_controller_params.yaml) 中的参数改动（或 `python -m conveyor_sorting.cli.eval_litearm --set` 覆写），依靠 `validate_controller_params()` 拦截危险值（如防撞带底高度限制），再自动运行仿真验证结果。
   - **代码/展示级需求**（例如：“增加饼干数量重新跑一轮，并把 Wrist Camera View 画面框调小至 1/2”）：Agent 修改场景批量、双层槽位上限及 [render_video.py](../conveyor_sorting/cli/render_video.py) 的 HUD 布局，并在项目的 Python 环境中完成回归验证与视频重渲染。

### 3. 两者的边界示意图

```text
开发者自然语言指令 ("抓轻一点" / "加到8块饼干" / "先抓橘色")
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  Agent (Antigravity + Hydrogen + Plugin)   [离线 / 非实时] │
│  • 修改参数 YAML / 控制器代码 / 评估场景                     │
│  • 执行 stage_verify / eval / render_video 验证并审阅拼图   │
└──────────────────────────┬───────────────────────────────┘
                           │ 写入参数 / 更新代码
                           ▼
┌──────────────────────────────────────────────────────────┐
│  本地运动控制程序 (Python + MuJoCo)          [在线 / 实时闭环] │
│  overhead_camera RGB + 编码器 FK 掩码 ─▶ 追踪选目标 ─▶       │
│  7-DOF Jacobian IK ─▶ 随动抓取/限力闭合 ─▶ 码放入盒          │
└──────────────────────────────────────────────────────────┘
```
