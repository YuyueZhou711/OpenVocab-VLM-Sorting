[English](litearm-controller.md) | 简体中文

本文面向调试 LiteArm SE + LiteGrip 传送带工位的开发者，说明本地 RGB 感知、7 自由度
逆运动学和移动皮带抓放控制。环境与 Robotics 插件配置见[项目说明](../README.zh-CN.md)。

# LiteArm 工位感知与运动控制器

## 架构

1. **感知与跟踪**（[`rgb.py`](../conveyor_sorting/perception/rgb.py)、[`litearm_ik.py`](../conveyor_sorting/control/litearm_ik.py)）
   - 每隔 `perception.period_s` 渲染 `overhead_camera` 图像（960×720）。
   - 用编码器关节角做正运动学，由 `LiteArmIk.build_robot_mask_from_fk` 投影连杆并屏蔽机械臂和夹爪。控制器的定位输入来自图像和编码器。
   - 分割橙色与棕色包装，按 `full_blob_min_area_px` 过滤被遮挡的残缺轮廓，用射线和平面的交点估计世界坐标 `(x, y, yaw)`，再由 `BeltCookieTracker` 估计皮带速度 `belt_vy_mps`。
2. **逆运动学与控制**（[`litearm_controller.py`](../conveyor_sorting/control/litearm_controller.py)）
   - `LiteArmIk` 用阻尼最小二乘雅可比法求 7 自由度 `litearm_grasp_tcp` 的关节位姿，同时限制关节角并对齐偏航角。
   - `LiteArmCookieSorter` 执行最小加加速度轨迹接近、闭环随动下降和同步夹持。夹持力和目标开度由 `grasp.grasp_force_limit_n` 与 `grasp.grasp_opening_m` 设置。控制器用编码器开度范围判断抓稳，按槽位放入纸盒，并在释放后静置 1.0 秒评估。
3. **参数**（[`litearm_controller_params.yaml`](../config/litearm_controller_params.yaml)）
   - 可让 Hydrogen 按自然语言调整参数，例如降低抓取力度、对调两类投放箱或优先抓橙色。可编辑 YAML，或用 `--set section.key=value` 覆写当次运行的值。`validate_controller_params()` 会校验范围。

## 调参对照表

| 需求 | 参数 | 默认值 | 范围或说明 |
| --- | --- | --- | --- |
| 减小或增大夹力 | `grasp.grasp_force_limit_n` | `20.0` | 1.0–28.0 N，MuJoCo 执行器限力 |
| 改变目标夹爪开度 | `grasp.grasp_opening_m` | `0.015` | 0 至 `finger_open_m`，0.018 较松、0.012 较紧 |
| 调整抓稳判断阈值 | `grasp.min_held_opening_m`、`grasp.max_held_opening_m` | `0.022`、`0.039` | 用编码器识别空夹和滑脱 |
| 调整皮带上方抓取间隙 | `heights.pick_tcp_z_m` | `0.116` | 0.114–0.145 m，0.116 m 对应 2 mm 间隙 |
| 调整分拣箱映射 | `sorting.class_to_box` | `orange: box_orange`、`brown: box_brown` | `box_orange` 或 `box_brown` |
| 调整抓取优先级 | `sorting.selection_policy` | `most_downstream` | `most_downstream`、`upstream_first`、`orange_first` 或 `brown_first` |
| 调整拦截窗口 | `motion.intercept_min_y_m`、`motion.intercept_max_y_m` | `-0.18`、`0.28` | 传送带 Y 轴上可做垂直抓取的区间 |
| 调整颜色分类阈值 | `perception.orange_*`、`perception.brown_*` | 见 YAML | 包装材质或光照改变后调整 |

## 运行命令

配置环境后，在项目根目录运行。

```bash
source .venv/bin/activate

# 1. 验证感知和单个移动饼干的抓放
python -m conveyor_sorting.cli.stage_verify_litearm --stage all

# 2. 运行 7 个闭环评估场景，无图形界面时使用 EGL
python -m conveyor_sorting.cli.eval_litearm

# 3. 在单个场景中验证参数覆写
python -m conveyor_sorting.cli.eval_litearm --scenario nominal_photo2 \
  --set grasp.grasp_force_limit_n=8.0 --set grasp.grasp_opening_m=0.018 \
  --set sorting.selection_policy=orange_first

# 4. 打开闭环演示窗口，需要图形界面
python -m conveyor_sorting.cli.viewer_litearm --demo

# 5. 渲染视频、腕部相机画中画和抽帧拼图
python -m conveyor_sorting.cli.render_video --robot litearm
```
