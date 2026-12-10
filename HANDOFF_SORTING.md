# LiteArm SE + LiteGrip + Thor (SAM 3 + Qwen3.5-9B + GraspGen) 多箱开放词汇异步分拣交接文档

> 更新时间：2026-12-09 09:48（CST）  
> 工作区：`/home/hzh/Code/yam_conveyor_sorting`（Python 环境 `.venv/bin/python`，3.12）  
> 当前分支：`add-graspgen-qwen3.5`（含 2026-12-07 ~ 12-10 实机迭代的未提交改动，**61/61 单元测试全过**）

---

## 1. 任务目标与硬约束

- **目标**：在实机 **LiteArm SE（7-DoF）+ LiteGrip（80 mm MIT 柔顺夹爪，`can0`）+ Intel RealSense D435i（顶视，插在 Jetson Thor `192.168.55.1`）** 上运行本地 3 阶段开放词汇多箱分拣栈（**SAM 3 + Qwen3.5-9B + GraspGen 6-DoF**），并支持**机械臂抓取期间后台异步 Qwen 持续发现/分类新放入桌面的物品（Express 极速衔接）**。
- **支持两种运行模式（均由 CLI 控制）**：
  1. **默认有限轮次 + 途中加物**：抓完初始物品及抓取途中后台发现的新物品后，回停安全位退出（默认 `--max-items 30`）。
  2. **持续监听模式（`--continuous`）**：桌面清空后停在无遮挡观察位 `OBSERVE_POSE_Q`，后台持续监听新放物品并自动恢复分拣，支持 `--idle-timeout-s` 或 `Ctrl+C` 优雅退出。
  3. *(兼容回退)* `--no-async-qwen` 可切回旧版同步扫描逻辑。
- **硬约束**：
  1. **运行时 0.000 s 云端 VLM 介入**：100% 由本地 Thor 服务（`:8765` / `:8766` / `:8767` / `:8768`）完成。
  2. **禁止触碰 Thor `8000` 端口**（运行着 `openpi-thor` 服务）。
  3. **严禁在 Thor 上同一 Python 进程混用 `pyrealsense2` 与 `torch.cuda`**（会触发 CUDA 死锁）。
  4. **真机命令必须显式传 `--camera-url http://192.168.55.1:8766`**：防止本机插有其他本地 USB RealSense 时误连未标定相机。
  5. **物理验收优先**：先跑只读 `--mode probe` 并目视检查叠加图后再 `--mode real --go`；实机后必须核查 `lift` 夹持力/开合遥测及关键帧/视频，严禁强杀用户终端中已占用机械臂串口的进程。
  6. **已知设计红线**：不要添加箱内 RGB-D 占位感知（用户已明确否决）；不要重新引入 4 cm 盒子外壁外扩或 `h50 < 0.006` 高度过滤（会误伤贴盒物体与细笔）。

---

## 2. 硬件与 Jetson Thor 四服务架构

### 2.1 Jetson Thor（`nextform@192.168.55.1`，已配免密 SSH）
- **`:8765` SAM 3**：开放类别目标/箱体分割（必须 `SAM3_ENABLE_CAMERA=0`）。
- **`:8766` D435i 相机服务**：纯 `pyrealsense2 + cv2 + uvicorn`，服务顶视 **RealSense D435i（序列号 `406122071187`，`1280×720@30fps`）**。
- **`:8767` Qwen3.5-9B**：开放词汇物体识别、自主归纳箱体主题（`box_themes`）与路由（`bfloat16`，`cuda:0`）。
- **`:8768` GraspGen 6-DoF**：点云 6-DoF 抓取姿态候选生成（`franka_panda` 转 LiteGrip `pad_tcp`）。
- **健康检查**：
  ```bash
  for p in 8765 8766 8767 8768; do echo -n ":$p -> "; curl -sS http://192.168.55.1:$p/health; echo; done
  ```
  > 若 `:8766` 报 `connected=false ("No device connected")`，说明 D435i USB 线在 Thor 端松动/掉线，需物理重新插拔到 Thor USB 3.0 口后复查 `:8766/health`。

### 2.2 本机机械臂与夹爪检查
- **CAN 总线（LiteGrip）**：
  ```bash
  sudo ip link set can0 type can bitrate 1000000 && sudo ip link set can0 up
  ```
- **LiteArm 故障锁存复位**（急停/重上电报 `joint_fault latched: 0x7f` 时）：
  ```bash
  .venv/bin/python -c "import time, litearm as pa; arm=pa.Arm().connect(); arm.reset(); time.sleep(0.3); st=arm.get_status_now(timeout=0.6).value; print(st.enabled, st.faulted, hex(st.joint_fault)); arm.close()"
  ```

---

## 3. 相机切换、标定状态与工作台参数（2026-12-09 最新）

- **活跃相机配置目录**：`DEFAULT_CONFIG_DIR` 已从 `hardware_config/d405` 切换为 **`hardware_config/d435i`**（`litearm_sim2real/constants.py`）。
- **手眼外参**：`hardware_config/d435i/calib_extrinsics.json`
  - 源标定：`hardware_config/handeye_eye_to_hand_TSAI_20261208_161723.json`（D435i `406122071187`，自标定内参 `fx=900.54, fy=900.18, cx=648.21, cy=386.67`，`median_translation_mm=2.99 mm`）。
  - **2026-12-09 09:20 最新微调**：基于 1617 标定完成 7-inlier 纯 XY 实机精修（`dxy=[-5.01, +3.07] mm, dtcp=-0.14 mm, reproj=2.11 px`），`p_base_cam = [-0.1317, 0.2397, 0.7010]`。
  - **内参校验阈值**：`validate_camera_match` 默认 `max_k_diff_px=15.0`（兼容 1617 自标定 `K` 与相机 SDK 上报 `fx=910.53` 之间的 `9.99 px` 差值，保持标定 `K` 与畸变系数一致）。
- **工作台与默认速度参数**（均已写入 CLI 默认值，无需手动长串传参）：
  - `--fixed-table-z -0.0010`（`-1.0 mm`，2026-12-10 实测）、`--gravity-sag-m 0.0050`（`+5.0 mm`）→ 硬指尖下限随水平半径 `hard_tip_floor = +0.0003 .. +0.0040 m`。
  - **统一默认速度（2026-12-08 统一）**：`--max-joint-speed 1.20`、`--speed-scale 0.60`、`--grip-vel-mm-s 120.0`、`--grip-max-lead-mm 3.5`、`--return-speed 0.55`。

---

## 4. 核心代码改动与模块清单（工作区未提交改动）

全部改动已通过 **`61/61` 单元测试**（`MUJOCO_GL=egl .venv/bin/python -m pytest -v tests/test_async_scene_analyzer.py tests/test_graspgen_adapter.py tests/test_qwen_vlm_routing.py tests/test_sim2real_adapter.py`）：

1. **`conveyor_sorting/perception/async_scene_analyzer.py`（新增）**
   - **`SharedWorldState`**：线程安全（`RLock + Condition`）维护 `known_boxes`、`ready_items`（`QueuedSceneItem` 携带源帧 `rgb/depth_m/mask_bool/captured_at/source_tag`）、`semantic_cache`（抓起后按 XY 驱逐但保留 `box_history`/`box_themes`）、`picked_zones` 时间水位线（杜绝过时在途帧 `frame_ts <= done_ts` 复活已抓物体），以及后台 GraspGen 预计算写回接口。
   - **`NovelForegroundTracker`（Level 1，~2–3 Hz CPU）**：基于 float32 缓存射线 LUT + `stride=3`（单次 **`~9.7 ms`**，较初版 `32.5 ms` 提速 3.4x）；双线索（3D 高度 `6 mm..22 cm` + Lab 色差 `>= 24.0` vs 滚动空桌基线）检测新物；按旋转精确 `box.mask_bool` / 活跃抓取 / 队列物品 / 底座安装板排除；过滤人手（`> 23 cm`，机械臂膨胀区外）与边缘伸入移动手臂；`>= 2` 帧且稳定 `>= 0.35 s` 才触发 Level 2；对空检噪点施加 `3.0 s` 冷却。
   - **`BackgroundSceneAnalyzer`（Level 2 守护线程）**：独立 Thor 客户端（`SAM3` / `Qwen` / `GraspGen` / 相机）；抓帧前后双位姿 `q_before | q_after` 合并 FK 机械臂掩码（`radius_pad_m=0.018`）；延后被机械臂边缘裁切的碎片（`>= 12 px` 重叠）；仅将未命中缓存的新物体送 Qwen3.5-9B；在后台顺带对新物体与空闲队列物体做 **GraspGen 预计算**；当主线程设置 `main_busy`（跑 IK/GraspGen）时立即避让，避免 CPU/GIL/GPU 争抢。

2. **`conveyor_sorting/cli/sort_items_boxes_live.py`**
   - 接入后台异步 Qwen + Express 极速主循环（`--use-qwen` 默认开启，`--no-async-qwen` 关闭）；支持 `--continuous`、`--idle-timeout-s`、`--bg-poll-interval-s`、`--bg-stable-s`。
   - 优先抓取高立物体（`height_m >= 0.10 m`），避免先抓矮物时前臂碰倒立瓶。
   - 有限模式默认 `--max-items 30`；统一默认速度 `1.20 / 0.60 / 120`；默认 `--fixed-table-z -0.0010`。
   - 前台 Express 规划用 `set_main_gpu_busy(True/False)` 包裹，且复用后台已预计算的 `graspgen_candidates`（件间 `graspgen_wall_s` 可降至 `0.000 s`）。

3. **`litearm_sim2real/config_cal.py`**
   - `validate_camera_match` 默认 `max_k_diff_px` 放宽至 `15.0`。
   - 新增 `get_base_ray_lut` 与 `project_depth_grid_to_base` 缓存仿射射线查找表（float64 误差 `4.4e-16 m`，float32 误差 `8.7e-8 m`），全图 `1280×720` 投影从 **`112.1 ms` 降至 `10.8 ms`**（提速 10.4x）。

4. **`litearm_sim2real/safety.py`**
   - `build_robot_mask` 使用独立锁保护的 `_mask_data = mujoco.MjData(self.model)`，与主线程 IK/安全校验完全并发安全。
   - 改为投影真实连杆 + 双细手指（移除空心虚拟 TCP 大球），D435i `fx=900.5` 下 `OBSERVE_POSE_Q` 遮罩面积从 `31.5%` 降至 `15.1%`。

5. **`litearm_sim2real/pick_place_box.py`**
   - `DetectedBox.mask_bool` 支持旋转精确盒内排除；扩展 ROI 至 `(-0.48, 0.12, -0.02, 0.58)`、左侧宽盒检测扩展至 `x >= -0.66`、底座安装板排除 `(x in (-0.11, 0.12), y < 0.10)`；新增高置信浅纯白开口盒保底（`bscore >= 0.75, n_full >= 15000, rim >= z_table + 0.080`）。
   - **细物专属闭合下限**：仅 `width_minor_m <= 24 mm` 且全闭合（笔/马克笔/细螺丝刀）启用 `grasp_close >= 0.78 s, grasp_hold >= 0.35 s`；普通物体（瓶子/鼠标/零食）恢复原快节奏 `0.54 s + 0.27 s`。
   - **高立瓶盖居中加固（`height_m >= 12.5 cm`）**：收紧 `tall_bottle_max_xy_offset_m` 至 `9–11 mm`，在 `_solve_graspgen_pick_waypoints` 中将 `p_pick[:2]` 钳位在检测中心 `<= 8 mm` 内且 `p_pick[2] <= top_z - 3.2 cm`，防止 GraspGen 偏出瓶盖边缘。
   - RGB-D 全图投影改用 `cal.project_depth_grid_to_base`。

6. **`tests/test_async_scene_analyzer.py`（新增） & `tests/test_sim2real_adapter.py`**
   - 覆盖水位线防复活、缓存驱逐保留箱主题、Level-1 人手/边缘过滤与防抖、端到端后台异步分类、`build_robot_mask` 并发安全、D435i 默认配置等。

---

## 5. 近期实机验证记录

| 运行批次 | 模式与参数 | 结果 | 关键时序指标与观察 |
|---|---|---|---|
| `outputs/sorting/20261208_172054` | 有限模式 + 途中加物，`1.20/0.60/120` | **8/8 连续成功，0 abort** | 5 次后台 Qwen（`bg01..bg05`）发现 `+7` 件新物，Cycles #2–#8 前台 SAM3/Qwen/Verify 全部 `0.000 s`，8 件抬起力均 `41.9–42.2 N`；但当时未加 LUT/预计算，前台 `gg` 曾飙至 `3.35 s`、`ik` 至 `1.32 s`。 |
| `outputs/sorting/20261209_092952` | `--continuous`，`1.20/0.60/120` + 09:20 XY 精修 + LUT/预计算/细物闭合优化 | **成功分拣 9 件**（后因 `c13/c14` 鼠标连续 2 次空抓触发安全停止） | 普通物体 `motion_s` 恢复至 **`8.17–8.83 s`**（与加后台前持平）；`ik_plan_s` 降至 **`0.23–0.67 s`**；`c06`/`c11` 命中后台 GraspGen 预计算 **`gg=0.000 s`**，其余前台 `gg <= 0.37 s`（GPU 争抢尖峰已消除）。 |

---

## 6. 常用命令速查

### 6.1 只读硬件与视觉规划预检（上真机前必跑）
```bash
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live --mode probe \
  --camera-url http://192.168.55.1:8766 --use-qwen --use-graspgen
```

### 6.2 真机分拣 — 模式 1：有限轮次 + 抓取途中后台异步识别（默认速度 `1.20 / 0.60 / 120`）
```bash
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live --mode real --go \
  --camera-url http://192.168.55.1:8766 --use-qwen --use-graspgen
```

### 6.3 真机分拣 — 模式 2：持续监听模式（空桌待机自动恢复）
```bash
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live --mode real --go \
  --camera-url http://192.168.55.1:8766 --use-qwen --use-graspgen --continuous --idle-timeout-s 120
```

### 6.4 单元测试（沙盒内可直接跑）
```bash
MUJOCO_GL=egl .venv/bin/python -m pytest -v \
  tests/test_async_scene_analyzer.py tests/test_graspgen_adapter.py \
  tests/test_qwen_vlm_routing.py tests/test_sim2real_adapter.py
```

---

## 7. 下一轮对话优先关注事项

1. **排查 `20261209_092952` 中 `c13/c14` 鼠标空抓原因**：核查 `outputs/sorting/20261209_092952/sort_20261209_092952_c13_before.png`、`c14_before.png` 与视频对应帧（判断是鼠标表面光滑滑脱、GraspGen 姿态偏置还是 `z_pick` 高度问题），同时顺带核查 `c02`/`c09` 瓶子与 `c11` 马克笔的偶发空抓。
2. **检查 `--continuous` 下后台触发率**：`20261209_092952` 仅记录 `bg01`（`0` 新增）而部分新物是由 `clear_check`/`abort_rescan` 补抓的，可确认当时是否因连续操作间隔短或 Level-1 阈值偏严导致后台未提前触发。
3. **代码提交整理**：当前工作区有多处已验证改动与旧标定文件删改（见 `git status`），待本轮实机稳定后建议分主题整理提交，避免未提交改动越积越多。
4. **D435i 物理接线留意**：2026-12-08 曾出现一次 Thor 端 USB 掉线（`No device connected`），若跑测试前 `:8766/health` 报 `connected=false`，先检查 Thor USB 线缆连接。
