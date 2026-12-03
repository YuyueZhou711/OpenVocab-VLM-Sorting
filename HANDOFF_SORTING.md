# LiteArm SE + LiteGrip + Thor SAM 3 多箱语义分拣任务交接文档

> 生成时间：2026-12-01 14:27（CST）  
> 工作区：`/home/hzh/Code/yam_conveyor_sorting`（Python 环境 `.venv/bin/python`，3.12）

---

## 1. 任务目标与核心约束

- **目标**：在实机 **LiteArm SE（7-DoF）+ LiteGrip（CAN `can0`）+ Intel RealSense D405（插在 Jetson Thor `192.168.55.1`）** 上执行多箱语义分拣演示：
  - 笔类（`marker pen, pen, ballpoint pen, pencil`） -> **`white_box`**（`white box`）
  - 瓶/杯/果冻盒（`paper cup, white cup, small cup, cup, bottle, drink bottle, plastic bottle, small container`） -> **`brown_box`**（`cardboard box, brown cardboard box`）
- **硬约束**：
  1. **运行时 0.000 s Gemini/VLM 介入**：所有运行时识别与定位 100% 由 Jetson Thor SAM 3（`:8765`）+ D405 RGB-D（`:8766`）+ 本地控制代码独立完成。
  2. **物理验收优先**：不能仅凭脚本打印 `OK` 判定成功，必须结合夹爪遥测（`grasp_hold` / `lift` 的 `position_mm` 与 `force_n`）以及落稳后的 `sort_<tag>_c*_after.png` 核查每个物体是否真正入箱。
  3. **夹爪限力保持**：`--grip-max-lead-mm 3.5`（合规 MIT 控制，夹持力稳定在 `~30–42 N`）。
  4. **禁止触碰 Thor `8000` 端口**（运行着 `openpi-thor` Docker 容器）。

---

## 2. 硬件与双服务架构

### 2.1 网络与进程分离（关键原则）
- **Jetson Thor**（`nextform@192.168.55.1`，已配免密 SSH）：
  - **`:8765` SAM 3 服务**：`~/sam3_server/server.py`（必须带 `SAM3_ENABLE_CAMERA=0`，使用 `/home/nextform/venvs/pyrualean`）。
  - **`:8766` D405 相机服务**：`~/sam3_server/camera_server.py`（纯 `pyrealsense2 + cv2 + uvicorn`，无 PyTorch/CUDA，服务 D405 `352122273814`，`1280×720@30fps`，对齐深度 + Spatial/Temporal 滤波）。
  - **严禁在同一 Python 进程混跑 `pyrealsense2` 与 `torch.cuda`**，否则在 Thor 上会触发 CUDA 死锁。
  - **一键重启 Thor 双服务**：
    ```bash
    ssh nextform@192.168.55.1 "bash ~/sam3_server/start_all.sh"
    ```
  - **健康检查**：
    ```bash
    curl -sS http://192.168.55.1:8765/health
    curl -sS http://192.168.55.1:8766/health
    ```
    > 若 Thor USB 网卡偶发断联（`ping 192.168.55.1` 100% 丢包），需物理重插/重启 Thor 后再执行 `start_all.sh` 并等待约 `12 s` 加载权重。

### 2.2 本机机械臂与夹爪检查
- **CAN 总线（LiteGrip）**：若 `cat /sys/class/net/can0/operstate` 为 `down`，先执行：
  ```bash
  sudo ip link set can0 type can bitrate 1000000 && sudo ip link set can0 up
  ```
- **LiteArm 故障锁存复位**：若断电/拍急停后重新上电仍报 `LiteArm joint_fault latched: 0x7f`，需清一次 STM32 锁存位：
  ```bash
  .venv/bin/python -c "import time, litearm as pa; arm=pa.Arm().connect(); arm.reset(); time.sleep(0.3); st=arm.get_status_now(timeout=0.6).value; print(st.enabled, st.faulted, hex(st.joint_fault)); arm.close()"
  ```

---

## 3. 标定状态与工作台参数（2026-12-01 最新实测）

- **手眼标定**：`hardware_config/d405/calib_extrinsics.json`（由 `handeye_eye_to_hand_TSAI_20261127_175137.json` 导入并补偿 D405 出厂内参 `fx=656.55, cy=361.04`，`p_base_cam = [-0.2069, 0.3135, 0.6718]`）。
  - **2026-12-01 14:18 碰后复核**：静态桌面亚像素偏移 `~1.0 px (1.0 mm)`，实拍正运动学指尖重投影（`outputs/pretest/camera_setup/calib_bump_overlay.png`）与物理指尖误差 `< 1–2 mm`，**无需重标**。
  - 卷尺实测相机距桌面 `67.3 cm`，与 `67.18 - (-0.31) = 67.49 cm` 吻合至 `1.9 mm`。
- **当前工作台（鼠标垫，已铺回）**：
  - 受控 2 mm 轻触双点实测鼠标垫表面物理高度：**`--fixed-table-z -0.0031`**（`-3.1 mm`，重复性 `0.16 mm`）；
  - 实测工作区重力下垂综合补偿：**`--gravity-sag-m 0.0050`**（`+5.0 mm`，空载静下垂约 `7–10 mm`，取 `5.0 mm` 甜点兼顾最细中性笔一次抓起与不压硬桌）；
  - 自动生成硬桌面防撞指尖下限：`hard_tip_floor = fixed_table_z + gravity_sag_m = +0.0019 m`（且 `safety.py` 同时检查左右指尖外角，强制细笔 `0°` 竖直抓握防斜刮）；
  - （备选）若换回之前的浅卷边白色方盘，其内底实测高度为 **`--fixed-table-z -0.0025`**（已实测 4/4 成功 `48.7 s`）。

---

## 4. 关键代码文件与已验证功能

当前仓库有以下 3 个已修改核心文件（`MUJOCO_GL=egl .venv/bin/pytest -q tests/test_sim2real_adapter.py` **11/11 全部通过**）：

1. **`litearm_sim2real/pick_place_box.py`**
   - **固定停放位**：`FINAL_PARK_POSE_Q = OBSERVE_POSE_Q = [0.28, -1.52, 0.16, -2.85, 0.15, -0.26, 0.0]`（肩 `j2` 余量 `0.21 rad`、肘 `j4` 余量 `0.22 rad`、腕 `j6/j7 > 1.29 rad`，避开后方相机立柱与视野遮挡）。
   - **高速转运 + 独立缓速归位**：`motion_time_scale` 缩放各段最小耗时与停顿（保留 `descend_pick >= 0.45 s` 防过冲）；`move_to_pose` 支持独立 `max_joint_speed_rad_s` 与 `min_duration_s`。
   - **轮间快速连贯**：`end_at_unfold=True` 放下后停在略收拢的高位 `retract_unfold` 复拍，路径安全检查通过后直连下一件 `pre_pick`（省去轮间 `return_start`）。
   - **方案 A 箱内分区错位投放**：`generate_box_drop_candidates(box, item, placed_xy)`：
     - `white_box` 细笔：沿盒短边围绕中心微错开 **`±1.8 cm`**（两支间距 `3.6 cm`，集中在盒中央），优先让笔杆平行于盒长边并排落入；
     - `brown_box` 立式瓶/果冻盒：箱内 `2×2` 安全内缩槽位（避开右侧翻开盒盖与四壁），按离已放点最远优先，并用 `placed_max_top_z_m` 保证 `z_above_box` 越过箱内已放高瓶。
   - **固定桌面高度与重力下垂补偿**：`detect_items_and_boxes_rgbd_with_stats(..., fixed_table_z_m=...)` 与 `PickPlaceBoxController(..., table_z_m=..., gravity_sag_z_m=...)`。
   - *注*：已删除之前 Codex 新增的 `_transfer_hits_obstacle` AABB 重叠检查（该检查会把待抓目标自身当障碍导致漏分）。

2. **`conveyor_sorting/cli/sort_items_boxes_live.py`**
   - 默认规则 `DEFAULT_SORT_RULES`（第 44–47 行）已精简提示词，单次 SAM 3 耗时约 `1.6–2.2 s`。
   - 维护 `known_boxes`（防止满箱被漏检）、`placed_drops_by_box`、`placed_max_z_by_box` 及复拍缓存（除首轮外每轮 `SAM3=0.000s`）。
   - 遮挡检测 `_overlaps_robot_mask`：若 `retract_unfold` 遮住前序物体位置，自动切 `OBSERVE_POSE_Q` 复拍。
   - 整轮结束以 `--return-speed`（默认 `0.55 rad/s`）平稳回停 `FINAL_PARK_POSE_Q` 一次。
   - 每次运行在 `outputs/sam3_real/sorting/<timestamp>/` 下保存前后标注图、关键帧拼接图、JSON 报告与 H.264 视频（如需给用户直观查看，可同步拷贝一份到 `/home/hzh/桌面/` 与 `/home/hzh/视频/`）。

3. **`tests/test_sim2real_adapter.py`**
   - 11 个单元测试全部通过，覆盖标定投影、FK/安全围栏、`end_at_unfold` 轨迹回放、以及 `test_partitioned_box_drop_slots_separate_items` 多槽位错位投放断言。

---

## 5. 常用命令速查

### 5.1 下午正式演示推荐命令（稳健高速，实测 4/4 一次成功，约 48–50 s）
```bash
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live --mode real --go \
  --max-joint-speed 1.35 --speed-scale 0.54 --grip-vel-mm-s 110
```
> 说明：默认已带 `--fixed-table-z -0.0031 --gravity-sag-m 0.0050 --return-speed 0.55`。若换浅白方盘加 `--fixed-table-z -0.0025`。

### 5.2 更稳妥一档命令（4/4 实测 `51.3 s`）
```bash
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live --mode real --go \
  --max-joint-speed 1.20 --speed-scale 0.60 --grip-vel-mm-s 110
```

### 5.3 只读视觉与规划预检（不驱动电机）
```bash
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live --mode probe
```

### 5.4 单元测试
```bash
MUJOCO_GL=egl .venv/bin/pytest -q tests/test_sim2real_adapter.py
```

---

## 6. 已踩过的坑与现场避坑指南

1. **光滑圆锥果冻盒（`small container`）勿用 `140 mm/s` 猛闭夹爪**：
   - 在 `vmax=1.50, scale=0.48, grip_v=140` 时，`pick_settle` 仅 `86 ms` + `140 mm/s` 猛闭曾把果冻盒挤弹出指尖（`134256` 轮）；
   - 将夹爪速度设为 **`110 mm/s`** 后实测 `41–42 N` 连续一次稳抓（`104331`、`140751` 轮）。
2. **不要用带 4–5 cm 高侧壁的盒盖当待分拣工作台**：
   - 贴近高盒壁的笔会让张开 `80 mm` 的夹爪一侧顶在盒壁上下不去（`141405` 轮）；请使用**平铺鼠标垫**或**浅卷边方盘**。
3. **纯绿无纹理裸桌不可用 `--auto-table-z`**：
   - D405 无红外散斑且距桌 `67 cm`，纯绿裸桌深度发散 `10.8 cm`，会自动把 `z_table` 算高 `+2.5 cm` 导致细笔全部空抓；必须使用标定好的 `--fixed-table-z`。
4. **高透明瓶（~20 cm）侧下方摆放的已知边界**：
   - 在相机大幅侧下方（偏距 `> 15 cm`），高瓶受 2D 质心反投高度失配 + 单侧遮挡影响会有 `1.5–2.5 cm` 向相机偏移；当前版本已恢复至最稳定的 `pick_place_box.py` 基线（备份位于 `litearm_sim2real/pick_place_box.py.bak_20261130_1654`），演示时高瓶尽量摆在鼠标垫中偏内区域效果最稳。

---

## 7. 可选后续优化方向（如演示后继续迭代）

1. **高速果冻盒防弹飞代码加固**：在 `pick_place_box.py` 中把 `pick_settle` 下限从 `0.06 s` 提到 `0.15 s`，对宽圆物体（`width_minor_m >= 0.045 m`）给 `grasp_close` 保留至少 `0.60 s` 柔和闭合，从而在 `1.50 / 0.48` 极限档也能稳抓果冻盒。
2. **高瓶侧下方精确定位（带防甩脱约束）**：复用“顶面 `1.8 cm` 瓶盖 3D 外包中心”修正侧下方偏心，但必须保持 `q_lift` 竖直优先（最大倾角 `<= 30°`）且 `q_above_box <= 42°`、放慢高瓶横移，避免空中大倾角滑脱。
3. **空抓力反馈拦截**：在 `sort_items_boxes_live.py` 的 `lift` 阶段检查夹持力（如 `< 5 N`），防止物体移出 ROI 时被误判成功。
