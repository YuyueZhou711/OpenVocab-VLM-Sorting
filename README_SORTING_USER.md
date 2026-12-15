# 多箱视觉分拣运行说明（`sort_items_boxes_live`）

本文档说明真机 **LiteArm SE（7-DoF）+ LiteGrip（CAN `can0`）+ Jetson Thor 感知/规划服务（SAM 3 `:8765`、D435i `:8766`、Qwen3.5-9B `:8767`、GraspGen `:8768`）** 下 [`conveyor_sorting/cli/sort_items_boxes_live.py`](conveyor_sorting/cli/sort_items_boxes_live.py) 的两种核心运行模式、启动指令以及 `--fast-chain` 等常用参数说明。

---

## 1. 运行前检查

1. **确认桌面与环境**：
   - 确认桌面标定板已撤走，待分拣物品与目标箱在工作区内摆放平稳，且没有其他进程占用机械臂或串口。
   - **禁止触碰 Jetson Thor `8000` 端口**（运行着 `openpi-thor`）。
2. **建议先做只读预检（不驱动电机）**：
   ```bash
   .venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
     --mode probe \
     --camera-url http://192.168.55.1:8766 \
     --use-qwen \
     --use-graspgen
   ```

   检查输出的 `outputs/sorting/<timestamp>/probe_<timestamp>.png`、`som_vlm_probe_<timestamp>.png` 及终端打印的 `SAFE` 规划结果，确认目标识别、分箱路由与安全围栏均正常后再执行真机 `--mode real --go`。

---

## 2. 两种核心运行模式与启动指令

脚本通过 `async_bg_enabled = (use_qwen and not no_async_qwen) or continuous` 决定主循环模式（默认参数已统一为 `--max-joint-speed 1.20`、`--speed-scale 0.60`、`--grip-vel-mm-s 120.0`、`--max-consecutive-failures 5`、`--fixed-table-z -0.0010`）：

### 模式一：后台异步 Qwen + Express 极速模式（默认推荐）

- **适用场景**：希望边抓边识、在机械臂抓取与搬运期间后台自动发现并分类新放入桌面的物品，避免每抓完一轮都停下来等待 Qwen 推理。
- **运行机制**：
  1. 会话启动时拍 1 帧无遮挡全览图，完成初始 SAM 3 + Qwen3.5-9B 分箱路由，并作为初始状态写入 `SharedWorldState`。
  2. 机械臂开始抓取后，后台 `BackgroundSceneAnalyzer` 线程以 `--bg-poll-interval-s`（默认 `0.20 s`）持续做 Level-1 RGB-D 变化检测；检测到新物品稳定停留超过 `--bg-stable-s`（默认 `0.35 s`）后，在后台调用 SAM 3 + Qwen3.5-9B 识别并自动压入待抓队列。
  3. 主线程按 **Express 模式** 连贯取放：抬升阶段通过 `--min-lift-force-n`（默认 `5.0 N`）实时判断夹持状态，抓稳后直接跳过轮间 SAM 3 复拍（`verify_s = 0.0`）切入下一件；主线程执行 IK 与 GraspGen 时会通过 `set_main_gpu_busy(True/False)` 让后台暂让 GPU/GIL，减少资源争抢。
  4. 当队列清空后，机械臂回到 `OBSERVE_POSE_Q` 执行 1 次无遮挡清台检查（捕捉之前被机械臂短暂遮挡的物品）；若开启 `--continuous`，清空后会继续原地守候直至新物品放入或触发 `--idle-timeout-s`。

**标准启动指令（清台后自动停回结束位）：**

```bash
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode real --go \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen \
  --use-graspgen \
  --max-joint-speed 1.20 \
  --speed-scale 0.60 \
  --grip-vel-mm-s 120
```

**持续守候扩展指令（清台后继续等待人工放入新物品，`Ctrl+C` 停止）：**

```bash
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode real --go \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen \
  --use-graspgen \
  --continuous \
  --max-joint-speed 1.20 \
  --speed-scale 0.60 \
  --grip-vel-mm-s 120
```

---

### 模式二：同步扫描模式（`--no-async-qwen`）

- **适用场景**：对比测试、单步排查视觉定位/缓存问题，或不需要后台持续分析桌面变化、希望严格按“扫描 -> 抓放 ->（可选校验）”同步串行执行时。
- **运行机制**：
  - 传入 `--no-async-qwen` 后关闭 `BackgroundSceneAnalyzer` 后台线程，所有 SAM 3 / Qwen3.5-9B / GraspGen 推理与分拣流程均在主线程按轮次顺序执行。
  - 首轮执行全量识别（若启用 `--use-qwen`），后续轮次默认复用放置后复拍的 `cached_scan` 与语义缓存；若中途新放入物品且需重新触发 VLM，通常需要等缓存失效或下一轮触发完整扫描。
  - 在此模式下，是否跳过轮间复拍校验由 `--fast-chain` 控制。

**同步 + 极速连抓启动指令（推荐用于同步模式对比，带 `--fast-chain`）：**

```bash
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode real --go \
  --no-async-qwen \
  --fast-chain \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen \
  --use-graspgen \
  --max-joint-speed 1.20 \
  --speed-scale 0.60 \
  --grip-vel-mm-s 120
```

**同步 + 逐件复拍校验启动指令（不加 `--fast-chain`，每件放完都做 SAM 3 校验）：**

```bash
.venv/bin/python -m conveyor_sorting.cli.sort_items_boxes_live \
  --mode real --go \
  --no-async-qwen \
  --camera-url http://192.168.55.1:8766 \
  --use-qwen \
  --use-graspgen \
  --max-joint-speed 1.20 \
  --speed-scale 0.60 \
  --grip-vel-mm-s 120
```

---

## 3. 核心功能参数说明

### 3.1 `--fast-chain`

- **作用**：信任抬升夹爪力检测，在已知静态待抓清单仍有剩余物品（`other_items` 非空）时，**跳过轮间 SAM 3 复拍校验**（`verify_s = 0.0`，省去轮间 `retract_unfold` / `OBSERVE_POSE_Q` 复拍与等待），直接复用当前剩余列表连抓下一件，仅在最后一件物品投放完成后回 `OBSERVE_POSE_Q` 做 1 次终检。
- **适用范围与注意点**：
  - `--fast-chain` **仅在模式二（`--no-async-qwen` 同步模式）中生效**。
  - 在**模式一（后台异步 Qwen + Express 模式）**下，主循环已经内置“抬升力控验收 -> 清缓存并直接连抓下一件（`verify_s = 0.0`）-> 队列清空回 `OBSERVE_POSE_Q` 清台检查”的 Express 链路，因此无需额外传 `--fast-chain`。
  - 建议与 `--min-lift-force-n 5.0`（默认已开启）配合使用：一旦抬升阶段发现空抓或滑脱，会在去往投放箱前直接拦截并回位重扫，避免错误跳过校验。

### 3.2 其他常用参数一览

| 参数                                     | 默认值                 | 说明                                                                                                                                                 |
| ---------------------------------------- | ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--mode`                               | `probe`              | `probe` 为只读拍照、识别与 IK 预检；`real` 为真机运行（需同时加 `--go`）。                                                                     |
| `--camera-url`                         | `None`（自动）       | 未检测到本机 USB RealSense 时默认回落到 `http://192.168.55.1:8766`；联调建议显式传入 `http://192.168.55.1:8766`；传 `""` 强制用本地 USB 相机。 |
| `--use-qwen`                           | 关闭                   | 开启 Thor Qwen3.5-9B (`:8767`) 开放词汇识别与自动分箱路由（绕过固定 `DEFAULT_SORT_RULES`）。                                                     |
| `--use-graspgen`                       | 关闭                   | 开启 Thor GraspGen (`:8768`) 6-DoF 抓取候选生成（对当前待抓目标按需延迟调用）。                                                                    |
| `--vlm-instruction`                    | `""`                 | 传给 Qwen3.5-9B 的自然语言分拣规则指令（如指定某类物体放入指定箱子）。                                                                               |
| `--box-prompt` / `--box-desc`        | `None`               | 可重复传参覆盖箱子的 SAM 3 检测词（`'box_key:p1,p2'`）或语义描述（`'box_key:desc'`）。                                                           |
| `--sort-rule`                          | `DEFAULT_SORT_RULES` | 未加 `--use-qwen` 时使用的固定映射规则，格式 `'item1,item2 -> box_key:box_p1,box_p2'`。                                                          |
| `--no-async-qwen`                      | 关闭                   | 关闭后台变化触发识别线程，切换为同步扫描模式。                                                                                                       |
| `--continuous`                         | 关闭                   | 持续守候模式：清台后停在 `OBSERVE_POSE_Q` 等待新物品放入并自动续抓。                                                                               |
| `--idle-timeout-s`                     | `0.0`                | `--continuous` 模式下空台超时自动退出秒数（`<= 0` 表示一直等到 `Ctrl+C`）。                                                                    |
| `--bg-poll-interval-s`                 | `0.20`               | 后台 Level-1 RGB-D 变化检测轮询间隔（秒）。                                                                                                          |
| `--bg-stable-s`                        | `0.35`               | 新物体稳定停留多久后触发后台 Qwen 推理（秒）。                                                                                                       |
| `--min-lift-force-n`                   | `5.0`                | 抬升期空抓拦截阈值（`position_mm < 2.0` 或 `                                                                                                       |
| `--max-consecutive-failures`           | `5`                  | 跨轮次连续失败多少次后停止分拣（任一轮抓取成功会自动清零）。                                                                                         |
| `--max-items`                          | `30` / `0`         | 最大分拣轮次（有限模式默认 `30`，`--continuous` 模式默认 `0` 表示不限）。                                                                      |
| `--max-joint-speed`                    | `1.20`               | 机械臂关节最大角速度（rad/s）。                                                                                                                      |
| `--speed-scale`                        | `0.60`               | 各运动段最小时长与停顿时间缩放系数（`< 1.0` 更快）。                                                                                               |
| `--grip-vel-mm-s`                      | `120.0`              | 夹爪闭合/张开速度上限（mm/s）。                                                                                                                      |
| `--grip-max-lead-mm`                   | `3.5`                | 夹爪合规位置超前限幅（mm，控制稳定夹持力）。                                                                                                         |
| `--return-speed`                       | `0.55`               | 全部完成后返回 `FINAL_PARK_POSE_Q` 的独立慢速（rad/s）；加 `--no-return-start` 可跳过回停。                                                      |
| `--fixed-table-z` / `--auto-table-z` | `-0.0010`            | 物理桌面 Z 高度（m），传 `--auto-table-z` 则改用深度图动态估计。                                                                                   |
| `--gravity-sag-m`                      | `0.0050`             | 机械臂末端重力下垂补偿（m）。                                                                                                                        |
