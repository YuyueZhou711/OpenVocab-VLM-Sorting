# 标定与位姿文件清单

读者：接手这套抓取管线的人。这里放的是**这台机器当前在用的标定/位姿文件**（副本），
以及每份文件的来历和"什么时候必须重做"。

> 代码读的是**仓库根目录** `~/litearm-mujoco/` 下的原件（`Path.home() / "litearm-mujoco" / …`）。
> 本目录是同内容的副本，交接时拷回去即可。

## 1. 文件一览

| 文件 | 内容 | 由谁生成 | 什么时候必须重做 |
| --- | --- | --- | --- |
| `calib_extrinsics.json` | 相机 → 基座的旋转 `R_base_cam`、平移 `p_base_cam`、`offset_m`、`tool_length_m`，以及 **`xy_correction`（缩放 3.76 % + 旋转 0.19° + 平移）** | `R/t` 由 `tools/calibrate_9pt.py`（九点 PnP）生成；`xy_correction` 由 `tools/measure_frame_offset.py` 生成 | **相机被碰过/拆装过/重新安装**（当前计划中）；只改 `xy_correction` 时不必重跑九点 |
| `calib_pixels.json` | 九张 ArUco 标签在画面里的像素中心 | 同上（同一次运行） | 同上，与 extrinsics 一起更新 |
| `calib_touches.json` | 九个触点的机械臂实测位姿（基座坐标） | 同上（同一次运行） | 同上 |
| `calib_aruco_9.png` | 九宫格标签纸，**必须 100 % 打印**、平铺在桌上 | 仓库自带 | 丢了就重新打印；标签检测不出来说明打印比例不对 |
| `robot_home.json` | 初始位关节角 `q_rad`（外加记录时的法兰位姿） | 手工记录 | 初始位改了；**改完要重新跑一遍护栏检查** |
| `place_pose.json` | 投放构型：`tool_pose` / `flange_pose` / **`q_rad`（投放关节角）** | `tools/record_place_pose.py`（零重力拖到位） | 投放点移动了 |
| `mount_plane.json` | 相机支架斜面：`normal`（指向机械臂一侧）、`point`、三处触点 | `tools/record_mount_plane.py`（零重力碰三点） | 支架被挪过/换过 |

## 2. 重做方法（逐条命令）

```bash
cd ~/litearm-mujoco
export PATH=~/.venvs/graspnet/bin:$PATH       # 或者用完整路径调用 python

# ① 相机 → 基座（九点，最正规的做法；ArUco 纸要 100% 打印、铺平）
python tools/calibrate_9pt.py

# ② 相机 xy 的实测修正（拖机械臂点六个框角，判断是平移还是缩放误差）
python tools/measure_frame_offset.py

# ③ 相机支架斜面（碰三个点）
python tools/record_mount_plane.py

# ④ 投放构型（零重力拖到位后记录关节角）
python tools/record_place_pose.py
```

**顺序很重要**：先做 ①（相机→基座），再做 ②（在 ① 的基础上量残余误差）。
如果 ② 发现误差是"纯平移"，改的是 `extrinsics.CAM_POS_CORRECTION`；
如果是"缩放/旋转"，改的是 `calib_extrinsics.json` 里的 `xy_correction`（2026-11-25 就是这么得出来的）
—— 脚本打印出的 matrix/shift 直接抄进这一段，`extrinsics.py` 启动时读取生效。

## 3. 不在 JSON 里、但在代码里的"标定"

| 常量 | 位置 | 含义 | 怎么重做 |
| --- | --- | --- | --- |
| `CAM_POS_CORRECTION` | `pipeline/extrinsics.py` | 相机位置的临时平移修正，当前为 0 | `tools/measure_frame_offset.py`（误差是纯平移时用） |
| `GRASP_FRAMES` | `pipeline/real_pick_anygrasp_only.py` | 两个抓取四边形（基座坐标，内缩 10 mm） | 纸移动了就必须重新量；与相机无关 |
| `WALL_Y` / `WALL_X` / `WALL_Z_MAX` / `WALL_MARGIN` | `pipeline/arm_fk.py` | 竖直墙（纸的远边），余量 20 mm | 换桌面/换布局时重定 |
| `MOUNT_MARGIN` | `pipeline/arm_fk.py` | 距支架面的最小距离，30 mm | 按需要调 |
| `FINGER_MARGIN` / `GRASP_Z_DROP` / `DESCENT_MM` | `pipeline/real_pick_anygrasp_only.py` | 抓取几何（离纸余量 / 高度下调 / 下降距离） | 按物体类型调 |

## 4. 一条判断规则

- **相机动了** → ①② 都要重做；`GRASP_FRAMES` 不用动（基座坐标）。
- **纸/桌面动了** → 只需重量 `GRASP_FRAMES`。
- **支架动了** → 只重做 ③。
- **投放点或初始位动了** → 只重做对应的 JSON。
