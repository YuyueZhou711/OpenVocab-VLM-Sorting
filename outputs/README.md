# outputs/ 目录说明

运行产物（视频、拼图、评估 JSON、mcap 录制、真机运行记录）都放在这里。2026-11-30
整理并提交的真机记录（`sorting/`、`pick_place_box/`、`camera_setup/`、`camera_snapshots/`
及 `cup_sim2real/` 的真机部分）仍保留在仓库中；此后新生成的输出由 `.gitignore` 排除，
只留本地。2026-12-02 按实验阶段归档为四个子目录：

| 子目录 | 内容 |
| --- | --- |
| `pretest/` | 预测试：相机配置/快照、手眼标定、cup sim2real、单物体 pick-place、调试截图 |
| `simulation/` | MuJoCo 仿真：LiteArm/YAM 演示与评估、多物体/泛化、视觉升级、SAM3/GraspGen 仿真验证 |
| `sam3_real/` | SAM3 真机传送带实时分拣记录（`sorting/`） |
| `graspgen_real/` | Thor VLM + GraspGen 真机 6-DoF 抓取验证 |

## 各目录内容

| 路径 | 内容 | 主要生成脚本 |
| --- | --- | --- |
| `pretest/camera_setup/` | D405 相机预览、深度/滤波对比、实时采集检查、手眼标定 | `configure_camera.py`、`calibrate_handeye_live.py` |
| `pretest/camera_snapshots/` | 相机原始快照 | — |
| `pretest/cup_sim2real/` | cup sim2real 验证：仿真与真机 mcap 录制、手眼标定、对比拼图 | `verify_cup_sim2real.py` |
| `pretest/cup_sim2real_pos2/` | cup sim2real 的 pos2 变体（历史结果） | — |
| `pretest/pick_place_box/` | 单物体 pick-and-place 真机预测试（SAM3 感知）的视频、抓取图、时序报告 | `pick_place_box_live.py` |
| `pretest/debug/` | 一次性调试截图（`debug_*.png`），可随时清理 | — |
| `simulation/litearm/` | LiteArm 8 饼干演示视频、采样拼图、评估结果 | `render_video.py --robot litearm`、`eval_litearm.py` |
| `simulation/yam/` | YAM Pro 渲染拼图与评估结果 | `render_video.py`、`eval_yam.py` |
| `simulation/multi_item/` | 多物体场景/传送带/控制器验证的视频、拼图、JSON | `verify_multi_item_scene.py`、`verify_multi_item_moving.py`、`verify_multi_item_controller.py` |
| `simulation/irregular_generalization/` | 不规则物品泛化测试视频、拼图、结果 | `verify_irregular_generalization.py` |
| `simulation/env_generalization/` | 环境泛化 3x3 网格图与报告 | `verify_env_generalization.py` |
| `simulation/visual_upgrade/` | 视觉升级前后对比（`before/`、`after/`、`compare.png`、视频） | — |
| `simulation/sam3/` | SAM3 仿真分割验证与实时演示的视频、拼图、报告 | `verify_sam3_conveyor.py`、`demo_sam3_realtime_conveyor.py` |
| `simulation/graspgen_conveyor/` | GraspGen 仿真传送带抓取验证 | `verify_graspgen_conveyor.py` |
| `sam3_real/sorting/` | SAM3 真机实时分拣会话：每个会话一个时间戳子目录（报告、视频、拼图、before/after 帧），另有 `analysis/`、`probe/`、`debug/` | `sort_items_boxes_live.py` |
| `graspgen_real/thor_vlm_graspgen_verify/` | Thor 四服务（D405 + SAM3 + Qwen3.5 VL + GraspGen）端到端验证的叠加图与报告 | `thor_vlm_graspgen_server/verify_e2e_thor.py` |

注意：

- CLI 的默认输出路径尚未改动。例如 `sort_items_boxes_live.py` 默认仍写
  `outputs/sorting`，`configure_camera.py` / `calibrate_handeye_live.py` 默认仍写
  `outputs/camera_setup`，多数仿真脚本仍写 `OUTPUTS_DIR / <文件名>`。重新运行前请用
  `--out-dir` / `--out` / `--output` 指向对应子目录，否则会在 `outputs/` 根目录重新
  生成旧路径。
- 历史报告 JSON 内部的 `outputs/<旧路径>/...` 字符串保持原样（例如 sorting 报告中的
  `outputs/sorting/...`、`graspgen_conveyor_report.json` 中的绝对路径），仅作记录，
  不对应移动后的实际位置。
