# outputs/ 目录说明

运行产物（视频、拼图、评估 JSON、mcap 录制）都放在这里。2026-11-30 整理并提交的
真机记录（`sorting/`、`pick_place_box/`、`camera_setup/`、`camera_snapshots/` 及
`cup_sim2real/` 的真机部分）保留在仓库中；此后新生成的输出默认由 `.gitignore` 排除，
只留本地。按功能分组如下：

| 目录 | 内容 | 主要生成脚本 |
| --- | --- | --- |
| `camera_setup/` | D405 相机预览、深度/滤波对比、实时采集检查、手眼标定 | `configure_camera.py`、`calibrate_handeye_live.py` |
| `cup_sim2real/` | cup sim2real 验证：仿真与真机 mcap 录制、手眼标定、对比拼图 | `verify_cup_sim2real.py` |
| `cup_sim2real_pos2/` | cup sim2real 的 pos2 变体（历史结果） | — |
| `visual_upgrade/` | 视觉升级前后对比（`before/`、`after/`、`compare.png`、视频） | — |
| `litearm/` | LiteArm 8 饼干演示视频、采样拼图、评估结果 | `render_video.py --robot litearm`、`eval_litearm.py` |
| `yam/` | YAM Pro 渲染拼图与评估结果 | `render_video.py`、`eval_yam.py` |
| `multi_item/` | 多物体场景/传送带/控制器验证的视频、拼图、JSON | `verify_multi_item_scene.py`、`verify_multi_item_moving.py`、`verify_multi_item_controller.py` |
| `sam3/` | SAM3 分割验证与实时演示的视频、拼图、报告 | `verify_sam3_conveyor.py`、`demo_sam3_realtime_conveyor.py` |
| `irregular_generalization/` | 不规则物品泛化测试视频、拼图、结果 | `verify_irregular_generalization.py` |
| `env_generalization/` | 环境泛化 3x3 网格图与报告 | `verify_env_generalization.py` |
| `sorting/` | 传送带实时分拣会话：每个会话一个时间戳子目录（报告、视频、拼图、before/after 帧），另有 `analysis/`、`probe/`、`debug/` | `sort_items_boxes_live.py` |
| `debug/` | 一次性调试截图（`debug_*.png`），可随时清理 | — |

注意：多数 CLI 的输出路径是写死的 `OUTPUTS_DIR / <文件名>`（例如
`verify_multi_item_moving.py`、`verify_sam3_conveyor.py`、`eval_yam.py`），重新运行会直接在
`outputs/` 根目录生成同名文件，需要时手动移入对应子目录即可。仅 `render_video.py`（`--output`）、
`eval_litearm.py`（`--out`）、`verify_cup_sim2real.py` / `configure_camera.py` /
`calibrate_handeye_live.py` / `sort_items_boxes_live.py`（`--out-dir`）支持自定义输出位置。
