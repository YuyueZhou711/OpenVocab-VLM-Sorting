English | [简体中文](litearm-controller.zh-CN.md)

Local closed-loop RGB perception, 7-DOF IK, and moving-belt pick-and-place controller for the **LiteArm SE + LiteGrip** conveyor sorting workstation (`SceneConfig(robot="litearm")`). Set up the Python environment and Robotics plugin dependency with the [project README](../README.md).

# LiteArm workstation perception and motion controller

## Architecture

1. **Perception & Tracking** ([`rgb.py`](../conveyor_sorting/perception/rgb.py), [`litearm_ik.py`](../conveyor_sorting/control/litearm_ik.py))
   - Renders `overhead_camera` (960×720) frames periodically (`perception.period_s`).
   - Projects encoder-based robot FK links (`LiteArmIk.build_robot_mask_from_fk`) to mask out the arm/gripper before detection (no privileged MuJoCo cookie ground-truth is ever read during control).
   - Segments orange vs brown foil pillow-packs on the moving conveyor, filters partial robot-occluded blobs (`full_blob_min_area_px`), estimates world `(x, y, yaw)` by ray-plane projection, and runs `BeltCookieTracker` to estimate conveyor velocity `belt_vy_mps`.
2. **7-DOF IK & Motion Control** (`litearm_ik.py`, [`litearm_controller.py`](../conveyor_sorting/control/litearm_controller.py))
   - `LiteArmIk`: damped least-squares 7-DOF Jacobian IK for `litearm_grasp_tcp` with joint limits and yaw alignment.
   - `LiteArmCookieSorter`: minimum-jerk hover approach, closed-loop belt-tracking descent, synchronized squeeze with configurable actuator force (`grasp.grasp_force_limit_n`) and target opening (`grasp.grasp_opening_m`), encoder-only grasp verification (`min_held_opening_m`..`max_held_opening_m`), slot-packed drop into cardboard boxes, and post-release 1.0 s settle evaluation.
3. **Externalized Parameters** ([`litearm_controller_params.yaml`](../config/litearm_controller_params.yaml))
   - Developers can ask Hydrogen to reduce grip force, swap the two sorting boxes, or prioritize orange packs. Edit `config/litearm_controller_params.yaml` or pass `--set section.key=value` for a single run. `validate_controller_params()` checks the ranges.

## Parameter reference

| Developer Intent (Natural Language) | Parameter Key (`litearm_controller_params.yaml`) | Default | Notes / Safe Range |
| :--- | :--- | :--- | :--- |
| Grasp softer / firmer (clamping force) | `grasp.grasp_force_limit_n` | `20.0` | `1.0 .. 28.0` N (MuJoCo actuator torque/force clamp) |
| Tighter / looser jaw squeeze target | `grasp.grasp_opening_m` | `0.015` | `0.0 .. finger_open_m` (0.018 gentle, 0.012 firm) |
| Grasp check thresholds | `grasp.min_held_opening_m`, `grasp.max_held_opening_m` | `0.022`, `0.039` | Rejects empty pinch or slipped cookie via encoder |
| Pick clearance above conveyor | `heights.pick_tcp_z_m` | `0.116` | `0.114 .. 0.145` m (`0.116` gives 2 mm belt clearance) |
| Swap or remap sorting boxes | `sorting.class_to_box` | `orange: box_orange`, `brown: box_brown` | `"box_orange"` \| `"box_brown"` |
| Change cookie picking priority | `sorting.selection_policy` | `"most_downstream"` | `"most_downstream"` \| `"upstream_first"` \| `"orange_first"` \| `"brown_first"` |
| Belt intercept window | `motion.intercept_min_y_m`, `motion.intercept_max_y_m` | `-0.18`, `0.28` | Reachable top-down IK corridor along belt Y |
| Color classification thresholds | `perception.orange_*`, `perception.brown_*` | see YAML | Adjusted when wrapper lighting/textures change |

## Commands

Run these commands from the project root after setup.

```bash
source .venv/bin/activate

# 1. Staged verification (Stage 1 perception + Stage 2 single moving cookie)
python -m conveyor_sorting.cli.stage_verify_litearm --stage all

# 2. Full seven-scenario closed-loop benchmark (with headless EGL fallback)
python -m conveyor_sorting.cli.eval_litearm

# 3. Quick natural-language style A/B override test without touching YAML
python -m conveyor_sorting.cli.eval_litearm --scenario nominal_photo2 \
  --set grasp.grasp_force_limit_n=8.0 --set grasp.grasp_opening_m=0.018 \
  --set sorting.selection_policy=orange_first

# 4. Launch interactive / autonomous demo viewer (requires display)
python -m conveyor_sorting.cli.viewer_litearm --demo

# 5. Render video + wrist PiP + contact sheet
python -m conveyor_sorting.cli.render_video --robot litearm
```
