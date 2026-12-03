English | [简体中文](litearm-architecture.zh-CN.md)

These notes explain the LiteArm cookie-sorting demo for developers inspecting
its playback, grasp strategy, or division of work between Antigravity and the
local controller.

# LiteArm demo timing and control

## Playback and grasp strategy

### Playback speed

The [rendering script](../conveyor_sorting/cli/render_video.py) advances
simulation in 0.002 s steps and samples one frame per 1/30 s of simulation
time. The [eight-cookie demo](../outputs/simulation/litearm/litearm_cookie_sorting.mp4) contains
690 frames, which play in 23.00 s at 30 fps. The simulated time was 22.99 s. The
overlay displays the resulting 1× playback speed.

### Grasp strategy

The [LiteArm controller](../conveyor_sorting/control/litearm_controller.py) uses
overhead RGB tracking, predictive interception, and synchronized top-down
grasping. Its settings live in the
[controller YAML](../config/litearm_controller_params.yaml).

1. **Overhead RGB and robot masking.** The controller takes `overhead_camera` RGB frames and joint encoder angles as its inputs. Every 0.10 s, `build_robot_mask_from_fk()` projects the arm and gripper into the image. The detector segments the orange and brown packs and removes fragments below `full_blob_min_area_px` (1,650 px) to limit errors in centroid and yaw. `BeltCookieTracker` associates detections, estimates `belt_vy_mps`, and predicts future positions with `predict_xy(t)`. See the [RGB implementation](../conveyor_sorting/perception/rgb.py).
2. **Target selection and waiting.** `_select_next_cookie()` selects a target in the −0.18 m to +0.28 m intercept window. The default `most_downstream` policy prioritizes packs about to leave the workstation. Options include `upstream_first`, `orange_first`, and `brown_first`. While the target is upstream of `wait_trigger_y_m` (0.22 m), the arm waits at `park_xyz_m` to keep the image clear.
3. **Top-down pose and synchronized motion.** The pack is 6.6 cm wide and 8.6 cm long. The gripper opens to approximately 8.5 cm. `_compute_jaw_yaw()` folds the pack heading into ±π/2 and limits it to ±0.45 rad. `LiteArmIk` holds the 90° pitch so the fingers close across the narrower dimension. See the [IK solver](../conveyor_sorting/control/litearm_ik.py).
   - Predictive approach (0.42 s). A minimum-jerk trajectory moves the TCP to the predicted target position at `hover_tcp_z_m` (0.172 m). On arrival, the controller corrects the target using the latest frame.
   - Synchronized descent (0.28 s). The TCP descends to `pick_tcp_z_m` (0.116 m), leaving 2 mm under the finger pads. The controller recomputes IK every five simulation steps (0.01 s) with a 0.040 s prediction lead while moving horizontally with the belt.
   - Compliant closing (0.24 s plus 0.04 s to settle). The jaws follow a smoothstep curve from 0.0425 m to `grasp_opening_m` (0.015 m). The actuator caps the force at 20.0 N. A 0.025 s prediction lead keeps the fingers moving with the pack during closure.
4. **Encoder check and placement.** A `held_gap` between 0.022 m and 0.039 m confirms the grasp. An opening outside that range triggers release, return to park, and a `missed_picks` increment. After a confirmed grasp, the arm lifts to 0.195 m, then selects a box and slot using `class_to_box` and the number already placed. The first two packs go on the bottom at a 0.107 m drop height. Subsequent packs go at 0.132 m. After release, the controller can continue directly to an available next target.

## Development and runtime responsibilities

The development workflow uses Antigravity with Hydrogen and the Robotics
plugin. The project also has a PhyAgentOS Gateway experiment for issuing motion
commands. See the [PhyAgentOS setup](../README.md#connect-to-phyagentos).

### The local controller

The [evaluation](../conveyor_sorting/cli/eval_litearm.py),
[viewer](../conveyor_sorting/cli/viewer_litearm.py), and
[video renderer](../conveyor_sorting/cli/render_video.py) run the cookie
controller locally using Python and MuJoCo.

- Every 0.10 s, it renders overhead RGB, masks the arm with encoder-based forward kinematics, segments colors in HSV/RGB, filters contours by area, and estimates position and yaw by ray-plane projection and PCA. The tracker fits belt velocity and predicts future positions.
- It uses the selection policy, item-to-box mapping, reachable Y window, and box capacity to schedule the next pack.
- The damped least-squares Jacobian solver takes about 0.15 ms per call in the documented demo. Minimum-jerk trajectories cover approach, descent, closing, lift, and two-layer placement. MuJoCo steps at 500 Hz and enforces the gripper force limit.
- It reads the gripper gap to detect empty grasps and slips. At the end of an episode, it waits for 1.0 s and calls `evaluate_settled_state()` to check the placement of each pack.

### Antigravity during development

- It examines the workspace, TCP coordinates, and reachability while editing IK, controller code, YAML settings, and verification tools.
- It runs [staged verification](../conveyor_sorting/cli/stage_verify_litearm.py) and [evaluation](../conveyor_sorting/cli/eval_litearm.py) according to the Robotics plugin workflow. In the documented demo, inspecting overhead frames identified yaw jumps from partial masking. Adding the area filter reduced `missed` from 1 to 0. Video and [contact sheets](../outputs/simulation/litearm/litearm_video_contact_sheet.png) help inspect collisions, grasping, stack stability, and overlays.
- It can map requests such as reducing grip, swapping boxes, prioritizing orange packs, or increasing the sampling rate to YAML changes or `--set` overrides. `validate_controller_params()` checks the resulting settings, including clearance above the belt, before validation. Requests for more packs or a smaller wrist-camera inset can require changes to the scene, stacking limits, or video HUD and another render.

```text
Developer request
        |
        v
Antigravity edits parameters, controller code, or evaluation scenarios
        |
        v
Local controller uses overhead RGB and encoder FK
        |
        v
Track target -> 7-DOF IK -> synchronized grasp -> place in box
```
