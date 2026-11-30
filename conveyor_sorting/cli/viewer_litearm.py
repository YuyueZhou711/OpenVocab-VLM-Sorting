"""Conveyor scene with the LiteArm SE + LiteGrip replacing the YAM Pro arm.

Builds the Hydrogen-version scene with `SceneConfig(robot="litearm")`, keeping
the original dark environment, key/fill/rim lighting and key-light shadows.
Supports both interactive inspection and `--demo` closed-loop autonomous sorting
using `LiteArmCookieSorter` + `litearm_controller_params.yaml`.

Usage
-----
    python -m conveyor_sorting.cli.viewer_litearm              # open scene with live physics
    python -m conveyor_sorting.cli.viewer_litearm --paused     # open frozen for inspection
    python -m conveyor_sorting.cli.viewer_litearm --demo       # run closed-loop controller in viewer

Keyboard (interactive mode)
---------------------------
    Space   pause / resume physics
    B       toggle the conveyor belt
    C       cycle camera (free -> main_camera -> hero_camera -> overhead_camera)
    R       reset to the LiteArm home pose
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import mujoco.viewer

from conveyor_sorting.simulation.scene_builder import (
    LITEARM_COOKIE_HOME_QPOS as HOME_QPOS,
    SceneConfig,
    build_sorting_scene,
)

GLFW_KEY_SPACE = 32
GLFW_KEY_B = 66
GLFW_KEY_C = 67
GLFW_KEY_R = 82

CAMERA_MODES = ["free", "main_camera", "hero_camera", "overhead_camera"]


def _set_free_camera(viewer: mujoco.viewer.Handle) -> None:
    cam = viewer.cam
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.fixedcamid = -1
    cam.lookat[:] = [0.20, 0.00, 0.12]
    cam.distance = 0.95
    cam.azimuth = 52.0
    cam.elevation = 28.0


def _set_fixed_camera(model: mujoco.MjModel, viewer: mujoco.viewer.Handle, name: str) -> None:
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if cid >= 0:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = cid
        print(f"[c] camera -> {name}")


def _cycle_camera(model: mujoco.MjModel, viewer: mujoco.viewer.Handle, idx: list[int]) -> None:
    idx[0] = (idx[0] + 1) % len(CAMERA_MODES)
    name = CAMERA_MODES[idx[0]]
    if name == "free":
        _set_free_camera(viewer)
        print("[c] camera -> free")
        return
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if cid >= 0:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = cid
        print(f"[c] camera -> {name}")
    else:
        _set_free_camera(viewer)


def _reset_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetData(model, data)
    for name, q in HOME_QPOS.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = q
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        if name in HOME_QPOS:
            data.ctrl[i] = HOME_QPOS[name]
    mujoco.mj_forward(model, data)


class _ViewerClosed(Exception):
    """Raised from controller callback when viewer window closes."""


def _run_demo(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cfg: SceneConfig,
    params_path: Path | None,
    max_time_s: float,
) -> None:
    from conveyor_sorting.control.litearm_controller import LiteArmCookieSorter

    sorter = LiteArmCookieSorter(model, data, cfg, params=params_path)
    sorter.reset_to_park()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        _set_fixed_camera(model, viewer, "main_camera")
        last_sync = [0.0]

        def on_step(_: mujoco.MjData) -> None:
            now = time.time()
            if now - last_sync[0] < 1.0 / 60.0:
                return
            last_sync[0] = now
            if not viewer.is_running():
                raise _ViewerClosed
            viewer.sync()

        print("Running LiteArm autonomous sorting episode (close window to abort)...")
        try:
            res = sorter.run_episode(max_time_s=max_time_s, frame_cb=on_step)
        except _ViewerClosed:
            print("Viewer closed, episode aborted.")
            return
        print(
            f"Episode finished: success={res.success} placed={res.placed_cookies}/{res.total_cookies} "
            f"attempts={res.pick_attempts} missed={res.missed_picks} sim_time={res.sim_duration_s:.2f}s"
        )
        viewer.sync()
        while viewer.is_running():
            viewer.sync()
            time.sleep(1.0 / 60.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="run closed-loop LiteArm sorting controller in viewer")
    parser.add_argument("--params", type=Path, default=None, help="path to litearm_controller_params.yaml")
    parser.add_argument("--belt-speed", type=float, default=-0.050, help="conveyor belt velocity along Y (m/s)")
    parser.add_argument("--demo-time", type=float, default=26.0, help="max simulated seconds for --demo")
    parser.add_argument("--paused", action="store_true", help="open interactive mode with physics paused")
    parser.add_argument("--belt", action="store_true", help="start interactive mode with conveyor belt ON")
    parser.add_argument("--multi-item", action="store_true", help="load randomized multi-item scene from scene_items_config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="random seed for --multi-item scene (implies --multi-item)")
    args = parser.parse_args()

    use_multi = args.multi_item or (args.seed is not None)
    if use_multi and not args.demo:
        from conveyor_sorting.simulation.multi_item_scene import MultiItemSortingScene

        mscene = MultiItemSortingScene(robot="litearm", belt_speed_y=args.belt_speed, seed=args.seed)
        st = mscene.reset(seed=args.seed)
        model, data, cfg = st.model, st.data, st.cfg
        print(f"Loaded multi-item scene (seed={st.seed}): {[p.name for p in st.placements]}")
    else:
        spec, cfg = build_sorting_scene(SceneConfig(robot="litearm", belt_speed_y=args.belt_speed))
        model = spec.compile()
        data = mujoco.MjData(model)

    if args.demo:
        _run_demo(model, data, cfg, args.params, args.demo_time)
        return

    _reset_home(model, data)
    belt_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "conveyor_belt_slide")
    belt_qadr = int(model.jnt_qposadr[belt_jid])
    belt_dof = int(model.jnt_dofadr[belt_jid])
    belt_act = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_conveyor_belt"))

    state = {"paused": args.paused, "belt": args.belt}
    cam_idx = [1]  # start on main_camera
    viewer_ref: list[mujoco.viewer.Handle | None] = [None]
    dt = float(model.opt.timestep)
    steps_per_frame = max(1, int(round((1.0 / 60.0) / dt)))

    def on_key(key: int) -> None:
        if key == GLFW_KEY_SPACE:
            state["paused"] = not state["paused"]
            print("[space]", "paused" if state["paused"] else "running")
        elif key == GLFW_KEY_B:
            state["belt"] = not state["belt"]
            print("[b] belt", "ON" if state["belt"] else "OFF")
        elif key == GLFW_KEY_C and viewer_ref[0] is not None:
            _cycle_camera(model, viewer_ref[0], cam_idx)
        elif key == GLFW_KEY_R:
            _reset_home(model, data)
            print("[r] reset to LiteArm home")

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer_ref[0] = viewer
        viewer.sync()
        _set_fixed_camera(model, viewer, "main_camera")
        print("LiteArm conveyor open. Space = pause/play, B = belt, C = camera, R = reset.")
        while viewer.is_running():
            if not state["paused"]:
                for _ in range(steps_per_frame):
                    if state["belt"]:
                        data.qpos[belt_qadr] = 0.0
                        data.qvel[belt_dof] = cfg.belt_speed_y
                        data.ctrl[belt_act] = cfg.belt_speed_y
                    else:
                        data.ctrl[belt_act] = 0.0
                    mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(1.0 / 60.0)


if __name__ == "__main__":
    main()
