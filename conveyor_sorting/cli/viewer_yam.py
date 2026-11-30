"""Interactive MuJoCo viewer for the YAM Pro + moving conveyor + cookie sorting scene.

Usage
-----
    .venv/bin/python -m conveyor_sorting.cli.viewer_yam             # open the scene with live physics
    .venv/bin/python -m conveyor_sorting.cli.viewer_yam --paused    # open frozen for inspection
    .venv/bin/python -m conveyor_sorting.cli.viewer_yam --demo      # run the closed-loop sorter inside the viewer

Keyboard (viewport window focused)
----------------------------------
    Space   pause / resume physics
    B       toggle the conveyor belt
    C       cycle camera (free -> main_camera -> hero_camera -> overhead_camera)
    R       reset the scene
    Mouse   orbit / pan / zoom (standard MuJoCo viewer controls)
"""

from __future__ import annotations

import argparse
import time
from typing import Callable

import mujoco
import mujoco.viewer
import numpy as np

from conveyor_sorting.control.yam_controller import MovingBeltSorter
from conveyor_sorting.simulation.scene_builder import SceneConfig, build_sorting_scene

GLFW_KEY_SPACE = 32
GLFW_KEY_B = 66
GLFW_KEY_C = 67
GLFW_KEY_R = 82


class _ViewerClosed(Exception):
    """Raised from a controller callback when the viewer window is closed."""


def _set_camera(viewer: mujoco.viewer.Handle) -> None:
    """Frames the arm, boxes and conveyor together as the initial free camera."""
    cam = viewer.cam
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.20, 0.00, 0.12]
    cam.distance = 0.95
    cam.azimuth = 52.0
    cam.elevation = 28.0


def _cycle_camera(model: mujoco.MjModel, viewer: mujoco.viewer.Handle, cam_idx: list[int]) -> None:
    """Cycles between free camera and named fixed scene cameras."""
    modes = ["free", "main_camera", "hero_camera", "overhead_camera"]
    cam_idx[0] = (cam_idx[0] + 1) % len(modes)
    mode = modes[cam_idx[0]]
    if mode == "free":
        _set_camera(viewer)
        print("[c] camera -> free")
    else:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, mode)
        if cid >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = cid
            print(f"[c] camera -> {mode}")
        else:
            _set_camera(viewer)
            print("[c] camera -> free")


def _run_demo(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sorter: MovingBeltSorter,
    max_time_s: float,
) -> None:
    """Runs the autonomous sorting episode live, syncing the viewer at ~60 Hz."""
    with mujoco.viewer.launch_passive(model, data) as viewer:
        _set_camera(viewer)
        last_sync = [0.0]

        def on_step(_: mujoco.MjData) -> None:
            now = time.time()
            if now - last_sync[0] < 1.0 / 60.0:
                return
            last_sync[0] = now
            if not viewer.is_running():
                raise _ViewerClosed
            viewer.sync()

        print("Running sorting episode (close the window to abort)...")
        try:
            res = sorter.run_episode(max_time_s=max_time_s, frame_cb=on_step)
        except _ViewerClosed:
            print("Viewer closed, episode aborted.")
            return
        print(
            f"Episode finished: success={res.success} "
            f"placed={res.placed_cookies}/{res.total_cookies} "
            f"sim_time={res.sim_duration_s:.2f}s"
        )
        viewer.sync()

        print("Close the viewer window to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(1.0 / 60.0)


def _run_interactive(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sorter: MovingBeltSorter,
    cfg: SceneConfig,
    paused: bool,
    speed: float,
) -> None:
    """Steps physics at `speed` x real time while the user flies around the scene."""
    state = {"paused": paused, "belt": False}
    anchor = {"sim": float(data.time), "wall": time.time()}
    cam_idx = [0]
    viewer_ref: list[mujoco.viewer.Handle | None] = [None]

    def reset_clock() -> None:
        anchor["sim"] = float(data.time)
        anchor["wall"] = time.time()

    def on_key(key: int) -> None:
        if key == GLFW_KEY_SPACE:
            state["paused"] = not state["paused"]
            reset_clock()
            print("[space]", "paused" if state["paused"] else "running")
        elif key == GLFW_KEY_B:
            state["belt"] = not state["belt"]
            print("[b] belt", "ON" if state["belt"] else "OFF")
        elif key == GLFW_KEY_C and viewer_ref[0] is not None:
            _cycle_camera(model, viewer_ref[0], cam_idx)
        elif key == GLFW_KEY_R:
            mujoco.mj_resetData(model, data)
            sorter.reset_to_park()
            reset_clock()
            print("[r] scene reset")

    dt = float(model.opt.timestep)
    belt_act = sorter.belt_act
    belt_speed = float(cfg.belt_speed_y)

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer_ref[0] = viewer
        _set_camera(viewer)
        print("Scene open. Space = pause/play, B = belt, C = cycle camera, R = reset.")
        while viewer.is_running():
            if state["paused"]:
                viewer.sync()
                time.sleep(1.0 / 60.0)
                continue

            target_time = anchor["sim"] + (time.time() - anchor["wall"]) * speed
            n_steps = int((target_time - float(data.time)) / dt)
            if n_steps <= 0:
                viewer.sync()
                time.sleep(0.001)
                continue

            # Cap the burst so the window stays responsive on slow frames.
            n_steps = min(n_steps, 250)
            for _ in range(n_steps):
                if state["belt"]:
                    # Treadmill boundary condition: keep the belt body visually in
                    # place while its surface moves at the belt speed.
                    data.qpos[sorter.belt_qadr] = 0.0
                    data.qvel[sorter.belt_dof] = belt_speed
                    data.ctrl[belt_act] = belt_speed
                else:
                    data.ctrl[belt_act] = 0.0
                mujoco.mj_step(model, data)
            viewer.sync()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--demo", action="store_true", help="run the closed-loop sorting controller in the viewer"
    )
    parser.add_argument("--paused", action="store_true", help="open with physics paused")
    parser.add_argument(
        "--speed", type=float, default=1.0, help="real-time speed multiplier (default 1.0)"
    )
    parser.add_argument(
        "--demo-time", type=float, default=22.0, help="max simulated seconds for --demo (default 22)"
    )
    args = parser.parse_args()

    spec, cfg = build_sorting_scene(SceneConfig())
    model = spec.compile()
    data = mujoco.MjData(model)

    sorter = MovingBeltSorter(model, data, cfg)
    sorter.reset_to_park()

    if args.demo:
        _run_demo(model, data, sorter, args.demo_time)
    else:
        _run_interactive(model, data, sorter, cfg, args.paused, args.speed)


if __name__ == "__main__":
    main()
