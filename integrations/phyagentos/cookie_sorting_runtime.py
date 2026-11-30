"""Load the native cookie scene with the Forge v1 simulator's Dora interface."""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys


def main() -> int:
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(Path(__file__).with_name("mujoco_sim_v1.zip")))

    import mujoco
    from mujoco_sim import runtime, scene
    from mujoco_sim.main import cli

    build_specs = scene.build_joints_and_actuators

    def build_native_specs(config, robot):
        joints, actuators = build_specs(config, robot)
        # The source uses an underscore prefix. Forge aliases it explicitly,
        # preserving its public joint IDs and the original model names.
        return (
            [replace(joint, mj_name=f"litearm_{joint.mj_name or joint.name}") for joint in joints],
            [replace(drive, mj_name=f"litearm_{drive.mj_name or drive.name}") for drive in actuators],
        )

    def load_native_model(config):
        model = mujoco.MjModel.from_binary_path(str(config.model_path))
        return model, mujoco.MjData(model)

    reset_scene = scene.reset_simulation_state

    def reset_native_scene(model, data, config, simulators, planar_base=None):
        reset_scene(model, data, config, simulators, planar_base)
        # The viewer initializes both fingers. The second slider is passive
        # and its position is not part of the PAOS command contract.
        data.joint("litearm_gripper_left").qpos[:] = data.joint("litearm_gripper").qpos
        mujoco.mj_forward(model, data)

    # These hooks only apply to this process. Command handling, stepping,
    # image encoding and publishing come from the existing Forge node.
    scene.load_model_and_data = load_native_model
    scene.reset_simulation_state = reset_native_scene
    scene.build_joints_and_actuators = build_native_specs

    belt_speed = float(os.environ.get("PAOS_COOKIE_BELT_SPEED_MPS", "0"))
    if not math.isfinite(belt_speed) or abs(belt_speed) > 0.05:
        raise ValueError("Cookie belt speed must be finite and within ±0.05 m/s")
    if belt_speed:
        class MovingConveyorRuntime(runtime.MuJoCoNodeRuntime):
            def __init__(self, config):
                super().__init__(config)
                self.belt = self.data.joint("conveyor_belt_slide")
                self.drive = self.data.actuator("act_conveyor_belt")
                self.tcp = self.data.site("litearm_grasp_tcp")
                self.belt_started = False
                self.next_observation = 0.0
                self.cookies = [name for name in self.pose_body_ids if name.startswith("cookie_")]
                self.belt_geom = self.model.geom("conveyor_belt_surface").id
                self.pad_geoms = {self.model.geom(f"litearm_finger_{i}_pad_collision").id for i in (1, 2)}

            def _handle_sim_command(self, event):
                previous_episode = self.episode_index
                super()._handle_sim_command(event)
                if self.episode_index != previous_episode:
                    self.belt_started = False
                    self.next_observation = 0.0

            def _step_physics(self):
                # Stage the belt until the wrist enters the pickup area. It
                # then runs through grasp, transfer and placement.
                x, _, z = self.tcp.xpos
                if not self.belt_started and x > 0.32 and z < 0.125:
                    self.belt_started = True
                if not self.belt_started:
                    super()._step_physics()
                    return
                n_steps = max(1, round(self.control_period_sec / self.physics_dt))
                for _ in range(n_steps):
                    # Same treadmill boundary condition as the source scene's
                    # controller: surface velocity with a stationary belt body.
                    self.belt.qpos[0] = 0.0
                    self.belt.qvel[0] = belt_speed
                    self.drive.ctrl[0] = belt_speed
                    mujoco.mj_step(self.model, self.data)
                self.sim_time += n_steps * self.physics_dt
                self.current_step += n_steps

            def _send_pose_output(self):
                super()._send_pose_output()
                if self.sim_time + 1e-9 < self.next_observation:
                    return
                self.next_observation += 0.1
                partners = {}
                for contact in self.data.contact:
                    partners.setdefault(contact.geom1, set()).add(contact.geom2)
                    partners.setdefault(contact.geom2, set()).add(contact.geom1)
                cookies = {}
                for name in self.cookies:
                    geom = self.model.geom(f"{name}_col").id
                    contacted = partners.get(geom, set())
                    cookies[name] = {
                        "xyz_m": self.data.body(name).xpos.tolist(),
                        "finger_pad_contacts": len(contacted & self.pad_geoms),
                        "belt_contact": self.belt_geom in contacted,
                        "boxes_in_contact": sorted({self.model.body(int(self.model.geom_bodyid[g])).name
                                                    for g in contacted
                                                    if self.model.body(int(self.model.geom_bodyid[g])).name.startswith("box_")}),
                    }
                payload = {
                    "episode": self.episode_index, "sim_time_s": self.sim_time,
                    "belt_started": self.belt_started, "belt_command_m_s": float(self.drive.ctrl[0]),
                    "belt_measured_m_s": float(self.belt.qvel[0]), "tcp_xyz_m": self.tcp.xpos.tolist(),
                    "gripper_opening_m": float(self.data.joint("litearm_gripper").qpos[0]), "cookies": cookies,
                }
                self.node.send_output("cookie_scene_state", json.dumps(payload).encode("utf-8"))

        runtime.MuJoCoNodeRuntime = MovingConveyorRuntime
    return cli()


if __name__ == "__main__":
    raise SystemExit(main())
