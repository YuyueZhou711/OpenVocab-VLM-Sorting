"""Simulation-side Studio plugin for the multi-item LiteArm conveyor sorting scene."""

from __future__ import annotations

import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

from conveyor_sorting.simulation import scene_builder
from conveyor_sorting.simulation.multi_item_scene import (
    DEFAULT_SCENE_ITEMS_CONFIG,
    build_sorting_zones,
    load_scene_items_config,
    sample_randomized_items,
)
from integrations.mujoco_studio import messages as user_messages

HOME_QPOS = {
    "litearm_joint1": -1.2637,
    "litearm_joint2": -0.6306,
    "litearm_joint3": -0.2231,
    "litearm_joint4": -2.3255,
    "litearm_joint5": 1.4582,
    "litearm_joint6": 0.1424,
    "litearm_joint7": -1.4345,
    "litearm_gripper": 0.0425,
    "litearm_gripper_left": 0.0425,
}


class SimPlugin(plugin.SimPlugin):
    """Builds the multi-item LiteArm + SimReady assets + conveyor sorting MjSpec and drives physics."""

    seed: int = 42
    num_items: int = 4
    force_mode: int = 0  # 0=Random Mixed, 1=All Front-Up, 2=All Back-Up
    belt_speed_y: float = 0.0
    hold_park: bool = True

    reset_requested: bool = True
    item_rows: tuple[user_messages.ItemSummaryRow, ...] = ()
    belt_qadr: int = -1
    belt_dof: int = -1
    belt_act: int = -1
    arm_ctrl_targets: dict[int, float] | None = None

    def build_spec(self) -> mujoco.MjSpec:
        cfg_data = load_scene_items_config()
        force_front = None if self.force_mode == 0 else (self.force_mode == 1)
        placements = sample_randomized_items(
            cfg_data,
            seed=int(self.seed),
            num_items=int(self.num_items),
            force_front_up=force_front,
        )
        self.item_rows = tuple(
            user_messages.ItemSummaryRow(
                name=p.name,
                item_type=p.item_type,
                label_id=p.label_id,
                category=p.category,
                sorting_zone=p.sorting_zone,
                front_up=p.front_up,
            )
            for p in placements
        )

        conv = cfg_data["conveyor"]
        zones = build_sorting_zones(cfg_data)
        scene_cfg = scene_builder.SceneConfig(
            conveyor_x=float(conv["x"]),
            conveyor_half_len_y=float(conv["half_len_y"]),
            conveyor_half_width_x=float(conv["half_width_x"]),
            conveyor_top_z=float(conv["top_z"]),
            belt_speed_y=float(self.belt_speed_y),
            robot="litearm",
            items=placements,
            sorting_zones=zones,
            seed=int(self.seed),
        )
        spec, _ = scene_builder.build_sorting_scene(scene_cfg)
        # Initial free-camera framing across arm, sorting zones, and conveyor
        spec.stat.center = [0.22, 0.0, 0.14]
        spec.stat.extent = 0.85
        spec.visual.global_.azimuth = 50.0
        spec.visual.global_.elevation = -28.0
        return spec

    def _apply_home_pose(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        for jname, qval in HOME_QPOS.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = qval
        for aid in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            if aname in HOME_QPOS:
                data.ctrl[aid] = HOME_QPOS[aname]
        mujoco.mj_forward(model, data)

    def _cache_handles(self, model: mujoco.MjModel) -> None:
        bjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "conveyor_belt_slide")
        self.belt_qadr = int(model.jnt_qposadr[bjid]) if bjid >= 0 else -1
        self.belt_dof = int(model.jnt_dofadr[bjid]) if bjid >= 0 else -1
        self.belt_act = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_conveyor_belt"))
        targets: dict[int, float] = {}
        for aid in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            if aname in HOME_QPOS:
                targets[int(aid)] = float(HOME_QPOS[aname])
        self.arm_ctrl_targets = targets

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        spec = self.build_spec()
        self.handle.set_model(
            spec, watch=[str(DEFAULT_SCENE_ITEMS_CONFIG), scene_builder.__file__]
        )
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        self._cache_handles(event.model)
        if self.reset_requested:
            self.reset_requested = False
            mujoco.mj_resetData(event.model, event.data)
            self._apply_home_pose(event.model, event.data)
        self.handle.send_to_viewer(
            user_messages.ConveyorTelemetry(
                seed=int(self.seed),
                sim_time=float(event.data.time),
                belt_speed_y=float(self.belt_speed_y),
                items=self.item_rows,
            )
        )

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self.handle.reload()

    @messages.handler
    def on_scene_params(self, snapshot: user_messages.SceneParamsConfig) -> None:
        need_reload = (
            snapshot.seed != self.seed
            or snapshot.num_items != self.num_items
            or snapshot.force_mode != self.force_mode
        )
        self.seed = int(snapshot.seed)
        self.num_items = int(snapshot.num_items)
        self.force_mode = int(snapshot.force_mode)
        self.belt_speed_y = float(snapshot.belt_speed_y)
        self.hold_park = bool(snapshot.hold_park)
        if need_reload:
            self.reset_requested = True
            self.handle.reload()

    @messages.handler
    def on_reset_scene(self, event: user_messages.ResetSceneEvent) -> None:
        del event
        self.reset_requested = True
        self.handle.reload()

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        data = event.data
        if self.belt_qadr >= 0 and self.belt_dof >= 0 and self.belt_act >= 0:
            data.qpos[self.belt_qadr] = 0.0
            data.qvel[self.belt_dof] = float(self.belt_speed_y)
            data.ctrl[self.belt_act] = float(self.belt_speed_y)
        if self.hold_park and self.arm_ctrl_targets:
            for aid, val in self.arm_ctrl_targets.items():
                data.ctrl[aid] = val

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        self.handle.send_to_viewer(
            user_messages.ConveyorTelemetry(
                seed=int(self.seed),
                sim_time=float(event.data.time),
                belt_speed_y=float(self.belt_speed_y),
                items=self.item_rows,
            )
        )
