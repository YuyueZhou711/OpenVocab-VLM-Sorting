"""Shared Studio messages between sim_plugin.py and viewer_plugin.py for multi-item conveyor sorting."""

from __future__ import annotations

import dataclasses

from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SceneParamsConfig(messages.Snapshot):
    """UI -> sim: interactive scene randomization and belt parameters."""

    seed: int = 42
    num_items: int = 4
    force_mode: int = 0  # 0=Random Mixed, 1=All Front-Up, 2=All Back-Up
    belt_speed_y: float = 0.0
    hold_park: bool = True


@dataclasses.dataclass(frozen=True)
class ResetSceneEvent(messages.Event):
    """UI -> sim: rebuild & reset scene immediately."""


@dataclasses.dataclass(frozen=True)
class ItemSummaryRow:
    """Compact summary of one spawned item on the belt."""

    name: str
    item_type: str
    label_id: str
    category: str
    sorting_zone: str
    front_up: bool


@dataclasses.dataclass(frozen=True)
class ConveyorTelemetry(messages.Snapshot):
    """sim -> UI: live simulation status and item metadata."""

    seed: int = 42
    sim_time: float = 0.0
    belt_speed_y: float = 0.0
    items: tuple[ItemSummaryRow, ...] = ()
