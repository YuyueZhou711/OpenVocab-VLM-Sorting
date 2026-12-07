"""Unprivileged RGB-D perception and SE(3) pick-and-place-in-box controller for LiteArm + D405."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from litearm_sim2real.config_cal import CalibrationBundle, CameraCalibration, load_calibration_bundle
from litearm_sim2real.constants import (
    ARM_JOINTS,
    CONTROL_PERIOD_S,
    D405_CONFIG_DIR,
    GOAL_POSITION_KEYS,
    GRIPPER_JOINT,
    JOINT_POSITION_KEYS,
    OVERHEAD_CAM,
    OVERHEAD_CAM_DEPTH,
    PAD_TCP_OFFSET_Z_M,
    TIP_TCP_OFFSET_Z_M,
)
from litearm_sim2real.safety import LiteArmSafetyAndIk

if TYPE_CHECKING:
    from conveyor_sorting.perception.graspgen_client import GraspGenRemoteClient, LiteGripGraspCandidate
    from conveyor_sorting.perception.qwen_vlm_client import QwenVLMRemoteClient
    from conveyor_sorting.perception.sam3_client import SAM3RemoteClient


@dataclass(frozen=True)
class DetectedItem:
    """3D localized graspable target item in LiteArm base frame."""

    center_base: np.ndarray  # [x, y, z_table]
    table_z_m: float
    top_z_m: float
    height_m: float
    width_minor_m: float
    width_major_m: float
    grasp_yaw_rad: float  # jaw opening axis angle in base XY (perpendicular to major axis)
    centroid_uv: tuple[float, float]
    area_px: int
    label: str
    score: float
    target_box_key: str = ""
    graspgen_candidates: tuple[Any, ...] = ()
    grasp_source: str = "pca"
    mask_bool: np.ndarray | None = None
    vlm_category: str = ""
    vlm_confidence: float = 0.0


@dataclass(frozen=True)
class DetectedBox:
    """3D localized open drop box in LiteArm base frame."""

    center_base: np.ndarray  # [x, y, z_table]
    rim_z_m: float
    span_xy_m: tuple[float, float]
    centroid_uv: tuple[float, float]
    score: float
    label: str = "box"


@dataclass(frozen=True)
class PerceptionStats:
    """Per-frame perception timing and backend provenance."""

    backend: str  # "sam3", "local_rgbd", or "local_rgbd_fallback"
    sam3_wall_s: float = 0.0
    sam3_server_timing_ms: dict[str, float] = field(default_factory=dict)
    sam3_detections_raw: int = 0
    sam3_error: str = ""
    qwen_wall_s: float = 0.0
    graspgen_wall_s: float = 0.0
    rgbd_localize_s: float = 0.0
    total_s: float = 0.0


# Camera-bracket-safe observation pose for multi-item `--loop` clearing:
# - Stays on the same safe front-left side as folded `q_start` (j1=+0.28) so the upper
#   arm NEVER swings backward into the overhead D405 camera pole behind the robot base
# - >= 0.20 rad margin from every LiteArm joint bound (eliminates folded rest-stop sag)
OBSERVE_POSE_Q = np.array([0.28, -1.52, 0.16, -2.85, 0.15, -0.26, 0.0], dtype=np.float64)
# Real-hardware-verified fixed end-of-session parking pose (>=0.21 rad shoulder/elbow
# margin, >=1.29 rad wrist margin, clear of overhead camera bracket & workspace FOV).
FINAL_PARK_POSE_Q = OBSERVE_POSE_Q.copy()


@dataclass(frozen=True)
class PlacedBoxDrop:
    """Tracks one already-placed item inside a target box for conflict-free slot allocation."""

    xy: tuple[float, float]
    quadrants: frozenset[int]
    is_thin: bool = False
    footprint_xy: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class BoxDropSlot:
    """Candidate in-box drop pose with quadrant occupancy and barrel-alignment yaw."""

    xy: tuple[float, float]
    yaw_rad: float | None = None
    strict_yaw: bool = False
    quadrants: frozenset[int] = frozenset()
    footprint_xy: tuple[tuple[float, float], ...] = ()
    is_strip: bool = False
    slot_kind: str = "quadrant"


@dataclass(frozen=True)
class PickPlacePlan:
    """Collision-checked 7-DoF trajectory from start -> pick -> lift -> drop -> post_place."""

    item: DetectedItem
    box: DetectedBox
    grip_norm_closed: float
    q_start: np.ndarray
    q_unfold: np.ndarray
    q_pre_pick: np.ndarray
    q_pick: np.ndarray
    q_lift: np.ndarray
    q_above_box: np.ndarray
    q_drop: np.ndarray
    drop_target_xy: tuple[float, float]
    q_post_place: np.ndarray = field(default_factory=lambda: OBSERVE_POSE_Q.copy())
    skip_unfold_entry: bool = False
    skip_unfold_exit: bool = False
    end_at_unfold: bool = False
    grasp_source: str = "pca"
    grasp_confidence: float = 0.0
    drop_quadrants: frozenset[int] = frozenset()
    drop_footprint_xy: tuple[tuple[float, float], ...] = ()
    drop_slot_kind: str = "quadrant"


def _smoothstep_cos(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 0.5 * (1.0 - float(np.cos(np.pi * u)))


def _xy_to_box_quadrant(x: float, y: float, bx: float, by: float) -> int:
    """Maps `(x, y)` relative to box center `(bx, by)` to quadrant index `0..3`.

    Quadrant layout in base XY:
      0: (+x, -y)   1: (-x, -y)
      2: (+x, +y)   3: (-x, +y)
    """
    qx = 0 if float(x) >= float(bx) else 1
    qy = 0 if float(y) <= float(by) else 2
    return qx + qy


def is_slender_thin_item(item: DetectedItem) -> bool:
    """True for elongated slender items (pens, markers, screwdrivers), excluding wide mice/brackets and tall bottles."""
    h = float(item.height_m)
    if h >= 0.055:
        return False
    w_min = max(1e-3, float(item.width_minor_m))
    w_maj = float(item.width_major_m)
    if w_min > 0.038:
        return False
    return h < 0.032 or (w_maj / w_min) >= 2.2


def is_long_thin_for_box(item: DetectedItem, box: DetectedBox) -> bool:
    """True when an elongated slender item exceeds one quadrant and needs a 2-quadrant strip."""
    if not is_slender_thin_item(item):
        return False
    span_long = max(float(box.span_xy_m[0]), float(box.span_xy_m[1]))
    return float(item.width_major_m) > (0.50 * span_long - 0.015)


def _segment_footprint_xy(
    center_xy: tuple[float, float],
    barrel_angle_rad: float,
    length_m: float,
) -> tuple[tuple[float, float], ...]:
    """Returns 3 sample points along an elongated object's centerline inside the box."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    half = 0.35 * max(0.0, float(length_m))
    if half < 0.015:
        return ((cx, cy),)
    dx = half * float(np.cos(barrel_angle_rad))
    dy = half * float(np.sin(barrel_angle_rad))
    return ((cx, cy), (cx - dx, cy - dy), (cx + dx, cy + dy))


def _normalize_placed_drops(
    box: DetectedBox,
    placed_xy: Sequence[tuple[float, float]] = (),
    placed_drops: Sequence[PlacedBoxDrop] = (),
) -> list[PlacedBoxDrop]:
    """Normalizes rich `PlacedBoxDrop` records and legacy `(x, y)` points into one list."""
    bx, by = float(box.center_base[0]), float(box.center_base[1])
    records: list[PlacedBoxDrop] = []
    for rec in placed_drops:
        qset = rec.quadrants or frozenset({_xy_to_box_quadrant(rec.xy[0], rec.xy[1], bx, by)})
        fp = rec.footprint_xy if rec.footprint_xy else ((float(rec.xy[0]), float(rec.xy[1])),)
        records.append(
            PlacedBoxDrop(
                xy=(float(rec.xy[0]), float(rec.xy[1])),
                quadrants=frozenset(qset),
                is_thin=bool(rec.is_thin),
                footprint_xy=tuple((float(px), float(py)) for px, py in fp),
            )
        )
    if placed_xy and not records:
        for px, py in placed_xy:
            pt = (float(px), float(py))
            records.append(
                PlacedBoxDrop(
                    xy=pt,
                    quadrants=frozenset({_xy_to_box_quadrant(pt[0], pt[1], bx, by)}),
                    is_thin=False,
                    footprint_xy=(pt,),
                )
            )
    return records


def generate_box_drop_slots(
    box: DetectedBox,
    item: DetectedItem,
    placed_xy: Sequence[tuple[float, float]] = (),
    *,
    placed_drops: Sequence[PlacedBoxDrop] = (),
    reserve_strip_for_thin: bool = False,
) -> list[BoxDropSlot]:
    """Generates ordered in-box drop slots using a unified 2x2 quadrant + 2-quadrant strip model.

    - Regular / tall / short-thin items (fit inside 1 quadrant): 2x2 interior quadrant slots
      `{0:(+x,-y), 1:(-x,-y), 2:(+x,+y), 3:(-x,+y)}`. When `reserve_strip_for_thin=True`
      (Plan B: a long thin item is also queued for the same box), the 2nd regular item packs
      into the same-side adjacent quadrant so an entire long-axis 2-quadrant half-strip stays
      completely free for the queued pen(s).
    - Long thin items (`height_m < 0.032 m` and longer than 1 quadrant, e.g. pens/markers):
      2-quadrant straight half-strips (long-axis primary, short-axis when `span_short` fits),
      open-diagonal fallback (`{1,2}` / `{0,3}`) if 2 regular items occupy opposite diagonals,
      and pen-only parallel sub-lanes inside a thin-only half-strip when 2+ pens share a box.
      Never overlaps quadrants occupied by regular/tall items while any conflict-free strip or
      thin-only sub-lane exists.
    Always appends the box center `(bx, by)` last as a safe fallback.
    """
    bx, by = float(box.center_base[0]), float(box.center_base[1])
    sx, sy = float(box.span_xy_m[0]), float(box.span_xy_m[1])
    is_thin = float(item.height_m) < 0.032
    long_thin = is_long_thin_for_box(item, box)

    records = _normalize_placed_drops(box, placed_xy=placed_xy, placed_drops=placed_drops)
    occ_regular: set[int] = set()
    occ_thin: set[int] = set()
    all_pts: list[tuple[float, float]] = []
    for rec in records:
        if rec.is_thin:
            occ_thin.update(rec.quadrants)
        else:
            occ_regular.update(rec.quadrants)
        all_pts.extend(rec.footprint_xy)
    occ_all = occ_regular | occ_thin

    def _min_clearance(pts: Sequence[tuple[float, float]]) -> float:
        if not all_pts:
            return 0.0
        return min(
            float(np.hypot(ax - px, ay - py))
            for ax, ay in pts
            for px, py in all_pts
        )

    long_is_x = sx >= sy
    long_strips = (frozenset({0, 1}), frozenset({2, 3})) if long_is_x else (frozenset({0, 2}), frozenset({1, 3}))

    if long_thin:
        length_m = float(item.width_major_m)
        span_long = max(sx, sy)
        span_short = min(sx, sy)
        # Keep elongated items (pens, markers, screwdrivers) well clear of box walls:
        # >= 5.0 cm lateral margin from outer rim and <= 2.2 cm (2.0 cm on +y) offset from
        # center so both the tool handle and the opening 80 mm gripper jaws never clip walls.
        lat_margin = max(0.050, 0.50 * float(item.width_minor_m) + 0.036)
        rx_lat = max(0.0, min(0.022, 0.50 * sx - lat_margin))
        ry_neg_lat = max(0.0, min(0.022, 0.50 * sy - lat_margin))
        ry_pos_lat = max(0.0, min(0.020, 0.50 * sy - lat_margin))
        # Extra-long tools (e.g. 16-18 cm screwdriver in a 19 cm box) leave < 1.6 cm per end
        # along the straight long axis; promote open diagonal slots (~23-25 cm) ahead of straight
        # strips so neither end hits the box rim even with slight off-center grasping.
        extra_long = length_m > (span_long - 0.032)

        # Jaw-opening yaw is perpendicular to the barrel (barrel_angle + pi/2).
        yaw_barrel_x = 0.5 * np.pi
        yaw_barrel_y = 0.0

        # Candidate tuples: (kind_rank, BoxDropSlot)
        # kind_rank: 0=long_strip (or diag when extra_long), 1=short_strip, 2=diagonal_strip, 3=thin_sublane
        cands: list[tuple[int, BoxDropSlot]] = []

        def _add_strip(
            kind_rank: int,
            xy: tuple[float, float],
            barrel_angle: float,
            quads: frozenset[int],
            slot_kind: str,
        ) -> None:
            cands.append(
                (
                    kind_rank,
                    BoxDropSlot(
                        xy=xy,
                        yaw_rad=float(barrel_angle + 0.5 * np.pi),
                        strict_yaw=True,
                        quadrants=quads,
                        footprint_xy=_segment_footprint_xy(xy, barrel_angle, length_m),
                        is_strip=True,
                        slot_kind=slot_kind,
                    ),
                )
            )

        # 1) Long-axis 2-quadrant half-strips (primary for standard-length pens/tools)
        long_rank = 1 if extra_long else 0
        if long_is_x:
            if ry_neg_lat >= 0.010:
                _add_strip(long_rank, (bx, by - ry_neg_lat), 0.0, frozenset({0, 1}), "strip_long_neg_y")
            if ry_pos_lat >= 0.010:
                _add_strip(long_rank, (bx, by + ry_pos_lat), 0.0, frozenset({2, 3}), "strip_long_pos_y")
        else:
            if rx_lat >= 0.010:
                _add_strip(long_rank, (bx + rx_lat, by), 0.5 * np.pi, frozenset({0, 2}), "strip_long_pos_x")
                _add_strip(long_rank, (bx - rx_lat, by), 0.5 * np.pi, frozenset({1, 3}), "strip_long_neg_x")

        # 2) Short-axis 2-quadrant half-strips (only with >= 1.9 cm clearance on EACH end)
        if span_short >= length_m + 0.038:
            short_rank = 2 if extra_long else 1
            if long_is_x:
                if rx_lat >= 0.010:
                    _add_strip(short_rank, (bx + rx_lat, by), 0.5 * np.pi, frozenset({0, 2}), "strip_short_pos_x")
                    _add_strip(short_rank, (bx - rx_lat, by), 0.5 * np.pi, frozenset({1, 3}), "strip_short_neg_x")
            else:
                if ry_neg_lat >= 0.010:
                    _add_strip(short_rank, (bx, by - ry_neg_lat), 0.0, frozenset({0, 1}), "strip_short_neg_y")
                if ry_pos_lat >= 0.010:
                    _add_strip(short_rank, (bx, by + ry_pos_lat), 0.0, frozenset({2, 3}), "strip_short_pos_y")

        # 3) Diagonal 2-quadrant strips (primary when extra_long; fallback when opposite diagonals are occupied)
        diag_rank = 0 if extra_long else 2
        diag_ang_q2q3 = float(np.arctan2(sy, sx))
        diag_ang_q1q4 = float(np.arctan2(-sy, sx))
        _add_strip(diag_rank, (bx, by), diag_ang_q2q3, frozenset({1, 2}), "strip_diag_q2q3")
        _add_strip(diag_rank, (bx, by), diag_ang_q1q4, frozenset({0, 3}), "strip_diag_q1q4")

        # 4) Pen-only parallel sub-lanes inside a long-axis half-strip that has thin item(s) ONLY
        #    (zero regular/tall items); keep >= 4.5 cm from outer rim so even a 2nd pen never hugs the wall.
        if long_is_x:
            max_y_lane = max(0.010, 0.50 * sy - 0.045)
            if frozenset({0, 1}).isdisjoint(occ_regular) and not frozenset({0, 1}).isdisjoint(occ_thin):
                inner_y = by - max(0.008, ry_neg_lat - 0.014)
                outer_y = by - min(max_y_lane, ry_neg_lat + 0.012)
                for sy_lane in (inner_y, outer_y):
                    _add_strip(3, (bx, float(sy_lane)), 0.0, frozenset({0, 1}), "strip_thin_sublane_neg_y")
            if frozenset({2, 3}).isdisjoint(occ_regular) and not frozenset({2, 3}).isdisjoint(occ_thin):
                inner_y = by + max(0.008, ry_pos_lat - 0.014)
                outer_y = by + min(max_y_lane, ry_pos_lat + 0.012)
                for sy_lane in (inner_y, outer_y):
                    _add_strip(3, (bx, float(sy_lane)), 0.0, frozenset({2, 3}), "strip_thin_sublane_pos_y")
        else:
            max_x_lane = max(0.010, 0.50 * sx - 0.045)
            if frozenset({0, 2}).isdisjoint(occ_regular) and not frozenset({0, 2}).isdisjoint(occ_thin):
                inner_x = bx + max(0.008, rx_lat - 0.014)
                outer_x = bx + min(max_x_lane, rx_lat + 0.012)
                for sx_lane in (inner_x, outer_x):
                    _add_strip(3, (float(sx_lane), by), 0.5 * np.pi, frozenset({0, 2}), "strip_thin_sublane_pos_x")
            if frozenset({1, 3}).isdisjoint(occ_regular) and not frozenset({1, 3}).isdisjoint(occ_thin):
                inner_x = bx - max(0.008, rx_lat - 0.014)
                outer_x = bx - min(max_x_lane, rx_lat + 0.012)
                for sx_lane in (inner_x, outer_x):
                    _add_strip(3, (float(sx_lane), by), 0.5 * np.pi, frozenset({1, 3}), "strip_thin_sublane_neg_x")

        def _strip_sort_key(entry: tuple[int, BoxDropSlot]) -> tuple[int, int, float, float]:
            kind_rank, slot = entry
            free_all = slot.quadrants.isdisjoint(occ_all)
            free_regular = slot.quadrants.isdisjoint(occ_regular)
            is_diag = slot.slot_kind.startswith("strip_diag_")
            if free_all and ((extra_long and is_diag) or (not extra_long and not is_diag and kind_rank in (0, 1))):
                tier = 0  # primary conflict-free channel (diagonal for extra-long; straight strip otherwise)
            elif free_all and kind_rank in (0, 1, 2):
                tier = 1  # secondary conflict-free channel (open diagonal, or straight strip if diag blocked)
            elif free_regular and kind_rank == 3:
                tier = 2  # pen-only parallel sub-lane (strictly clear of regular items)
            elif free_regular:
                tier = 3  # shares strip only with thin items
            else:
                tier = 4  # box saturated; maximize segment clearance
            reach = float(np.hypot(slot.xy[0], slot.xy[1]))
            if all_pts:
                clr = _min_clearance(slot.footprint_xy)
                return (tier, kind_rank, -round(clr, 4), 0.15 * reach)
            return (tier, kind_rank, reach, 0.0)

        cands.sort(key=_strip_sort_key)

        slots: list[BoxDropSlot] = []
        for _, slot in cands:
            dup = any(
                float(np.hypot(slot.xy[0] - q.xy[0], slot.xy[1] - q.xy[1])) <= 0.010
                and slot.quadrants == q.quadrants
                for q in slots
            )
            if not dup:
                slots.append(slot)

        # Always keep box center aligned with long axis as a safe fallback
        center_barrel = 0.0 if long_is_x else 0.5 * np.pi
        center_yaw = yaw_barrel_x if long_is_x else yaw_barrel_y
        if all(
            float(np.hypot(bx - q.xy[0], by - q.xy[1])) > 0.010 or q.slot_kind.startswith("strip_diag")
            for q in slots
        ):
            slots.append(
                BoxDropSlot(
                    xy=(bx, by),
                    yaw_rad=center_yaw,
                    strict_yaw=False,
                    quadrants=frozenset({0, 1, 2, 3}),
                    footprint_xy=_segment_footprint_xy((bx, by), center_barrel, length_m),
                    is_strip=True,
                    slot_kind="center_fallback",
                )
            )
        return slots

    # Regular / tall / short-thin items -> 1-quadrant slots
    is_slender = is_slender_thin_item(item)
    margin = (
        max(0.042, 0.50 * float(item.width_major_m) + 0.014)
        if is_slender
        else max(0.050, 0.50 * float(item.width_minor_m) + 0.020)
    )
    rx = max(0.0, min(0.038, 0.50 * sx - margin))
    ry_neg = max(0.0, min(0.038, 0.50 * sy - margin))
    # Slightly tighter +y offset so boxes with an open right-hand flap stay well inside walls
    ry_pos = max(0.0, min(0.026, 0.50 * sy - margin))
    short_thin_yaw = (0.5 * np.pi if long_is_x else 0.0) if is_slender else None

    raw_slots: list[BoxDropSlot] = []
    if rx >= 0.014 and (ry_neg >= 0.014 or ry_pos >= 0.014):
        for xy, q_idx in [
            ((bx + rx, by - ry_neg), 0),
            ((bx - rx, by - ry_neg), 1),
            ((bx + rx, by + ry_pos), 2),
            ((bx - rx, by + ry_pos), 3),
        ]:
            raw_slots.append(
                BoxDropSlot(
                    xy=xy,
                    yaw_rad=short_thin_yaw,
                    strict_yaw=False,
                    quadrants=frozenset({q_idx}),
                    footprint_xy=(xy,),
                    is_strip=False,
                    slot_kind=f"quadrant_q{q_idx + 1}",
                )
            )
    elif rx >= 0.014:
        for xy, qset, nm in [
            ((bx + rx, by), frozenset({0, 2}), "half_pos_x"),
            ((bx - rx, by), frozenset({1, 3}), "half_neg_x"),
        ]:
            raw_slots.append(
                BoxDropSlot(
                    xy=xy,
                    yaw_rad=short_thin_yaw,
                    strict_yaw=False,
                    quadrants=qset,
                    footprint_xy=(xy,),
                    is_strip=False,
                    slot_kind=nm,
                )
            )
    elif ry_neg >= 0.014 or ry_pos >= 0.014:
        for xy, qset, nm in [
            ((bx, by - ry_neg), frozenset({0, 1}), "half_neg_y"),
            ((bx, by + ry_pos), frozenset({2, 3}), "half_pos_y"),
        ]:
            raw_slots.append(
                BoxDropSlot(
                    xy=xy,
                    yaw_rad=short_thin_yaw,
                    strict_yaw=False,
                    quadrants=qset,
                    footprint_xy=(xy,),
                    is_strip=False,
                    slot_kind=nm,
                )
            )

    # Deduplicate near-identical slots
    slots = []
    for sl in raw_slots:
        if all(float(np.hypot(sl.xy[0] - q.xy[0], sl.xy[1] - q.xy[1])) > 0.012 for q in slots):
            slots.append(sl)

    if records:
        def _quad_sort_key(sl: BoxDropSlot) -> tuple[int, int, float, float]:
            conflict_tier = 0 if sl.quadrants.isdisjoint(occ_all) else 1
            # Plan B: when a long thin item is also queued for this box and >=1 item is
            # already placed, prefer packing into the same-side adjacent quadrant so at
            # least one full long-axis 2-quadrant half-strip stays completely free.
            reserve_pen = 0
            if reserve_strip_for_thin and conflict_tier == 0 and occ_all:
                new_occ = occ_all | sl.quadrants
                leaves_long_strip_free = any(st.isdisjoint(new_occ) for st in long_strips)
                reserve_pen = 0 if leaves_long_strip_free else 1
            clr = _min_clearance(sl.footprint_xy)
            reach = float(np.hypot(sl.xy[0], sl.xy[1]))
            return (conflict_tier, reserve_pen, -round(clr, 4), 0.15 * reach)

        slots.sort(key=_quad_sort_key)
    else:
        # First item into an empty box: pick the easiest-to-reach interior slot so the rest stays open
        slots.sort(key=lambda sl: float(np.hypot(sl.xy[0], sl.xy[1])))

    # Always keep center as a fallback candidate
    if all(float(np.hypot(bx - q.xy[0], by - q.xy[1])) > 0.010 for q in slots):
        slots.append(
            BoxDropSlot(
                xy=(bx, by),
                yaw_rad=short_thin_yaw,
                strict_yaw=False,
                quadrants=frozenset({0, 1, 2, 3}),
                footprint_xy=((bx, by),),
                is_strip=False,
                slot_kind="center_fallback",
            )
        )
    return slots


def generate_box_drop_candidates(
    box: DetectedBox,
    item: DetectedItem,
    placed_xy: Sequence[tuple[float, float]] = (),
    *,
    placed_drops: Sequence[PlacedBoxDrop] = (),
    reserve_strip_for_thin: bool = False,
) -> list[tuple[float, float]]:
    """Backward-compatible wrapper returning ordered in-box drop `(x, y)` coordinates."""
    return [
        slot.xy
        for slot in generate_box_drop_slots(
            box,
            item,
            placed_xy=placed_xy,
            placed_drops=placed_drops,
            reserve_strip_for_thin=reserve_strip_for_thin,
        )
    ]


def _make_tilted_down_rot(
    pos_xy: tuple[float, float],
    *,
    tilt_rad: float = 0.0,
    jaw_yaw_rad: float = 0.0,
) -> np.ndarray:
    """Builds `R_base_pad_tcp` pointing down (+Z_tcp ~ -Z_base) with jaw opening along `jaw_yaw_rad`."""
    phi = float(np.arctan2(pos_xy[1], pos_xy[0]))
    z_ax = np.array(
        [
            np.sin(tilt_rad) * np.cos(phi),
            np.sin(tilt_rad) * np.sin(phi),
            -np.cos(tilt_rad),
        ],
        dtype=np.float64,
    )
    z_ax /= np.linalg.norm(z_ax)
    # In pad_tcp frame, +Y is the jaw-opening axis (REAL_GRIPPER_FLANGE_YAW_RAD = pi/2).
    des_y = np.array([np.cos(jaw_yaw_rad), np.sin(jaw_yaw_rad), 0.0], dtype=np.float64)
    x_ax = np.cross(des_y, z_ax)
    if float(np.linalg.norm(x_ax)) < 1e-4:
        x_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_ax -= np.dot(x_ax, z_ax) * z_ax
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    return np.column_stack([x_ax, y_ax, z_ax])


def _estimate_workspace_table_z(pts_roi: np.ndarray, fallback_z: float) -> float:
    """Estimates dominant support surface Z (cardboard mat / tabletop) from lower height band."""
    if len(pts_roi) < 200:
        return float(fallback_z)
    zs = pts_roi[:, 2]
    p15, p65 = np.percentile(zs, [15, 65])
    band = zs[(zs >= p15 - 0.015) & (zs <= p65 + 0.015)]
    if band.size < 100:
        return float(np.median(zs))
    return float(np.median(band))


def detect_items_and_box_rgbd_with_stats(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    cal: CameraCalibration,
    *,
    sam3_client: SAM3RemoteClient | None = None,
    require_sam3: bool = False,
    item_prompts: Sequence[str] = ("orange cup", "cup", "bottle", "snack", "small object"),
    box_prompts: Sequence[str] = ("cardboard box", "open box"),
    safety: LiteArmSafetyAndIk | None = None,
    q_arm: Sequence[float] | None = None,
    gripper_norm: float = 1.0,
    nominal_table_z_m: float = 0.115,
    fixed_table_z_m: float | None = None,
    roi_base_xy: tuple[float, float, float, float] = (-0.45, 0.10, 0.08, 0.55),
    min_item_height_m: float = 0.015,
    max_item_height_m: float = 0.255,
) -> tuple[list[DetectedItem], DetectedBox | None, PerceptionStats]:
    """Detects graspable item(s) and the open drop box with detailed SAM 3 / RGB-D timing."""
    t_total0 = time.perf_counter()
    h, w = depth_m.shape
    robot_mask = None
    if safety is not None and q_arm is not None:
        robot_mask = safety.build_robot_mask(
            q_arm, gripper_norm, cal.k_mat, cal.base_to_pixel, w, h, radius_pad_m=0.024
        )

    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    valid = np.isfinite(depth_m) & (depth_m >= 0.20) & (depth_m <= 1.25)
    if robot_mask is not None:
        valid &= ~robot_mask

    pts = np.zeros((h, w, 3), dtype=np.float64)
    pts[valid] = cal.pixel_depth_to_base(u_grid[valid], v_grid[valid], depth_m[valid])

    x_lo, x_hi, y_lo, y_hi = roi_base_xy
    # Exclude robot arm base mounting plate region (x > 0.02 m, y < 0.14 m) from workspace ROI
    in_roi = (
        valid
        & (pts[..., 0] >= x_lo)
        & (pts[..., 0] <= x_hi)
        & (pts[..., 1] >= y_lo)
        & (pts[..., 1] <= y_hi)
        & ~((pts[..., 0] > 0.02) & (pts[..., 1] < 0.14))
    )
    if int(np.count_nonzero(in_roi)) < 500:
        dt = time.perf_counter() - t_total0
        return [], None, PerceptionStats(backend="local_rgbd", rgbd_localize_s=dt, total_s=dt)

    z_table = (
        float(fixed_table_z_m)
        if fixed_table_z_m is not None
        else _estimate_workspace_table_z(pts[in_roi], nominal_table_z_m)
    )
    height_map = pts[..., 2] - z_table

    items: list[DetectedItem] = []
    box: DetectedBox | None = None

    sam3_item_masks: list[tuple[np.ndarray, str, float]] = []
    sam3_box_masks: list[tuple[np.ndarray, float]] = []
    sam3_wall_s = 0.0
    sam3_server_timing_ms: dict[str, float] = {}
    sam3_raw_count = 0
    sam3_error = ""
    backend = "local_rgbd"

    if sam3_client is not None:
        t_s0 = time.perf_counter()
        try:
            resp = sam3_client.segment(
                rgb,
                prompts=list(item_prompts) + list(box_prompts),
                score_threshold=0.25,
                deduplicate_iou=0.45,
                min_area_px=250,
                return_masks=True,
            )
            sam3_wall_s = time.perf_counter() - t_s0
            sam3_server_timing_ms = dict(resp.timing_ms)
            sam3_raw_count = len(resp.detections)
            backend = "sam3"
            box_set = {p.lower() for p in box_prompts}
            for det in resp.detections:
                if det.mask is None:
                    continue
                m = det.mask.copy()
                if robot_mask is not None:
                    m &= ~robot_mask
                if det.prompt.lower() in box_set:
                    sam3_box_masks.append((m, float(det.score)))
                else:
                    sam3_item_masks.append((m, det.prompt, float(det.score)))
        except Exception as exc:  # noqa: BLE001
            sam3_wall_s = time.perf_counter() - t_s0
            sam3_error = str(exc)
            if require_sam3:
                raise RuntimeError(f"SAM 3 segmentation failed (--require-sam3): {exc}") from exc
            backend = "local_rgbd_fallback"
            sam3_item_masks.clear()
            sam3_box_masks.clear()

    # 1. Detect open drop box (large tall rectangular structure, span >= 0.12 m, rim > 0.06 m)
    box_mask_2d: np.ndarray | None = None
    if sam3_box_masks:
        for bmask, bscore in sorted(sam3_box_masks, key=lambda x: -x[1]):
            bm = bmask & in_roi & (height_map >= 0.060) & (height_map <= 0.25)
            if int(np.count_nonzero(bm)) < 1500:
                continue
            b_pts = pts[bm]
            sx = float(np.percentile(b_pts[:, 0], 95) - np.percentile(b_pts[:, 0], 5))
            sy = float(np.percentile(b_pts[:, 1], 95) - np.percentile(b_pts[:, 1], 5))
            if min(sx, sy) >= 0.11 and max(sx, sy) <= 0.40:
                x_mid = 0.5 * (float(np.percentile(b_pts[:, 0], 5)) + float(np.percentile(b_pts[:, 0], 95)))
                y_mid = 0.5 * (float(np.percentile(b_pts[:, 1], 5)) + float(np.percentile(b_pts[:, 1], 95)))
                uv_c = cal.base_to_pixel(np.array([x_mid, y_mid, z_table]))
                box_mask_2d = bmask.copy()
                box = DetectedBox(
                    center_base=np.array([x_mid, y_mid, z_table], dtype=np.float64),
                    rim_z_m=float(np.percentile(b_pts[:, 2], 92)),
                    span_xy_m=(sx, sy),
                    centroid_uv=(float(uv_c[0]), float(uv_c[1])),
                    score=bscore,
                )
                break

    if box is None:
        # Geometric RGB-D box detector: cardboard/wall rim > 7.5 cm above mat
        box_fg = in_roi & (height_map >= 0.075) & (height_map <= 0.25)
        box_u8 = (box_fg.astype(np.uint8)) * 255
        box_u8 = cv2.morphologyEx(box_u8, cv2.MORPH_CLOSE, np.ones((11, 11), dtype=np.uint8))
        n_b, b_lbl, b_stats, _ = cv2.connectedComponentsWithStats(box_u8)
        best_area = 0
        for idx in range(1, n_b):
            area = int(b_stats[idx, cv2.CC_STAT_AREA])
            if area < 2500:
                continue
            comp = b_lbl == idx
            c_pts = pts[comp]
            sx = float(np.percentile(c_pts[:, 0], 95) - np.percentile(c_pts[:, 0], 5))
            sy = float(np.percentile(c_pts[:, 1], 95) - np.percentile(c_pts[:, 1], 5))
            if max(sx, sy) < 0.14:
                continue
            if area > best_area:
                best_area = area
                x_mid = 0.5 * (float(np.percentile(c_pts[:, 0], 5)) + float(np.percentile(c_pts[:, 0], 95)))
                y_mid = 0.5 * (float(np.percentile(c_pts[:, 1], 5)) + float(np.percentile(c_pts[:, 1], 95)))
                uv_c = cal.base_to_pixel(np.array([x_mid, y_mid, z_table]))
                box_mask_2d = comp.copy()
                box = DetectedBox(
                    center_base=np.array([x_mid, y_mid, z_table], dtype=np.float64),
                    rim_z_m=float(np.percentile(c_pts[:, 2], 90)),
                    span_xy_m=(sx, sy),
                    centroid_uv=(float(uv_c[0]), float(uv_c[1])),
                    score=0.8,
                )

    def _measure_item(mask: np.ndarray, label: str, score: float) -> DetectedItem | None:
        m = mask & in_roi & (height_map >= min_item_height_m) & (height_map <= max_item_height_m)
        area = int(np.count_nonzero(m))
        if area < 250 or area > 40000:
            return None
        i_pts = pts[m]
        i_h = i_pts[:, 2] - z_table
        h95 = float(np.percentile(i_h, 95))
        if h95 < min_item_height_m or h95 > max_item_height_m:
            return None

        top_pts = i_pts[i_h >= 0.50 * h95]
        if len(top_pts) < 40:
            top_pts = i_pts

        # Exclude items whose footprint overlaps the drop box interior or outer walls/flaps
        cx = float(np.median(top_pts[:, 0]))
        cy = float(np.median(top_pts[:, 1]))
        if box is not None:
            bx, by = float(box.center_base[0]), float(box.center_base[1])
            half_x = 0.55 * box.span_xy_m[0] + (0.045 if label == "object" else 0.010)
            half_y = 0.55 * box.span_xy_m[1] + (0.045 if label == "object" else 0.010)
            if abs(cx - bx) < half_x and abs(cy - by) < half_y:
                return None

        # PCA in base XY to determine narrow width & optimal grasp yaw
        xy = top_pts[:, :2]
        mean_xy = np.mean(xy, axis=0)
        _, _, vt = np.linalg.svd(xy - mean_xy, full_matrices=False)
        proj = (xy - mean_xy) @ vt.T
        span0 = float(np.percentile(proj[:, 0], 96) - np.percentile(proj[:, 0], 4))
        span1 = float(np.percentile(proj[:, 1], 96) - np.percentile(proj[:, 1], 4))
        minor_w = min(span0, span1)
        major_w = max(span0, span1)
        if minor_w < 0.015 or minor_w > 0.085 or major_w > 0.18:
            return None
        minor_axis = vt[1] if span0 >= span1 else vt[0]
        jaw_yaw = float(np.arctan2(minor_axis[1], minor_axis[0]))

        ys, xs = np.where(m)
        u_c, v_c = float(np.mean(xs)), float(np.mean(ys))
        ray_pt = cal.ray_plane_to_base(u_c, v_c, z_table + 0.70 * h95)
        cx = 0.55 * float(ray_pt[0]) + 0.45 * cx
        cy = 0.55 * float(ray_pt[1]) + 0.45 * cy

        return DetectedItem(
            center_base=np.array([cx, cy, z_table], dtype=np.float64),
            table_z_m=z_table,
            top_z_m=z_table + h95,
            height_m=h95,
            width_minor_m=minor_w,
            width_major_m=major_w,
            grasp_yaw_rad=jaw_yaw,
            centroid_uv=(u_c, v_c),
            area_px=area,
            label=label,
            score=score,
        )

    # 2. Measure items from SAM 3 (or local RGB-D elevation blobs when SAM 3 is not required)
    if sam3_item_masks:
        for imask, ilabel, iscore in sam3_item_masks:
            cand = _measure_item(imask, ilabel, iscore)
            if cand is not None:
                items.append(cand)

    if not items and not (require_sam3 and backend == "sam3"):
        fg = in_roi & (height_map >= min_item_height_m) & (height_map <= max_item_height_m)
        if box_mask_2d is not None:
            box_excl = cv2.dilate(
                box_mask_2d.astype(np.uint8), np.ones((25, 25), dtype=np.uint8), iterations=1
            ) > 0
            fg &= ~box_excl
        fg_u8 = (fg.astype(np.uint8)) * 255
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8)
        for idx in range(1, n_lbl):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < 300 or area > 35000:
                continue
            cand = _measure_item(labels == idx, "object", min(1.0, area / 4000.0))
            if cand is not None:
                items.append(cand)

    items.sort(key=lambda x: (-x.score, -x.area_px))
    total_s = time.perf_counter() - t_total0
    stats_out = PerceptionStats(
        backend=backend,
        sam3_wall_s=round(sam3_wall_s, 4),
        sam3_server_timing_ms=sam3_server_timing_ms,
        sam3_detections_raw=sam3_raw_count,
        sam3_error=sam3_error,
        rgbd_localize_s=round(max(0.0, total_s - sam3_wall_s), 4),
        total_s=round(total_s, 4),
    )
    return items, box, stats_out


def enrich_item_with_graspgen(
    item: DetectedItem,
    depth_m: np.ndarray,
    cal: CameraCalibration,
    graspgen_client: GraspGenRemoteClient,
    *,
    graspgen_max_tilt_deg: float = 22.0,
    graspgen_min_confidence: float = 0.25,
    tall_bottle_max_tilt_deg: float = 4.0,
    tall_bottle_min_confidence: float = 0.35,
    tall_bottle_max_xy_offset_m: float = 0.018,
) -> tuple[DetectedItem, float]:
    """Queries Thor GraspGen lazily for a single `DetectedItem` and attaches ranked LiteGrip candidates.

    For tall standing bottles (``height_m >= 0.125 m``), computes the 3D bottle-cap center
    from the top 2.5 cm of the point cloud and applies a 3-tier verticality-first cascade:
      - Tier 1: ``tilt <= 4.0 deg``, ``conf >= 0.35``, ``xy_dist <= 1.8 cm``
      - Tier 2: ``tilt <= 8.0 deg``, ``conf >= 0.30``, ``xy_dist <= 2.0 cm``
      - Tier 3: ``tilt <= 12.0 deg``, ``conf >= 0.25``, ``xy_dist <= 2.2 cm``
    Within each tier, ``prioritize_vertical_tilt=True`` ensures smaller tilt strictly
    dominates higher confidence, with cap-center proximity and confidence breaking ties.
    """
    if item.mask_bool is None:
        return item, 0.0

    from conveyor_sorting.perception.graspgen_client import (
        backproject_masked_points,
        convert_graspgen_to_litegrip,
    )

    t_base_cam = np.eye(4, dtype=np.float64)
    t_base_cam[:3, :3] = cal.r_base_cam
    t_base_cam[:3, 3] = cal.p_base_cam

    t0 = time.perf_counter()
    try:
        pts_cam = backproject_masked_points(depth_m, item.mask_bool, cal.k_mat, max_points=2048)
        if len(pts_cam) < 24:
            return replace(item, grasp_source="pca_fallback"), time.perf_counter() - t0

        pts_base_all = (pts_cam @ t_base_cam[:3, :3].T) + t_base_cam[:3, 3]
        if item.height_m >= 0.032:
            above = (pts_base_all[:, 2] - item.table_z_m) >= 0.004
            if int(np.count_nonzero(above)) >= 24:
                pts_cam = pts_cam[above]
                pts_base_obj = pts_base_all[above]
            else:
                pts_base_obj = pts_base_all
        else:
            pts_base_obj = pts_base_all

        gg_resp = graspgen_client.predict_from_points(
            pts_cam,
            num_grasps=200,
            topk_num_grasps=200,
            grasp_threshold=float(graspgen_min_confidence),
            filter_collisions=False,
        )
        wall_s = time.perf_counter() - t0

        min_pad_z = item.table_z_m + (TIP_TCP_OFFSET_Z_M - PAD_TCP_OFFSET_Z_M) + 0.0020
        max_pad_z = max(min_pad_z + 0.006, item.table_z_m + item.height_m + 0.004)
        cx, cy = float(item.center_base[0]), float(item.center_base[1])

        if item.height_m >= 0.125:
            # Tall standing bottle: anchor onto top-2.5 cm cap/collar 3D center and apply
            # strict 3-tier verticality-first selection (<=4 deg -> <=8 deg -> <=12 deg).
            top_z_pc = float(np.percentile(pts_base_obj[:, 2], 96))
            cap_pts = pts_base_obj[pts_base_obj[:, 2] >= (top_z_pc - 0.025)]
            if len(cap_pts) >= 12:
                cap_xy = (
                    float(np.median(cap_pts[:, 0])),
                    float(np.median(cap_pts[:, 1])),
                )
            else:
                cap_xy = (cx, cy)

            tiers = (
                (
                    float(tall_bottle_max_tilt_deg),
                    max(float(graspgen_min_confidence), float(tall_bottle_min_confidence)),
                    float(tall_bottle_max_xy_offset_m),
                ),
                (
                    max(8.0, float(tall_bottle_max_tilt_deg)),
                    max(float(graspgen_min_confidence), 0.30),
                    max(0.020, float(tall_bottle_max_xy_offset_m)),
                ),
                (
                    max(12.0, float(tall_bottle_max_tilt_deg)),
                    float(graspgen_min_confidence),
                    max(0.022, float(tall_bottle_max_xy_offset_m)),
                ),
            )
            adapted = []
            for tier_tilt, tier_conf, tier_xy in tiers:
                adapted = convert_graspgen_to_litegrip(
                    gg_resp.grasps_cam,
                    gg_resp.confidences,
                    t_base_cam,
                    convention="pad_tcp",
                    support_z_m=item.table_z_m,
                    min_tip_clearance_m=0.0015,
                    max_tilt_deg=tier_tilt,
                    min_confidence=tier_conf,
                    expected_center_xy=cap_xy,
                    max_xy_offset_m=tier_xy,
                    object_points_ref=pts_base_obj,
                    max_jaw_width_m=0.076,
                    clamp_pad_z_min_m=min_pad_z,
                    clamp_pad_z_max_m=max_pad_z,
                    prioritize_vertical_tilt=True,
                    max_candidates=12,
                )
                if adapted:
                    break
        else:
            adapted = convert_graspgen_to_litegrip(
                gg_resp.grasps_cam,
                gg_resp.confidences,
                t_base_cam,
                convention="pad_tcp",
                support_z_m=item.table_z_m,
                min_tip_clearance_m=0.0015,
                max_tilt_deg=float(graspgen_max_tilt_deg),
                min_confidence=float(graspgen_min_confidence),
                expected_center_xy=(cx, cy),
                max_xy_offset_m=min(0.038, max(0.022, 0.40 * item.width_major_m)),
                object_points_ref=pts_base_obj,
                max_jaw_width_m=0.076,
                clamp_pad_z_min_m=min_pad_z,
                clamp_pad_z_max_m=max_pad_z,
                max_candidates=12,
            )

        if adapted:
            return replace(item, graspgen_candidates=tuple(adapted), grasp_source="graspgen"), wall_s
        return replace(item, graspgen_candidates=(), grasp_source="pca_fallback"), wall_s
    except Exception as exc:  # noqa: BLE001
        return replace(
            item,
            graspgen_candidates=(),
            grasp_source=f"pca_fallback({exc.__class__.__name__})",
        ), time.perf_counter() - t0


def _deduplicate_detected_items(
    items: Sequence[DetectedItem],
    *,
    iou_thresh: float = 0.38,
    containment_thresh: float = 0.65,
) -> list[DetectedItem]:
    """Deduplicates overlapping valid detections from multi-prompt / open-vocab SAM 3 scans.

    When one valid object mask strictly contains a smaller sub-part mask (e.g. full bottle
    vs cap-only mask, ``area_big >= 1.6 * area_small`` and containment ``>= 0.70``), keeps
    the fuller object mask; otherwise keeps the higher-confidence detection.
    """
    if len(items) <= 1:
        return list(items)

    ordered = sorted(items, key=lambda x: (-x.score, -x.area_px))
    kept: list[DetectedItem] = []
    for cand in ordered:
        m_c = cand.mask_bool
        if m_c is None:
            kept.append(cand)
            continue
        area_c = int(np.count_nonzero(m_c))
        if area_c == 0:
            continue

        merged_idx: int | None = None
        replace_existing = False
        for idx, prev in enumerate(kept):
            m_p = prev.mask_bool
            if m_p is None:
                continue
            inter = int(np.count_nonzero(m_c & m_p))
            if inter == 0:
                continue
            area_p = int(np.count_nonzero(m_p))
            union = area_c + area_p - inter
            iou = float(inter) / float(max(1, union))
            cont = float(inter) / float(max(1, min(area_c, area_p)))
            if iou >= iou_thresh or cont >= containment_thresh:
                merged_idx = idx
                # Prefer fuller object mask if cand strictly contains a sub-part mask prev
                if area_c >= 1.6 * area_p and cont >= 0.70:
                    replace_existing = True
                break

        if merged_idx is None:
            kept.append(cand)
        elif replace_existing:
            kept[merged_idx] = cand

    kept.sort(key=lambda x: (-x.score, -x.area_px))
    return kept


_NON_OBJECT_VLM_KEYWORDS: tuple[str, ...] = (
    "qr code",
    "qrcode",
    "barcode",
    "mousepad",
    "mouse pad",
    "robot",
    "mounting plate",
    "base plate",
    "tabletop",
    "background",
)


def classify_items_with_qwen(
    rgb: np.ndarray,
    items: Sequence[DetectedItem],
    boxes: Mapping[str, DetectedBox],
    qwen_client: QwenVLMRemoteClient,
    *,
    box_descriptions: Mapping[str, str] | None = None,
    user_instruction: str | None = None,
    semantic_cache: list[dict[str, Any]] | None = None,
    box_history: dict[str, list[str]] | None = None,
    box_themes_out: dict[str, str] | None = None,
    cache_radius_m: float = 0.045,
    tile_size: int = 224,
    allow_vlm_call: bool = True,
) -> tuple[list[DetectedItem], float, np.ndarray | None]:
    """Classifies segmented items open-vocab via Thor Qwen3.5-9B and assigns target boxes.

    When ``box_descriptions`` and ``user_instruction`` are omitted, Qwen3.5-9B receives
    ONLY physical container geometry (live RGB-D span & rim depth, zero item-type priors)
    and autonomously invents semantic clusters to partition arbitrary tabletop items across
    the available boxes. Self-discovered ``box_themes`` and ``box_history`` are persisted
    so any newly appearing item remains consistent with prior assignments, while already-
    seen XY positions reuse ``semantic_cache`` with ``0.000 s`` VLM overhead.
    """
    if not items:
        return [], 0.0, None

    from conveyor_sorting.perception.qwen_vlm_client import DEFAULT_BOX_DESCRIPTIONS

    custom_descs = {str(k): str(v) for k, v in (box_descriptions or {}).items()}
    active_keys = list(boxes.keys()) if boxes else list(custom_descs.keys() or DEFAULT_BOX_DESCRIPTIONS.keys())
    active_box_descs: dict[str, str] = {}
    for bk in active_keys:
        bks = str(bk)
        if bks in custom_descs:
            active_box_descs[bks] = custom_descs[bks]
        elif bks in boxes:
            bx = boxes[bks]
            sx_cm = float(bx.span_xy_m[0]) * 100.0
            sy_cm = float(bx.span_xy_m[1]) * 100.0
            depth_cm = max(2.0, (float(bx.rim_z_m) - float(bx.center_base[2])) * 100.0)
            active_box_descs[bks] = (
                f"{bks.replace('_', ' ')} physical container "
                f"(measured footprint ~{sx_cm:.0f}x{sy_cm:.0f} cm, wall height ~{depth_cm:.0f} cm; "
                "no predefined item type)"
            )
        else:
            active_box_descs[bks] = DEFAULT_BOX_DESCRIPTIONS.get(
                bks, f"{bks.replace('_', ' ')} physical container (no predefined item type)"
            )

    # 1. Partition into XY-cached items vs uncached items needing VLM inference
    resolved: dict[int, DetectedItem | None] = {}
    uncached_positions: list[int] = []
    uncached_items: list[DetectedItem] = []

    for pos, it in enumerate(items):
        cx, cy = float(it.center_base[0]), float(it.center_base[1])
        hit: dict[str, Any] | None = None
        if semantic_cache:
            best_d = float(cache_radius_m) + 1e-9
            for entry in semantic_cache:
                ex, ey = float(entry["xy"][0]), float(entry["xy"][1])
                d = float(np.hypot(cx - ex, cy - ey))
                if d < best_d:
                    tb = str(entry.get("target_box", ""))
                    if tb == "" or tb in active_box_descs:
                        best_d = d
                        hit = entry
        if hit is not None:
            tb = str(hit.get("target_box", ""))
            if tb:
                resolved[pos] = replace(
                    it,
                    label=str(hit.get("label", it.label)),
                    target_box_key=tb,
                    vlm_category=str(hit.get("category", "")),
                    vlm_confidence=float(hit.get("confidence", 0.0)),
                )
            else:
                # Previously confirmed non-object / background skip
                resolved[pos] = None
        else:
            uncached_positions.append(pos)
            uncached_items.append(it)

    wall_s = 0.0
    som_montage_rgb: np.ndarray | None = None

    # 2. Single Set-of-Mark VLM call for all uncached objects (disabled on verify scans!)
    if uncached_items and allow_vlm_call:
        som_objects = [
            (idx_1b, it.mask_bool, it.centroid_uv)
            for idx_1b, it in enumerate(uncached_items, start=1)
        ]
        object_hints: dict[int, str] = {}
        for idx_1b, it in enumerate(uncached_items, start=1):
            h_cm = float(it.height_m) * 100.0
            w_cm = float(it.width_minor_m) * 100.0
            l_cm = float(it.width_major_m) * 100.0
            if h_cm >= 10.0:
                shape = "tall upright object (e.g. bottle/tube/container)"
            elif h_cm >= 4.0:
                shape = "3D standing/bulky object"
            elif w_cm <= 2.6 and l_cm >= 8.0:
                shape = "slim elongated flat object (e.g. pen/knife/tool)"
            else:
                shape = "low-profile object"
            object_hints[idx_1b] = f"h={h_cm:.1f}cm, size={w_cm:.1f}x{l_cm:.1f}cm ({shape})"

        batch = qwen_client.classify_and_route_batch(
            rgb,
            som_objects,
            active_box_descs,
            user_instruction=user_instruction,
            box_history=box_history,
            object_hints=object_hints,
            tile_size=tile_size,
        )
        wall_s = float(batch.wall_ms) / 1000.0
        som_montage_rgb = batch.som_montage_rgb
        if box_themes_out is not None and batch.box_themes:
            box_themes_out.update(batch.box_themes)

        cats_by_box: dict[str, list[str]] = {}
        for idx_1b, (pos, it) in enumerate(zip(uncached_positions, uncached_items), start=1):
            cls = batch.classifications.get(idx_1b)
            cx, cy = float(it.center_base[0]), float(it.center_base[1])
            if cls is None:
                resolved[pos] = None
                continue
            name_lc = cls.object_name.lower()
            is_non_object = any(kw in name_lc for kw in _NON_OBJECT_VLM_KEYWORDS)
            tb = (
                ""
                if is_non_object
                else (cls.target_box if cls.target_box in active_box_descs else "")
            )
            if semantic_cache is not None:
                semantic_cache.append(
                    {
                        "xy": (cx, cy),
                        "label": cls.object_name,
                        "category": cls.category,
                        "target_box": tb,
                        "confidence": cls.confidence,
                    }
                )
            if tb:
                if cls.category and cls.category not in cats_by_box.setdefault(tb, []):
                    cats_by_box[tb].append(cls.category)
                if box_history is not None:
                    tag = f"{cls.object_name} ({cls.category})" if cls.category else cls.object_name
                    hist_list = box_history.setdefault(tb, [])
                    if tag not in hist_list:
                        hist_list.append(tag)
                resolved[pos] = replace(
                    it,
                    label=cls.object_name,
                    target_box_key=tb,
                    vlm_category=cls.category,
                    vlm_confidence=cls.confidence,
                )
            else:
                resolved[pos] = None

        if box_themes_out is not None:
            for bk, cats in cats_by_box.items():
                if bk not in box_themes_out and cats:
                    box_themes_out[bk] = " / ".join(cats)

    routed: list[DetectedItem] = []
    for pos in range(len(items)):
        cand = resolved.get(pos)
        if cand is not None:
            routed.append(cand)
    return routed, wall_s, som_montage_rgb


def detect_items_and_boxes_rgbd_with_stats(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    cal: CameraCalibration,
    *,
    sam3_client: SAM3RemoteClient | None,
    box_prompts_by_key: Mapping[str, Sequence[str]],
    item_prompt_to_box: Mapping[str, str],
    require_sam3: bool = True,
    safety: LiteArmSafetyAndIk | None = None,
    q_arm: Sequence[float] | None = None,
    gripper_norm: float = 1.0,
    nominal_table_z_m: float = 0.115,
    fixed_table_z_m: float | None = None,
    roi_base_xy: tuple[float, float, float, float] = (-0.48, 0.12, 0.06, 0.58),
    min_item_height_m: float = -0.005,
    max_item_height_m: float = 0.22,
    graspgen_client: GraspGenRemoteClient | None = None,
    graspgen_max_tilt_deg: float = 22.0,
    graspgen_min_confidence: float = 0.25,
) -> tuple[list[DetectedItem], dict[str, DetectedBox], PerceptionStats]:
    """Multi-box semantic sorting perception: detects named drop boxes and routes items."""
    t_total0 = time.perf_counter()
    h, w = depth_m.shape
    robot_mask = None
    if safety is not None and q_arm is not None:
        robot_mask = safety.build_robot_mask(
            q_arm, gripper_norm, cal.k_mat, cal.base_to_pixel, w, h, radius_pad_m=0.024
        )

    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    valid = np.isfinite(depth_m) & (depth_m >= 0.20) & (depth_m <= 1.25)
    if robot_mask is not None:
        valid &= ~robot_mask

    pts = np.zeros((h, w, 3), dtype=np.float64)
    pts[valid] = cal.pixel_depth_to_base(u_grid[valid], v_grid[valid], depth_m[valid])

    x_lo, x_hi, y_lo, y_hi = roi_base_xy
    # Exclude robot arm base mounting plate region (x > 0.02 m, y < 0.14 m) from workspace ROI
    in_roi = (
        valid
        & (pts[..., 0] >= x_lo)
        & (pts[..., 0] <= x_hi)
        & (pts[..., 1] >= y_lo)
        & (pts[..., 1] <= y_hi)
        & ~((pts[..., 0] > 0.02) & (pts[..., 1] < 0.14))
    )
    if int(np.count_nonzero(in_roi)) < 500:
        dt = time.perf_counter() - t_total0
        return [], {}, PerceptionStats(backend="local_rgbd", rgbd_localize_s=dt, total_s=dt)

    z_table = (
        float(fixed_table_z_m)
        if fixed_table_z_m is not None
        else _estimate_workspace_table_z(pts[in_roi], nominal_table_z_m)
    )
    height_map = pts[..., 2] - z_table

    # Build flat prompt list & reverse lookup tables
    prompt_to_box_key: dict[str, str] = {}
    all_prompts: list[str] = []
    for p_str in item_prompt_to_box:
        ps = p_str.strip()
        if ps and ps not in all_prompts:
            all_prompts.append(ps)
    for bkey, bprompts in box_prompts_by_key.items():
        for bp in bprompts:
            bps = bp.strip()
            if bps:
                prompt_to_box_key[bps.lower()] = str(bkey)
                if bps not in all_prompts:
                    all_prompts.append(bps)

    item_route_lc = {k.strip().lower(): v for k, v in item_prompt_to_box.items()}
    sam3_box_masks: dict[str, list[tuple[np.ndarray, float]]] = {k: [] for k in box_prompts_by_key}
    sam3_item_masks: list[tuple[np.ndarray, str, str, float]] = []
    sam3_wall_s = 0.0
    sam3_server_timing_ms: dict[str, float] = {}
    sam3_raw_count = 0
    sam3_error = ""
    backend = "sam3"

    if sam3_client is None:
        raise RuntimeError("Multi-box semantic sorting requires a Thor SAM 3 client.")

    open_vocab_mode = any(v == "" for v in item_route_lc.values())
    roi_ys, roi_xs = np.where(in_roi)
    roi_crop_xyxy = [
        max(0, int(roi_xs.min()) - 16),
        max(0, int(roi_ys.min()) - 16),
        min(w, int(roi_xs.max()) + 16),
        min(h, int(roi_ys.max()) + 16),
    ]
    t_s0 = time.perf_counter()
    try:
        if open_vocab_mode:
            # Server-side grouped within-concept NMS: deduplicates overlapping masks across
            # open-vocab item prompts on Thor BEFORE PNG encoding while isolating box groups
            # so generic "object" never suppresses white_box / brown_box masks.
            concept_prompts: dict[str, list[str]] = {
                "item": [p.strip() for p in item_prompt_to_box if p.strip()],
            }
            for bkey, bprompts in box_prompts_by_key.items():
                bp_clean = [bp.strip() for bp in bprompts if bp.strip()]
                if bp_clean:
                    concept_prompts[f"box:{bkey}"] = bp_clean
            resp = sam3_client.segment(
                rgb,
                concept_prompts=concept_prompts,
                score_threshold=0.25,
                deduplicate_iou=0.45,
                dedup_within_concept=True,
                min_area_px=200,
                crop_xyxy=roi_crop_xyxy,
                return_masks=True,
            )
        else:
            resp = sam3_client.segment(
                rgb,
                prompts=all_prompts,
                score_threshold=0.25,
                deduplicate_iou=0.45,
                min_area_px=200,
                crop_xyxy=roi_crop_xyxy,
                return_masks=True,
            )
        sam3_wall_s = time.perf_counter() - t_s0
        sam3_server_timing_ms = dict(resp.timing_ms)
        sam3_raw_count = len(resp.detections)
        for det in resp.detections:
            if det.mask is None:
                continue
            m = det.mask.copy()
            if robot_mask is not None:
                m &= ~robot_mask
            plc = det.prompt.strip().lower()
            if plc in prompt_to_box_key:
                sam3_box_masks[prompt_to_box_key[plc]].append((m, float(det.score)))
            elif plc in item_route_lc:
                sam3_item_masks.append((m, det.prompt, item_route_lc[plc], float(det.score)))
    except Exception as exc:  # noqa: BLE001
        sam3_wall_s = time.perf_counter() - t_s0
        sam3_error = str(exc)
        if require_sam3:
            raise RuntimeError(f"SAM 3 segmentation failed (--require-sam3): {exc}") from exc
        backend = "local_rgbd_fallback"

    # 1. Localize every requested named drop box (supports ~5.5cm trays up to ~45cm storage boxes).
    #    Rank all box candidates globally by score and enforce cross-box uniqueness so one physical
    #    box can never be assigned to two different box keys (e.g. white_box hijacking brown_box).
    boxes: dict[str, DetectedBox] = {}
    assigned_box_masks: list[np.ndarray] = []
    ranked_box_cands: list[tuple[float, str, np.ndarray]] = []
    for bkey, cand_list in sam3_box_masks.items():
        for bmask, bscore in cand_list:
            ranked_box_cands.append((float(bscore), str(bkey), bmask))
    ranked_box_cands.sort(key=lambda x: -x[0])

    for bscore, bkey, bmask in ranked_box_cands:
        if bkey in boxes:
            continue
        bm_full = bmask & in_roi
        n_full = int(np.count_nonzero(bm_full))
        if n_full < 2000:
            continue
        # Reject if this physical box was already claimed by another higher-confidence box key
        dup_box = False
        for prev_mask in assigned_box_masks:
            inter = int(np.count_nonzero(bm_full & prev_mask))
            union = int(np.count_nonzero(bm_full | prev_mask))
            if union > 0 and (inter / union) > 0.40:
                dup_box = True
                break
        if dup_box:
            continue
        f_pts = pts[bm_full]
        fx_span = float(np.percentile(f_pts[:, 0], 95) - np.percentile(f_pts[:, 0], 5))
        fy_span = float(np.percentile(f_pts[:, 1], 95) - np.percentile(f_pts[:, 1], 5))
        # Reject huge flat tabletops/mats (> 0.46 m) or tiny noise (< 0.09 m)
        if min(fx_span, fy_span) < 0.09 or max(fx_span, fy_span) > 0.46:
            continue
        bm = bm_full & (height_map >= 0.032) & (height_map <= 0.25)
        n_elev = int(np.count_nonzero(bm))
        # Real 3D raised box has substantial wall pixels (unlike a flat mat overlapping a cup)
        if n_elev < 1500 or (n_elev / max(1, n_full)) < 0.15:
            continue
        b_pts = pts[bm]
        sx = float(np.percentile(b_pts[:, 0], 95) - np.percentile(b_pts[:, 0], 5))
        sy = float(np.percentile(b_pts[:, 1], 95) - np.percentile(b_pts[:, 1], 5))
        if min(sx, sy) < 0.09 or max(sx, sy) > 0.46:
            continue
        rim_z = float(np.percentile(b_pts[:, 2], 92))
        if (rim_z - z_table) < 0.040:
            continue
        x_mid = 0.5 * (float(np.percentile(f_pts[:, 0], 5)) + float(np.percentile(f_pts[:, 0], 95)))
        y_mid = 0.5 * (float(np.percentile(f_pts[:, 1], 5)) + float(np.percentile(f_pts[:, 1], 95)))
        if any(float(np.hypot(x_mid - b.center_base[0], y_mid - b.center_base[1])) < 0.08 for b in boxes.values()):
            continue
        uv_c = cal.base_to_pixel(np.array([x_mid, y_mid, z_table]))
        boxes[bkey] = DetectedBox(
            center_base=np.array([x_mid, y_mid, z_table], dtype=np.float64),
            rim_z_m=rim_z,
            span_xy_m=(fx_span, fy_span),
            centroid_uv=(float(uv_c[0]), float(uv_c[1])),
            score=bscore,
            label=bkey,
        )
        assigned_box_masks.append(bm_full)

    # 2. Measure every SAM 3 item mask (including slim/transparent pens via ray-plane PCA!)
    graspgen_wall_s = 0.0
    t_base_cam = np.eye(4, dtype=np.float64)
    t_base_cam[:3, :3] = cal.r_base_cam
    t_base_cam[:3, 3] = cal.p_base_cam
    items: list[DetectedItem] = []
    for imask, ilabel, target_bkey, iscore in sam3_item_masks:
        m_valid = imask & in_roi
        area_raw = int(np.count_nonzero(m_valid))
        if area_raw < 200 or area_raw > 40000:
            continue
        # Reject masks truncated against the outer camera image frame (e.g. clipped desk
        # grommets, tripod legs, or fixtures outside the mousepad workspace).
        border_px = (
            int(np.count_nonzero(m_valid[:4, :]))
            + int(np.count_nonzero(m_valid[-4:, :]))
            + int(np.count_nonzero(m_valid[:, :4]))
            + int(np.count_nonzero(m_valid[:, -4:]))
        )
        if border_px >= 8:
            continue
        i_pts_all = pts[m_valid]
        i_h_all = i_pts_all[:, 2] - z_table
        h95 = float(np.percentile(i_h_all, 95))
        h50 = float(np.median(i_h_all))
        # Reject objects sitting off the raised platform (e.g. on the lower green desk, h95 < -5 mm)
        if h95 < min_item_height_m or h95 > max_item_height_m:
            continue
        # For very slim / transparent pens where depth reads nearly flush with the mat,
        # require high SAM 3 confidence (>= 0.45) and use nominal 1.0 cm barrel thickness.
        if h95 < 0.008 and iscore < 0.45:
            continue
        eff_h = max(0.010, h95)

        # For thin items (e.g. pen/marker eff_h < 3.2 cm), use full SAM 3 mask ray-projected onto
        # z_table + 0.5*eff_h so PCA width/yaw is super clean and unaffected by D405 edge noise.
        if eff_h < 0.032:
            ys, xs = np.where(m_valid)
            stride = max(1, len(xs) // 800)
            xs_s = xs[::stride].astype(np.float64)
            ys_s = ys[::stride].astype(np.float64)
            z_plane = z_table + 0.50 * eff_h
            xy_pts = np.array(
                [cal.ray_plane_to_base(float(u), float(v), z_plane)[:2] for u, v in zip(xs_s, ys_s)],
                dtype=np.float64,
            )
            cx = float(np.median(xy_pts[:, 0]))
            cy = float(np.median(xy_pts[:, 1]))
            u_c, v_c = float(np.mean(xs)), float(np.mean(ys))
            area = area_raw
            # Always reference the true cardboard tabletop plane z_table (never pixels inside
            # an opaque marker mask, whose 15th percentile sits ~10 mm up on the barrel!).
            local_z_tbl = z_table
        else:
            m_elev = m_valid & (height_map >= 0.008) & (height_map <= max_item_height_m)
            area = int(np.count_nonzero(m_elev))
            if area < 250:
                continue
            i_pts = pts[m_elev]
            i_h = i_pts[:, 2] - z_table
            top_pts = i_pts[i_h >= 0.45 * eff_h]
            if len(top_pts) < 40:
                top_pts = i_pts
            xy_pts = top_pts[:, :2]
            cx_d = float(np.median(xy_pts[:, 0]))
            cy_d = float(np.median(xy_pts[:, 1]))
            ys, xs = np.where(m_elev)
            u_c, v_c = float(np.mean(xs)), float(np.mean(ys))
            ray_pt = cal.ray_plane_to_base(u_c, v_c, z_table + 0.65 * eff_h)
            cx = 0.55 * float(ray_pt[0]) + 0.45 * cx_d
            cy = 0.55 * float(ray_pt[1]) + 0.45 * cy_d
            local_z_tbl = z_table

        # Exclude robot mounting base area and items already sitting inside ANY detected drop box
        if cx > 0.02 and cy < 0.14:
            continue
        inside_any_box = False
        for bx_obj in boxes.values():
            bx, by = float(bx_obj.center_base[0]), float(bx_obj.center_base[1])
            if abs(cx - bx) < 0.52 * bx_obj.span_xy_m[0] and abs(cy - by) < 0.52 * bx_obj.span_xy_m[1]:
                inside_any_box = True
                break
        if inside_any_box:
            continue

        mean_xy = np.mean(xy_pts, axis=0)
        _, _, vt = np.linalg.svd(xy_pts - mean_xy, full_matrices=False)
        proj = (xy_pts - mean_xy) @ vt.T
        span0 = float(np.percentile(proj[:, 0], 96) - np.percentile(proj[:, 0], 4))
        span1 = float(np.percentile(proj[:, 1], 96) - np.percentile(proj[:, 1], 4))
        minor_w = min(span0, span1)
        major_w = max(span0, span1)
        if minor_w < 0.005 or minor_w > 0.088 or major_w > 0.22:
            continue
        minor_axis = vt[1] if span0 >= span1 else vt[0]
        jaw_yaw = float(np.arctan2(minor_axis[1], minor_axis[0]))

        det_item = DetectedItem(
            center_base=np.array([cx, cy, local_z_tbl], dtype=np.float64),
            table_z_m=local_z_tbl,
            top_z_m=local_z_tbl + eff_h,
            height_m=eff_h,
            width_minor_m=minor_w,
            width_major_m=major_w,
            grasp_yaw_rad=jaw_yaw,
            centroid_uv=(u_c, v_c),
            area_px=area,
            label=ilabel,
            score=iscore,
            target_box_key=target_bkey,
            mask_bool=m_valid.copy(),
        )
        items.append(det_item)

    items = _deduplicate_detected_items(items)
    if graspgen_client is not None:
        enriched: list[DetectedItem] = []
        for det_item in items:
            det_item, gg_dt = enrich_item_with_graspgen(
                det_item,
                depth_m,
                cal,
                graspgen_client,
                graspgen_max_tilt_deg=graspgen_max_tilt_deg,
                graspgen_min_confidence=graspgen_min_confidence,
            )
            graspgen_wall_s += gg_dt
            enriched.append(det_item)
        items = enriched

    items.sort(key=lambda x: (-x.score, -x.area_px))
    total_s = time.perf_counter() - t_total0
    stats_out = PerceptionStats(
        backend=backend,
        sam3_wall_s=round(sam3_wall_s, 4),
        sam3_server_timing_ms=sam3_server_timing_ms,
        sam3_detections_raw=sam3_raw_count,
        sam3_error=sam3_error,
        graspgen_wall_s=round(graspgen_wall_s, 4),
        rgbd_localize_s=round(max(0.0, total_s - sam3_wall_s - graspgen_wall_s), 4),
        total_s=round(total_s, 4),
    )
    return items, boxes, stats_out


def detect_items_and_box_rgbd(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    cal: CameraCalibration,
    *,
    sam3_client: SAM3RemoteClient | None = None,
    item_prompts: Sequence[str] = ("orange cup", "cup", "bottle", "snack", "small object"),
    box_prompts: Sequence[str] = ("cardboard box", "open box"),
    safety: LiteArmSafetyAndIk | None = None,
    q_arm: Sequence[float] | None = None,
    gripper_norm: float = 1.0,
    nominal_table_z_m: float = 0.115,
    fixed_table_z_m: float | None = None,
    roi_base_xy: tuple[float, float, float, float] = (-0.45, 0.10, 0.08, 0.55),
    min_item_height_m: float = 0.015,
    max_item_height_m: float = 0.145,
) -> tuple[list[DetectedItem], DetectedBox | None]:
    """Backwards-compatible wrapper returning `(items, box)`."""
    items, box, _ = detect_items_and_box_rgbd_with_stats(
        rgb,
        depth_m,
        cal,
        sam3_client=sam3_client,
        item_prompts=item_prompts,
        box_prompts=box_prompts,
        safety=safety,
        q_arm=q_arm,
        gripper_norm=gripper_norm,
        nominal_table_z_m=nominal_table_z_m,
        fixed_table_z_m=fixed_table_z_m,
        roi_base_xy=roi_base_xy,
        min_item_height_m=min_item_height_m,
        max_item_height_m=max_item_height_m,
    )
    return items, box


class PickPlaceBoxController:
    """Plans and executes top-down RGB-D pick-and-place into a detected box."""

    def __init__(
        self,
        *,
        config_dir: str | Any = D405_CONFIG_DIR,
        skip_safety_setup: bool = True,
        nominal_table_z_m: float = 0.115,
        table_z_m: float = -0.02,
        gravity_sag_z_m: float = 0.0,
        motion_time_scale: float = 1.0,
        dt_s: float = CONTROL_PERIOD_S,
        max_joint_speed_rad_s: float = 0.65,
        sam3_url: str | None = None,
        qwen_url: str | None = None,
        graspgen_url: str | None = None,
        box_xy_override: tuple[float, float] | None = None,
        box_rim_z_override: float | None = None,
    ) -> None:
        self.cal: CalibrationBundle = load_calibration_bundle(
            config_dir, skip_safety_setup=skip_safety_setup
        )
        self.skip_safety_setup = bool(skip_safety_setup)
        self.nominal_table_z_m = float(nominal_table_z_m)
        self.gravity_sag_z_m = max(0.0, float(gravity_sag_z_m))
        self.motion_time_scale = float(np.clip(motion_time_scale, 0.25, 2.0))
        self.dt_s = float(dt_s)
        self.max_joint_speed_rad_s = float(max_joint_speed_rad_s)
        self.box_xy_override = box_xy_override
        self.box_rim_z_override = box_rim_z_override
        self.safety = LiteArmSafetyAndIk(
            mount_plane=self.cal.mount_plane,
            table_z_m=float(table_z_m),
            pad_tcp_offset_z_m=PAD_TCP_OFFSET_Z_M,
            tip_tcp_offset_z_m=TIP_TCP_OFFSET_Z_M,
        )
        self.sam3_client = None
        if sam3_url:
            from conveyor_sorting.perception.sam3_client import SAM3RemoteClient

            self.sam3_client = SAM3RemoteClient(sam3_url, encode_fmt="jpeg", timeout_s=15.0)
        self.qwen_client = None
        if qwen_url:
            from conveyor_sorting.perception.qwen_vlm_client import QwenVLMRemoteClient

            self.qwen_client = QwenVLMRemoteClient(qwen_url, timeout_s=90.0)
        self.graspgen_client = None
        if graspgen_url:
            from conveyor_sorting.perception.graspgen_client import GraspGenRemoteClient

            self.graspgen_client = GraspGenRemoteClient(graspgen_url, timeout_s=20.0)
        self._last_meas: Mapping[str, Any] = {}
        self._last_q_cmd: np.ndarray | None = None
        self._frame_cb: Any = None
        self._step_counter = 0
        self._frame_stride = 5  # capture video frame at 10 Hz during 50 Hz arm loop

    def _read_q_arm(self, meas: Mapping[str, Any]) -> np.ndarray:
        return np.array([float(meas[JOINT_POSITION_KEYS[j]]) for j in ARM_JOINTS], dtype=np.float64)

    def _read_gripper(self, meas: Mapping[str, Any]) -> float:
        return float(meas[JOINT_POSITION_KEYS[GRIPPER_JOINT]])

    def _cmd_dict(self, q_arm: Sequence[float], grip_norm: float) -> dict[str, np.ndarray]:
        cmd = {GOAL_POSITION_KEYS[j]: np.float32(q_arm[i]) for i, j in enumerate(ARM_JOINTS)}
        cmd[GOAL_POSITION_KEYS[GRIPPER_JOINT]] = np.float32(np.clip(grip_norm, 0.0, 1.0))
        return cmd

    def _move_joint_segment(
        self,
        dl: Any,
        q_target: np.ndarray,
        grip_start: float,
        grip_end: float,
        min_dur_s: float,
        *,
        label: str = "",
        max_joint_speed_rad_s: float | None = None,
    ) -> Mapping[str, Any]:
        q_start = (
            self._last_q_cmd.copy()
            if self._last_q_cmd is not None
            else self._read_q_arm(self._last_meas)
        )
        speed = float(self.max_joint_speed_rad_s if max_joint_speed_rad_s is None else max_joint_speed_rad_s)
        max_delta = float(np.max(np.abs(q_target - q_start)))
        dur_s = max(float(min_dur_s), max_delta / speed)
        n_steps = max(2, int(round(dur_s / self.dt_s)))
        meas = self._last_meas
        for k in range(1, n_steps + 1):
            u = _smoothstep_cos(k / n_steps)
            q_cmd = (1.0 - u) * q_start + u * q_target
            g_cmd = (1.0 - u) * grip_start + u * grip_end
            meas = dl.step(self._cmd_dict(q_cmd, g_cmd))
            self._last_meas = meas
            self._last_q_cmd = q_cmd.copy()
            self._step_counter += 1
            if self._frame_cb is not None and (self._step_counter % self._frame_stride == 0):
                self._frame_cb(meas, label)
        return meas

    def _hold(
        self, dl: Any, q_arm: np.ndarray, grip_norm: float, dur_s: float, *, label: str = ""
    ) -> Mapping[str, Any]:
        n_steps = max(1, int(round(dur_s / self.dt_s)))
        cmd = self._cmd_dict(q_arm, grip_norm)
        meas = self._last_meas
        for _ in range(n_steps):
            meas = dl.step(cmd)
            self._last_meas = meas
            self._last_q_cmd = np.asarray(q_arm, dtype=np.float64).copy()
            self._step_counter += 1
            if self._frame_cb is not None and (self._step_counter % self._frame_stride == 0):
                self._frame_cb(meas, label)
        return meas

    def _check_platform_clearance(
        self,
        q_a: np.ndarray,
        q_b: np.ndarray,
        platform_z_m: float,
        *,
        steps: int = 16,
        min_clearance_m: float = 0.004,
    ) -> str | None:
        """Verifies fingertip stays above the raised cardboard platform whenever extended over it."""
        for alpha in np.linspace(0.0, 1.0, max(2, steps)):
            q = (1.0 - alpha) * q_a + alpha * q_b
            t_ee = self.safety.fk_flange(q)
            p_tip = t_ee[:3, 3] + t_ee[:3, :3] @ np.array([0.0, 0.0, TIP_TCP_OFFSET_Z_M])
            r_xy = float(np.hypot(p_tip[0], p_tip[1]))
            if r_xy >= 0.14 and float(p_tip[1]) >= 0.08:
                if float(p_tip[2]) < float(platform_z_m) + float(min_clearance_m):
                    return (
                        f"tip_z={p_tip[2]:.4f}m < platform+{min_clearance_m*1000:.1f}mm "
                        f"({platform_z_m + min_clearance_m:.4f}m) at xy=({p_tip[0]:.3f},{p_tip[1]:.3f})"
                    )
        return None

    def _solve_topdown_reach(
        self,
        pos: np.ndarray,
        *,
        preferred_yaw_rad: float,
        q_seed: np.ndarray | None = None,
        tilt_candidates_deg: Sequence[float] = (0.0, 12.0, 22.0),
        symmetric_yaw: bool = False,
    ) -> np.ndarray:
        j1_aim = float(np.arctan2(-pos[0], max(0.05, pos[1])))
        seeds: list[np.ndarray] = []
        if q_seed is not None:
            seeds.append(np.asarray(q_seed, dtype=np.float64))
        for j2_s, j4_s, j6_s in [
            (0.0, -1.65, -1.40),
            (-0.2, -1.60, -0.50),
            (0.25, -1.25, -0.80),
            (0.35, -1.10, -0.45),
        ]:
            seeds.append(np.array([j1_aim, j2_s, 0.0, j4_s, 0.0, j6_s, 0.0], dtype=np.float64))

        q_ref = np.asarray(q_seed, dtype=np.float64) if q_seed is not None else seeds[0]
        for tilt_deg in tilt_candidates_deg:
            if symmetric_yaw:
                yaw_opts = [
                    preferred_yaw_rad,
                    preferred_yaw_rad + 0.5 * np.pi,
                    preferred_yaw_rad + 0.25 * np.pi,
                    preferred_yaw_rad - 0.25 * np.pi,
                ]
            else:
                # Non-round object (e.g. rectangular box): NEVER rotate 90 deg onto long edge!
                yaw_opts = [preferred_yaw_rad, preferred_yaw_rad + np.pi]

            best_q: np.ndarray | None = None
            best_cost = float("inf")
            for yaw in yaw_opts:
                rot = _make_tilted_down_rot(
                    (float(pos[0]), float(pos[1])),
                    tilt_rad=np.deg2rad(tilt_deg),
                    jaw_yaw_rad=float(yaw),
                )
                for sd in seeds:
                    try:
                        q = self.safety.solve_se3_ik(
                            pos,
                            rot,
                            q_seed=sd,
                            q_posture=q_ref,
                            site="pad_tcp",
                            max_iters=70,
                            only_given_seed=True,
                        )
                        # Prefer minimal joint travel from q_ref and comfortable wrist margins
                        margin_pen = float(np.sum(np.maximum(0.0, 0.25 - np.minimum(q - self.safety.q_min, self.safety.q_max - q))))
                        cost = float(np.linalg.norm(q - q_ref)) + 3.0 * margin_pen + 0.25 * abs(float(q[4]))
                        if cost < best_cost:
                            best_cost = cost
                            best_q = q
                        # Early exit on clean low-travel solution (avoids redundant IK solves)
                        if margin_pen == 0.0 and cost < 1.8:
                            break
                    except ValueError:
                        continue
                if best_q is not None and best_cost < 1.8:
                    break
            if best_q is not None:
                return best_q
        raise RuntimeError(f"No valid top-down IK found for target {np.round(pos, 4).tolist()}")

    def _solve_graspgen_pick_waypoints(
        self,
        item: DetectedItem,
        box: DetectedBox,
        *,
        q_unfold: np.ndarray,
        z_tbl_cmd: float,
        z_lift_base: float,
        sag_z: float,
        pre_retreat_m: float = 0.095,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float] | None:
        """Tries GraspGen 6-DoF SE(3) candidates against LiteArmSafetyAndIk + box-rim clearance."""
        if not item.graspgen_candidates:
            return None

        min_pad_z = z_tbl_cmd + (TIP_TCP_OFFSET_Z_M - PAD_TCP_OFFSET_Z_M) + 0.0020
        for cand in item.graspgen_candidates:
            p_pick = np.asarray(cand.pad_pos_ref, dtype=np.float64).copy()
            p_pick[2] = max(min_pad_z, float(p_pick[2]) + float(sag_z))
            if item.height_m >= 0.125:
                # On tall standing bottles (where overhead D405 only sees the top cap/shoulder),
                # seat the 31.6 mm LiteGrip pads at least 2.2 cm below cap top for full collar
                # engagement and comfortable box-rim clearance during transit.
                p_pick[2] = min(p_pick[2], float(item.top_z_m) - 0.022 + float(sag_z))
            # Scale lift height dynamically to the ACTUAL GraspGen grasp height so hanging
            # bottom of tall objects ALWAYS clears the drop box rim safely.
            actual_hang = max(0.03, float(p_pick[2]) - z_tbl_cmd)
            z_lift_eff = max(
                float(z_lift_base),
                float(box.rim_z_m) + actual_hang + 0.045 + float(sag_z),
            )
            approach = np.asarray(cand.approach_vec_ref, dtype=np.float64)
            p_pre = p_pick - float(pre_retreat_m) * approach
            p_pre[2] = max(float(p_pre[2]), p_pick[2] + 0.075, float(item.top_z_m) + 0.045 + sag_z)

            best_sol = None
            best_cost = float("inf")
            for rot_pad in (cand.rot_ref_0, cand.rot_ref_1):
                try:
                    q_pre = self.safety.solve_se3_ik(
                        p_pre, rot_pad, q_seed=q_unfold, q_posture=q_unfold, site="pad_tcp", max_iters=80
                    )
                    q_pick = self.safety.solve_se3_ik(
                        p_pick, rot_pad, q_seed=q_pre, q_posture=q_pre, site="pad_tcp", max_iters=80
                    )
                    if self.safety.check_path_safe(q_pre, q_pick, steps=16, gripper_norm=1.0) is not None:
                        continue
                    r_pre = self.safety.fk_pad_tcp(q_pre)[:3, :3]
                    yaw_locked = float(np.arctan2(r_pre[1, 1], r_pre[0, 1]))
                    q_lift = self._solve_topdown_reach(
                        np.array([p_pick[0], p_pick[1], z_lift_eff]),
                        preferred_yaw_rad=yaw_locked,
                        q_seed=q_pick,
                        tilt_candidates_deg=(12.0, 20.0, 30.0, 0.0),
                        symmetric_yaw=True,
                    )
                    if self.safety.check_path_safe(q_pick, q_lift, steps=16, gripper_norm=0.2) is not None:
                        continue
                    cost = float(np.linalg.norm(q_pre - q_unfold)) + float(np.linalg.norm(q_pick - q_pre))
                    if cost < best_cost:
                        best_cost = cost
                        best_sol = (q_pre, q_pick, q_lift, yaw_locked, float(cand.confidence), actual_hang)
                except (ValueError, RuntimeError):
                    continue
            if best_sol is not None:
                return best_sol
        return None

    def plan_pick_and_place(
        self,
        item: DetectedItem,
        box: DetectedBox,
        *,
        q_start: np.ndarray,
        q_return: np.ndarray | None = None,
        skip_unfold_if_safe: bool = True,
        end_at_unfold: bool = False,
        placed_drop_xy: Sequence[tuple[float, float]] = (),
        placed_drops: Sequence[PlacedBoxDrop] = (),
        reserve_strip_for_thin: bool = False,
        placed_max_top_z_m: float = 0.0,
    ) -> PickPlacePlan:
        """Plans collision-checked joint waypoints from `q_start` -> pick -> drop -> `q_return`.

        With `end_at_unfold`, finish at the elevated retract waypoint for the next pick.
        Otherwise, omitting `q_return` returns to `q_start` (single-shot mode).
        In `--loop` mode, pass `q_return=OBSERVE_POSE_Q` so the arm retracts directly to a
        high, camera-clear observation pose between items instead of folding all the way
        back to `q_start`.
        """
        if end_at_unfold and q_return is not None:
            raise ValueError("Choose either end_at_unfold or q_return")
        q_s_raw = np.asarray(q_start, dtype=np.float64)
        # Tolerate small (< 0.06 rad) gravity sag against folded rest hard-stops when arm was disabled
        q_s_clamped = np.clip(q_s_raw, self.safety.q_min + 1.5e-3, self.safety.q_max - 1.5e-3)
        if float(np.max(np.abs(q_s_clamped - q_s_raw))) <= 0.06:
            q_s = q_s_clamped
        else:
            q_s = q_s_raw
        q_post = (
            q_s.copy()
            if q_return is None
            else np.clip(
                np.asarray(q_return, dtype=np.float64),
                self.safety.q_min + 1.5e-3,
                self.safety.q_max - 1.5e-3,
            )
        )

        ix, iy = float(item.center_base[0]), float(item.center_base[1])
        z_tbl = float(item.table_z_m)
        sag_z = float(self.gravity_sag_z_m)
        z_tbl_cmd = z_tbl + sag_z
        is_thin = item.height_m < 0.032
        is_elongated = is_slender_thin_item(item)
        is_tall = item.height_m >= 0.125
        if is_thin:
            # All flat pens/markers (< 3.2 cm): unified ~2.0 mm physical tip clearance above surface
            # after compensating static downward gravity sag (`z_tbl_cmd = z_tbl + sag_z`).
            z_pick = z_tbl_cmd + (TIP_TCP_OFFSET_Z_M - PAD_TCP_OFFSET_Z_M) + 0.0020
            z_pre = max(z_pick + 0.095, item.top_z_m + 0.075 + sag_z)
        elif is_tall:
            # Tall bottles (~13-21 cm): grasp slightly above midpoint (55% height) so the hanging
            # bottom clears the box rim comfortably without exceeding LiteArm vertical reach.
            z_pick = (
                float(np.clip(z_tbl + 0.55 * item.height_m, z_tbl + 0.065, item.top_z_m - 0.035))
                + sag_z
            )
            z_pre = max(z_pick + 0.105, item.top_z_m + 0.045 + sag_z)
        else:
            # Descend to ~40% of object height so full rubber pads engage the body cleanly
            # while fingertips (15.8 mm below pad center) ALWAYS stay >= 6 mm above the surface.
            z_pick_min = z_tbl + 0.022
            z_pick_max = max(z_pick_min, item.top_z_m - 0.018)
            z_pick = float(np.clip(z_tbl + 0.40 * item.height_m, z_pick_min, z_pick_max)) + sag_z
            z_pre = max(z_pick + 0.110, item.top_z_m + 0.055 + sag_z)
        hang_below_pad = max(0.03, z_pick - z_tbl_cmd)
        # Clear box rim with generous headroom for the hanging bottom of the grasped object
        z_lift = max(float(box.rim_z_m) + hang_below_pad + 0.045, item.top_z_m + 0.090) + sag_z

        bx, by = float(box.center_base[0]), float(box.center_base[1])
        # Keep bottom of grasped item well clear of both the box rim and any already-placed tall item
        effective_box_clear_z = max(float(box.rim_z_m), float(placed_max_top_z_m))
        z_above_box = (
            max(effective_box_clear_z + max(0.095, hang_below_pad + 0.045), z_tbl + 0.190) + sag_z
        )
        drop_rim_pad = 0.035 if is_elongated else (0.030 if is_thin else 0.015)
        z_drop = (
            max(float(box.rim_z_m) + drop_rim_pad, z_tbl + hang_below_pad + 0.025)
            + sag_z
        )

        is_round = (item.width_major_m / max(1e-3, item.width_minor_m)) < 1.30
        if is_thin:
            # Close firmly onto thin barrel (~8-20 mm); compliant MIT 3.5 mm lead caps clamping force
            grip_norm_closed = 0.0
        else:
            # Target pinch width ~26 mm narrower than perceived upper width so compliant MIT
            # lead stays saturated for firm holding force even on smooth tapered objects.
            grip_norm_closed = float(np.clip((item.width_minor_m - 0.026) / 0.080, 0.08, 0.65))

        j1_aim = float(np.clip(np.arctan2(-ix, max(0.05, iy)), self.safety.q_min[0], self.safety.q_max[0]))
        # High elbow-up unfold waypoint above base so arm rises cleanly before moving over platform
        q_unfold = np.clip(
            np.array([j1_aim, -0.75, 0.0, -1.95, 0.0, -0.70, 0.0], dtype=np.float64),
            self.safety.q_min,
            self.safety.q_max,
        )

        if end_at_unfold:
            # Retract the shoulder and elbow slightly further to clear the overhead
            # camera while retaining an elevated starting pose for the next pre-pick.
            q_post = q_unfold.copy()
            q_post[[1, 3]] = [-1.20, -2.35]

        pre_tilts = (0.0, 10.0, 20.0, 30.0) if is_tall else (0.0, 10.0, 20.0)
        gg_sol = self._solve_graspgen_pick_waypoints(
            item,
            box,
            q_unfold=q_unfold,
            z_tbl_cmd=z_tbl_cmd,
            z_lift_base=z_lift,
            sag_z=sag_z,
        )
        if gg_sol is not None:
            q_pre, q_pick, q_lift, yaw_locked, plan_grasp_conf, actual_hang = gg_sol
            plan_grasp_source = "graspgen"
            # GraspGen targets local 6-DoF pinch features (thin bracket walls, hollow ribs,
            # bottle caps/necks) that are often much narrower than whole-object width_minor_m.
            # Command full close (0.0) and rely on LiteGrip's 3.5 mm compliant MIT lead cap
            # to stop cleanly on whatever local thickness the jaws contact (while empty misses
            # still close below 2.0 mm and trigger the lift empty-grasp abort).
            grip_norm_closed = 0.0
            # Recompute drop clearances for the actual GraspGen grasp height
            if actual_hang > hang_below_pad:
                hang_below_pad = actual_hang
                z_above_box = (
                    max(effective_box_clear_z + max(0.095, hang_below_pad + 0.045), z_tbl + 0.190) + sag_z
                )
                z_drop = (
                    max(float(box.rim_z_m) + drop_rim_pad, z_tbl + hang_below_pad + 0.025)
                    + sag_z
                )
        else:
            q_pre = self._solve_topdown_reach(
                np.array([ix, iy, z_pre]),
                preferred_yaw_rad=item.grasp_yaw_rad,
                q_seed=q_unfold,
                tilt_candidates_deg=pre_tilts,
                symmetric_yaw=is_round or is_tall,
            )
            # Lock exact yaw achieved at q_pre so vertical descent pre->pick has zero wrist twist
            r_pre = self.safety.fk_pad_tcp(q_pre)[:3, :3]
            yaw_locked = float(np.arctan2(r_pre[1, 1], r_pre[0, 1]))
            q_pick = self._solve_topdown_reach(
                np.array([ix, iy, z_pick]),
                preferred_yaw_rad=yaw_locked,
                q_seed=q_pre,
                tilt_candidates_deg=pre_tilts,
                symmetric_yaw=is_tall,
            )
            q_lift = self._solve_topdown_reach(
                np.array([ix, iy, z_lift]),
                preferred_yaw_rad=yaw_locked,
                q_seed=q_pick,
                tilt_candidates_deg=(12.0, 20.0, 30.0, 0.0),
                symmetric_yaw=True,
            )
            plan_grasp_source = "pca_fallback" if item.graspgen_candidates else "pca"
            plan_grasp_conf = 0.0

        # Try partitioned in-box slots first (unified 1-quadrant + 2-quadrant strip model),
        # then fall back to inward-pulled box center if near LiteArm reach limit.
        drop_slots: list[BoxDropSlot] = generate_box_drop_slots(
            box,
            item,
            placed_xy=placed_drop_xy,
            placed_drops=placed_drops,
            reserve_strip_for_thin=reserve_strip_for_thin,
        )
        default_thin_yaw = (
            (0.5 * np.pi if box.span_xy_m[0] >= box.span_xy_m[1] else 0.0)
            if is_thin
            else None
        )
        for pull_frac in (0.08, 0.14, 0.20):
            tx = bx * (1.0 - pull_frac)
            ty = by * (1.0 - pull_frac)
            if abs(tx - bx) <= 0.38 * box.span_xy_m[0] and abs(ty - by) <= 0.38 * box.span_xy_m[1]:
                drop_slots.append(
                    BoxDropSlot(
                        xy=(float(tx), float(ty)),
                        yaw_rad=default_thin_yaw,
                        strict_yaw=False,
                        quadrants=frozenset({_xy_to_box_quadrant(tx, ty, bx, by)}),
                        footprint_xy=((float(tx), float(ty)),),
                        is_strip=False,
                        slot_kind="inward_fallback",
                    )
                )

        q_above_box = None
        q_drop = None
        chosen_slot = BoxDropSlot(
            xy=(bx, by),
            yaw_rad=default_thin_yaw,
            quadrants=frozenset({0, 1, 2, 3}),
            footprint_xy=((bx, by),),
            slot_kind="center_fallback",
        )
        for slot in drop_slots:
            tx, ty = slot.xy
            pref_yaw = yaw_locked if slot.yaw_rad is None else float(slot.yaw_rad)
            # For long thin strips/diagonals, try strict barrel alignment (symmetric_yaw=False)
            # first so IK never twists the pen 90 deg into the box walls or adjacent quadrants.
            sym_modes = (False, True) if slot.strict_yaw else (True,)
            for sym_yaw in sym_modes:
                try:
                    q_ab = self._solve_topdown_reach(
                        np.array([tx, ty, z_above_box]),
                        preferred_yaw_rad=pref_yaw,
                        q_seed=q_lift,
                        tilt_candidates_deg=(15.0, 25.0, 35.0),
                        symmetric_yaw=sym_yaw,
                    )
                    q_dr = self._solve_topdown_reach(
                        np.array([tx, ty, z_drop]),
                        preferred_yaw_rad=pref_yaw,
                        q_seed=q_ab,
                        tilt_candidates_deg=(15.0, 25.0, 35.0),
                        symmetric_yaw=sym_yaw,
                    )
                    q_above_box, q_drop = q_ab, q_dr
                    chosen_slot = slot
                    break
                except RuntimeError:
                    continue
            if q_above_box is not None and q_drop is not None:
                break
        drop_xy = (float(chosen_slot.xy[0]), float(chosen_slot.xy[1]))

        if q_above_box is None or q_drop is None:
            raise RuntimeError(
                f"Drop box at ({bx:.3f}, {by:.3f}, rim={box.rim_z_m:.3f}) is out of safe LiteArm reach."
            )

        # Skip redundant `q_unfold` when starting from an elevated pose (e.g. OBSERVE_POSE_Q)
        # and the direct path `q_s -> q_pre` is already collision- and platform-clear.
        skip_entry = False
        if skip_unfold_if_safe and float(q_s[1]) > -1.35 and float(q_s[3]) > -2.60:
            if (
                self.safety.check_path_safe(q_s, q_pre, steps=16, gripper_norm=1.0) is None
                and self._check_platform_clearance(q_s, q_pre, z_tbl_cmd, steps=16) is None
            ):
                skip_entry = True

        # Skip redundant `q_unfold` on exit when returning to an elevated pose (`q_post`)
        # and the direct path `q_above_box -> q_post` is already collision- and platform-clear.
        skip_exit = False
        if not end_at_unfold and skip_unfold_if_safe and float(q_post[1]) > -1.35 and float(q_post[3]) > -2.60:
            if (
                self.safety.check_path_safe(q_above_box, q_post, steps=16, gripper_norm=1.0) is None
                and self._check_platform_clearance(q_above_box, q_post, z_tbl_cmd, steps=16) is None
            ):
                skip_exit = True

        all_segs: list[tuple[str, np.ndarray, np.ndarray, float]] = []
        if skip_entry:
            all_segs.append(("start->pre", q_s, q_pre, 1.0))
        else:
            all_segs.append(("start->unfold", q_s, q_unfold, 1.0))
            all_segs.append(("unfold->pre", q_unfold, q_pre, 1.0))

        all_segs.extend(
            [
                ("pre->pick", q_pre, q_pick, 1.0),
                ("pick->lift", q_pick, q_lift, grip_norm_closed),
                ("lift->above_box", q_lift, q_above_box, grip_norm_closed),
                ("above_box->drop", q_above_box, q_drop, grip_norm_closed),
                ("drop->above_box", q_drop, q_above_box, 1.0),
            ]
        )
        if end_at_unfold:
            all_segs.append(("above_box->retract", q_above_box, q_post, 1.0))
        elif skip_exit:
            all_segs.append(("above_box->post_place", q_above_box, q_post, 1.0))
        else:
            all_segs.append(("above_box->unfold", q_above_box, q_unfold, 1.0))
            all_segs.append(("unfold->post_place", q_unfold, q_post, 1.0))

        for seg_name, a, b, g_n in all_segs:
            viol = self.safety.check_path_safe(a, b, steps=16, gripper_norm=g_n)
            if viol is not None:
                raise RuntimeError(f"Trajectory segment {seg_name} failed safety check: {viol}")
            if seg_name in ("start->unfold", "unfold->post_place"):
                # At folded q_start, fingertips hover just beside the mat edge (~0.120 m); check
                # platform clearance on the moving portion while rising/returning.
                seg_clr = -0.002
            elif is_thin and seg_name in ("pre->pick", "pick->lift"):
                seg_clr = 0.0012
            else:
                seg_clr = 0.004
            p_err = self._check_platform_clearance(a, b, z_tbl_cmd, steps=16, min_clearance_m=seg_clr)
            if p_err is not None:
                raise RuntimeError(f"Trajectory segment {seg_name} failed platform clearance: {p_err}")

        return PickPlacePlan(
            item=item,
            box=box,
            grip_norm_closed=grip_norm_closed,
            q_start=q_s,
            q_unfold=q_unfold,
            q_pre_pick=q_pre,
            q_pick=q_pick,
            q_lift=q_lift,
            q_above_box=q_above_box,
            q_drop=q_drop,
            drop_target_xy=drop_xy,
            q_post_place=q_post,
            skip_unfold_entry=skip_entry,
            skip_unfold_exit=skip_exit,
            end_at_unfold=end_at_unfold,
            grasp_source=plan_grasp_source,
            grasp_confidence=plan_grasp_conf,
            drop_quadrants=chosen_slot.quadrants,
            drop_footprint_xy=chosen_slot.footprint_xy,
            drop_slot_kind=chosen_slot.slot_kind,
        )

    def execute_plan(
        self,
        dl: Any,
        plan: PickPlacePlan,
        *,
        stage: str = "full",
        frame_callback: Any = None,
        phase_callback: Any = None,
        lift_abort_check: Any = None,
        initial_q_cmd: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Executes a validated `PickPlacePlan` (`stage='hover'` or `'full'`) to `plan.q_post_place`."""
        self._frame_cb = frame_callback
        self._step_counter = 0
        t0 = time.perf_counter()
        meas = dl.begin_stepping()
        self._last_meas = meas
        self._last_q_cmd = (
            np.asarray(initial_q_cmd, dtype=np.float64).copy()
            if initial_q_cmd is not None
            else self._read_q_arm(meas)
        )
        g_cur = self._read_gripper(meas)
        retract_target = plan.q_post_place if plan.end_at_unfold else plan.q_unfold
        if frame_callback is not None:
            frame_callback(meas, "start")

        def _notify(phase: str) -> None:
            if phase_callback is not None:
                phase_callback(phase)

        def _seg_dur(base_s: float, *, floor_s: float = 0.25) -> float:
            return max(floor_s, float(base_s) * self.motion_time_scale)

        def _hold_dur(base_s: float, *, floor_s: float = 0.06) -> float:
            return max(floor_s, float(base_s) * self.motion_time_scale)

        try:
            if plan.skip_unfold_entry:
                self._move_joint_segment(dl, plan.q_pre_pick, g_cur, 1.0, _seg_dur(1.2), label="pre_pick")
            else:
                self._move_joint_segment(dl, plan.q_unfold, g_cur, 1.0, _seg_dur(1.3), label="unfold")
                self._move_joint_segment(dl, plan.q_pre_pick, 1.0, 1.0, _seg_dur(1.3), label="pre_pick")
            self._hold(dl, plan.q_pre_pick, 1.0, _hold_dur(0.25), label="pre_pick_hold")
            _notify("pre_pick_hold")

            if stage == "hover":
                self._move_joint_segment(dl, plan.q_above_box, 1.0, 1.0, _seg_dur(1.5), label="above_box")
                self._hold(dl, plan.q_above_box, 1.0, _hold_dur(0.25), label="above_box_hold")
                if not plan.skip_unfold_exit:
                    self._move_joint_segment(dl, retract_target, 1.0, 1.0, _seg_dur(1.3), label="retract_unfold")
                if not plan.end_at_unfold:
                    self._move_joint_segment(dl, plan.q_post_place, 1.0, 1.0, _seg_dur(1.3), label="post_place")
                self._hold(dl, plan.q_post_place, 1.0, _hold_dur(0.30, floor_s=0.10), label="settled")
                dt_s = time.perf_counter() - t0
                return {
                    "status": "done",
                    "stage": "hover",
                    "item": plan.item.label,
                    "steps": self._step_counter,
                    "avg_step_ms": round(1000.0 * dt_s / max(1, self._step_counter), 2),
                }

            # Keep final downward approach to tabletop slightly damped to prevent hard overshoot
            descend_dur = max(0.45, 1.1 * max(0.50, self.motion_time_scale))
            self._move_joint_segment(dl, plan.q_pick, 1.0, 1.0, descend_dur, label="descend_pick")
            self._hold(dl, plan.q_pick, 1.0, _hold_dur(0.18), label="pick_settle")
            self._move_joint_segment(
                dl, plan.q_pick, 1.0, plan.grip_norm_closed, _seg_dur(0.9, floor_s=0.35), label="grasp_close"
            )
            self._hold(dl, plan.q_pick, plan.grip_norm_closed, _hold_dur(0.45, floor_s=0.18), label="grasp_hold")
            _notify("grasp_hold")
            self._move_joint_segment(
                dl, plan.q_lift, plan.grip_norm_closed, plan.grip_norm_closed, _seg_dur(1.1), label="lift"
            )
            _notify("lift")
            abort_reason = lift_abort_check() if lift_abort_check is not None else None
            if abort_reason:
                # Immediately abort empty grasp after lift: open gripper and retract directly
                # to observation/retract pose without wasting ~6 s transiting to drop box.
                self._move_joint_segment(
                    dl, plan.q_lift, plan.grip_norm_closed, 1.0, _seg_dur(0.55, floor_s=0.22), label="abort_release"
                )
                if self.safety.check_path_safe(plan.q_lift, retract_target, steps=16, gripper_norm=1.0) is None:
                    self._move_joint_segment(dl, retract_target, 1.0, 1.0, _seg_dur(1.0), label="abort_retract")
                else:
                    self._move_joint_segment(dl, plan.q_pre_pick, 1.0, 1.0, _seg_dur(0.8), label="abort_pre")
                    self._move_joint_segment(dl, retract_target, 1.0, 1.0, _seg_dur(1.0), label="abort_retract")
                if not plan.end_at_unfold:
                    self._move_joint_segment(dl, plan.q_post_place, 1.0, 1.0, _seg_dur(1.2), label="abort_return")
                self._hold(dl, plan.q_post_place, 1.0, _hold_dur(0.20, floor_s=0.08), label="abort_settled")
                dt_s = time.perf_counter() - t0
                return {
                    "status": "aborted_empty_grasp",
                    "reason": str(abort_reason),
                    "stage": "full",
                    "item": plan.item.label,
                    "grip_norm": plan.grip_norm_closed,
                    "drop_target_xy": plan.drop_target_xy,
                    "steps": self._step_counter,
                    "avg_step_ms": round(1000.0 * dt_s / max(1, self._step_counter), 2),
                }
            self._move_joint_segment(
                dl, plan.q_above_box, plan.grip_norm_closed, plan.grip_norm_closed, _seg_dur(1.5), label="carry_to_box"
            )
            self._move_joint_segment(
                dl, plan.q_drop, plan.grip_norm_closed, plan.grip_norm_closed, _seg_dur(1.1), label="descend_drop"
            )
            self._move_joint_segment(
                dl, plan.q_drop, plan.grip_norm_closed, 1.0, _seg_dur(0.75, floor_s=0.30), label="release"
            )
            self._hold(dl, plan.q_drop, 1.0, _hold_dur(0.30, floor_s=0.10), label="release_hold")
            _notify("release_hold")
            self._move_joint_segment(dl, plan.q_above_box, 1.0, 1.0, _seg_dur(0.9), label="lift_clear_box")
            if plan.skip_unfold_exit:
                self._move_joint_segment(dl, plan.q_post_place, 1.0, 1.0, _seg_dur(1.2), label="observe_pose")
                self._hold(dl, plan.q_post_place, 1.0, _hold_dur(0.25, floor_s=0.10), label="settled")
            else:
                self._move_joint_segment(dl, retract_target, 1.0, 1.0, _seg_dur(1.3), label="retract_unfold")
                if not plan.end_at_unfold:
                    self._move_joint_segment(dl, plan.q_post_place, 1.0, 1.0, _seg_dur(1.5), label="return_start")
                self._hold(dl, plan.q_post_place, 1.0, _hold_dur(0.35, floor_s=0.10), label="settled")
        finally:
            self._frame_cb = None
            dl.end_stepping()
        dt_s = time.perf_counter() - t0
        return {
            "status": "done",
            "stage": "full",
            "item": plan.item.label,
            "grip_norm": plan.grip_norm_closed,
            "drop_target_xy": plan.drop_target_xy,
            "skip_unfold_entry": plan.skip_unfold_entry,
            "skip_unfold_exit": plan.skip_unfold_exit,
            "steps": self._step_counter,
            "avg_step_ms": round(1000.0 * dt_s / max(1, self._step_counter), 2),
        }

    def move_to_pose(
        self,
        dl: Any,
        q_target: np.ndarray,
        *,
        grip_norm: float = 1.0,
        initial_q_cmd: np.ndarray | None = None,
        label: str = "return_home",
        platform_z_m: float | None = None,
        max_joint_speed_rad_s: float | None = None,
        min_duration_s: float | None = None,
    ) -> dict[str, Any]:
        """Smoothly moves the arm to a target joint pose (e.g. `FINAL_PARK_POSE_Q` at loop end)."""
        q_tgt = np.clip(
            np.asarray(q_target, dtype=np.float64),
            self.safety.q_min + 1.5e-3,
            self.safety.q_max - 1.5e-3,
        )
        self._frame_cb = None
        self._step_counter = 0
        t0 = time.perf_counter()
        meas = dl.begin_stepping()
        self._last_meas = meas
        q_cur = (
            np.asarray(initial_q_cmd, dtype=np.float64).copy()
            if initial_q_cmd is not None
            else self._read_q_arm(meas)
        )
        self._last_q_cmd = q_cur.copy()
        g_cur = self._read_gripper(meas)
        try:
            q_cur_safe = np.clip(q_cur, self.safety.q_min + 1.5e-3, self.safety.q_max - 1.5e-3)

            def path_clear(start: np.ndarray, goal: np.ndarray) -> bool:
                return (
                    self.safety.check_path_safe(start, goal, steps=32, gripper_norm=grip_norm) is None
                    and (
                        platform_z_m is None
                        or self._check_platform_clearance(start, goal, platform_z_m, steps=32) is None
                    )
                )

            spd = (
                float(max_joint_speed_rad_s)
                if max_joint_speed_rad_s is not None
                else self.max_joint_speed_rad_s
            )
            s_dur = (
                float(min_duration_s)
                if min_duration_s is not None
                else max(0.35, 1.3 * self.motion_time_scale)
            )
            mid_dur = (
                max(0.8, 0.9 * float(min_duration_s))
                if min_duration_s is not None
                else max(0.35, 1.2 * self.motion_time_scale)
            )
            hold_dur = 0.30 if min_duration_s is not None else max(0.10, 0.30 * self.motion_time_scale)
            if path_clear(q_cur_safe, q_tgt):
                self._move_joint_segment(
                    dl, q_tgt, g_cur, grip_norm, s_dur, label=label, max_joint_speed_rad_s=spd
                )
            else:
                q_mid = np.clip(
                    np.array([float(q_tgt[0]), -0.85, 0.0, -2.00, 0.0, -0.65, 0.0], dtype=np.float64),
                    self.safety.q_min + 1.5e-3,
                    self.safety.q_max - 1.5e-3,
                )
                if not (path_clear(q_cur_safe, q_mid) and path_clear(q_mid, q_tgt)):
                    raise RuntimeError(f"No checked return path to {label}")
                self._move_joint_segment(
                    dl, q_mid, g_cur, grip_norm, mid_dur, label="return_mid", max_joint_speed_rad_s=spd
                )
                self._move_joint_segment(
                    dl, q_tgt, grip_norm, grip_norm, s_dur, label=label, max_joint_speed_rad_s=spd
                )
            self._hold(dl, q_tgt, grip_norm, hold_dur, label="home_settled")
        finally:
            dl.end_stepping()
        return {"status": "done", "duration_s": round(time.perf_counter() - t0, 3)}
