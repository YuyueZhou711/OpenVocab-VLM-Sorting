"""Multi-item conveyor sorting scene loader, label/category/zone mapper, and seedable randomizer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from conveyor_sorting.paths import CONFIG_DIR, PROJECT_ROOT
from conveyor_sorting.simulation.scene_builder import (
    ItemPlacementSpec,
    SceneConfig,
    SortingZoneSpec,
    build_sorting_scene,
)

DEFAULT_SCENE_ITEMS_CONFIG = CONFIG_DIR / "scene_items_config.yaml"


def load_scene_items_config(path: str | Path | None = None) -> dict[str, Any]:
    """Loads and validates item catalog, label->category->zone mappings, and randomization bounds."""
    cfg_path = DEFAULT_SCENE_ITEMS_CONFIG if path is None else Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    for key in ("items", "label_to_category", "category_to_zone", "sorting_zones", "randomization"):
        if key not in data or not isinstance(data[key], dict):
            raise ValueError(f"Missing or invalid config section {key!r} in {cfg_path}")

    items = data["items"]
    l2c = data["label_to_category"]
    c2z = data["category_to_zone"]
    zones = data["sorting_zones"]

    for item_id, meta in items.items():
        xml_path = PROJECT_ROOT / meta["model_xml"]
        if not xml_path.is_file():
            raise FileNotFoundError(f"Missing item model.xml for {item_id!r}: {xml_path}")
        lbl = meta["label_id"]
        cat = meta["category"]
        if lbl not in l2c:
            raise ValueError(f"Label {lbl!r} of item {item_id!r} missing from label_to_category")
        if l2c[lbl] != cat:
            raise ValueError(f"Mismatched category for label {lbl!r}: {l2c[lbl]!r} != {cat!r}")
        if cat not in c2z:
            raise ValueError(f"Category {cat!r} of item {item_id!r} missing from category_to_zone")
        if c2z[cat] not in zones:
            raise ValueError(f"Sorting zone {c2z[cat]!r} missing from sorting_zones")

    return data


def _obb_corners(cx: float, cy: float, hx: float, hy: float, yaw: float) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    dx = np.array([-hx, hx, hx, -hx], dtype=np.float64)
    dy = np.array([-hy, -hy, hy, hy], dtype=np.float64)
    return np.column_stack([cx + c * dx - s * dy, cy + s * dx + c * dy])


def obbs_overlap(
    cx1: float, cy1: float, l1: float, w1: float, yaw1: float,
    cx2: float, cy2: float, l2: float, w2: float, yaw2: float,
    clearance_m: float = 0.0,
) -> bool:
    """Exact 2D OBB Separating Axis Theorem check with isotropic clearance padding."""
    pad = 0.5 * clearance_m
    p1 = _obb_corners(cx1, cy1, 0.5 * l1 + pad, 0.5 * w1 + pad, yaw1)
    p2 = _obb_corners(cx2, cy2, 0.5 * l2 + pad, 0.5 * w2 + pad, yaw2)
    axes = []
    for ang in (yaw1, yaw2):
        c, s = float(np.cos(ang)), float(np.sin(ang))
        axes.append(np.array([c, s], dtype=np.float64))
        axes.append(np.array([-s, c], dtype=np.float64))
    for ax in axes:
        proj1 = p1 @ ax
        proj2 = p2 @ ax
        if proj1.max() < proj2.min() or proj2.max() < proj1.min():
            return False
    return True


def rotated_aabb_half_extents(length_x: float, width_y: float, yaw_rad: float) -> tuple[float, float]:
    c = abs(float(np.cos(yaw_rad)))
    s = abs(float(np.sin(yaw_rad)))
    return 0.5 * (length_x * c + width_y * s), 0.5 * (length_x * s + width_y * c)


def sample_randomized_items(
    cfg_data: dict[str, Any],
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    num_items: int | None = None,
    force_front_up: bool | None = None,
) -> tuple[ItemPlacementSpec, ...]:
    """Randomly selects items and samples non-overlapping, workspace-valid initial poses."""
    if rng is None:
        rng = np.random.default_rng(seed)

    items_map = cfg_data["items"]
    l2c = cfg_data["label_to_category"]
    c2z = cfg_data["category_to_zone"]
    conv = cfg_data["conveyor"]
    rand_cfg = cfg_data["randomization"]

    item_types = sorted(items_map.keys())
    min_n = int(rand_cfg["min_items"])
    max_n = int(rand_cfg["max_items"])
    k = int(rng.integers(min_n, max_n + 1)) if num_items is None else int(num_items)

    # Sample distinct shapes/items first, then allow repeats if k > len(item_types)
    if k <= len(item_types):
        chosen_types = [str(x) for x in rng.choice(item_types, size=k, replace=False)]
    else:
        chosen_types = [str(x) for x in rng.choice(item_types, size=len(item_types), replace=False)]
        extra = [str(x) for x in rng.choice(item_types, size=k - len(item_types), replace=True)]
        chosen_types.extend(extra)
    rng.shuffle(chosen_types)

    belt_cx = float(conv["x"])
    belt_half_w = float(conv["half_width_x"])
    belt_margin = float(rand_cfg["belt_edge_margin_m"])
    ws_x_lo, ws_x_hi = [float(v) for v in rand_cfg["workspace_x_range_m"]]
    ws_y_lo, ws_y_hi = [float(v) for v in rand_cfg["workspace_y_range_m"]]
    yaw_lo, yaw_hi = [float(v) for v in rand_cfg["yaw_range_rad"]]
    front_prob = float(rand_cfg["front_up_probability"])
    clearance = float(rand_cfg["min_clearance_m"])
    y_span = ws_y_hi - ws_y_lo

    for batch_try in range(60):
        # Sample yaws, front/back flips, and safe X ranges for all k items first
        yaws: list[float] = []
        front_ups: list[bool] = []
        hx_rots: list[float] = []
        hy_rots: list[float] = []
        xs: list[float] = []
        for item_type in chosen_types:
            meta = items_map[item_type]
            lx, wy, _ = [float(v) for v in meta["size_xyz_m"]]
            front_ups.append(bool(force_front_up) if force_front_up is not None else bool(rng.random() < front_prob))

            if batch_try < 35:
                yaw = float(rng.uniform(yaw_lo, yaw_hi))
            else:
                # Packed fallback when k=5 large items simultaneously exceed y_span: keep full 180-deg flip randomness
                yaw = float(rng.uniform(-0.45, 0.45) + (np.pi if rng.random() < 0.5 else 0.0))

            hx_rot, hy_rot = rotated_aabb_half_extents(lx, wy, yaw)
            x_min = max(ws_x_lo + hx_rot * 0.25, belt_cx - (belt_half_w - belt_margin) + hx_rot)
            x_max = min(ws_x_hi - hx_rot * 0.25, belt_cx + (belt_half_w - belt_margin) - hx_rot)
            if x_min > x_max:
                yaw = float(rng.uniform(-0.35, 0.35) + (np.pi if rng.random() < 0.5 else 0.0))
                hx_rot, hy_rot = rotated_aabb_half_extents(lx, wy, yaw)
                x_min = max(ws_x_lo + hx_rot * 0.25, belt_cx - (belt_half_w - belt_margin) + hx_rot)
                x_max = min(ws_x_hi - hx_rot * 0.25, belt_cx + (belt_half_w - belt_margin) - hx_rot)
            x_pos = float(np.clip(belt_cx, ws_x_lo, ws_x_hi)) if x_min > x_max else float(rng.uniform(x_min, x_max))

            yaws.append(yaw)
            hx_rots.append(hx_rot)
            hy_rots.append(hy_rot)
            xs.append(x_pos)

        needed_y = sum(2.0 * hy for hy in hy_rots) + max(0, k - 1) * clearance
        if needed_y > y_span:
            continue

        # Distribute remaining Y slack randomly across all (k + 1) gaps
        slack = y_span - needed_y
        gaps = rng.dirichlet(np.ones(k + 1, dtype=np.float64)) * slack
        y_cursor = ws_y_lo + float(gaps[0])
        cand_placed: list[ItemPlacementSpec] = []
        for idx, item_type in enumerate(chosen_types):
            meta = items_map[item_type]
            lx, wy, hz = [float(v) for v in meta["size_xyz_m"]]
            label_id = str(meta["label_id"])
            category = str(l2c[label_id])
            sorting_zone = str(c2z[category])
            y_pos = y_cursor + hy_rots[idx]
            y_cursor += 2.0 * hy_rots[idx] + clearance + float(gaps[idx + 1])

            cand_placed.append(
                ItemPlacementSpec(
                    name=f"item_{idx}_{item_type}",
                    item_type=item_type,
                    model_xml=PROJECT_ROOT / meta["model_xml"],
                    label_id=label_id,
                    category=category,
                    sorting_zone=sorting_zone,
                    init_x=xs[idx],
                    init_y=y_pos,
                    init_yaw_rad=yaws[idx],
                    front_up=front_ups[idx],
                    size_xyz_m=(lx, wy, hz),
                )
            )

        # Double-check pairwise 2D OBB non-overlap
        has_overlap = False
        for i in range(k):
            for j in range(i + 1, k):
                p, q = cand_placed[i], cand_placed[j]
                if obbs_overlap(
                    p.init_x, p.init_y, p.size_xyz_m[0], p.size_xyz_m[1], p.init_yaw_rad,
                    q.init_x, q.init_y, q.size_xyz_m[0], q.size_xyz_m[1], q.init_yaw_rad,
                    clearance_m=clearance,
                ):
                    has_overlap = True
                    break
            if has_overlap:
                break
        if not has_overlap:
            return tuple(cand_placed)

    raise RuntimeError(f"Failed to sample non-overlapping placement for {k} items ({chosen_types})")


def build_sorting_zones(cfg_data: dict[str, Any]) -> tuple[SortingZoneSpec, ...]:
    zones_raw = cfg_data["sorting_zones"]
    out: list[SortingZoneSpec] = []
    for zname, zmeta in zones_raw.items():
        out.append(
            SortingZoneSpec(
                name=str(zname),
                center_xy=(float(zmeta["center_xy"][0]), float(zmeta["center_xy"][1])),
                size_xy=(float(zmeta["size_xy"][0]), float(zmeta["size_xy"][1])),
                wall_h=float(zmeta["wall_h"]),
                wall_t=float(zmeta["wall_t"]),
                accent_rgb=tuple(int(c) for c in zmeta["accent_rgb"]),
                label_text=str(zmeta.get("label_text", zname)),
            )
        )
    return tuple(out)


@dataclass
class SceneResetState:
    seed: int | None
    placements: tuple[ItemPlacementSpec, ...]
    label_to_category: dict[str, str]
    category_to_zone: dict[str, str]
    cfg: SceneConfig
    spec: mujoco.MjSpec
    model: mujoco.MjModel
    data: mujoco.MjData


class MultiItemSortingScene:
    """Manages resettable, seed-reproducible multi-item conveyor sorting scenes."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        robot: str | None = None,
        belt_speed_y: float | None = None,
        seed: int | None = None,
    ) -> None:
        self.cfg_data = load_scene_items_config(config_path)
        self.robot = str(robot or self.cfg_data.get("robot_default", "litearm"))
        conv = self.cfg_data["conveyor"]
        self.belt_speed_y = float(conv["belt_speed_y"] if belt_speed_y is None else belt_speed_y)
        self.rng = np.random.default_rng(seed)
        self.zones = build_sorting_zones(self.cfg_data)
        self.state: SceneResetState | None = None

    def reset(
        self,
        seed: int | None = None,
        num_items: int | None = None,
        force_front_up: bool | None = None,
    ) -> SceneResetState:
        """Resets the simulation scene with randomized items, positions, order, yaw, and front/back."""
        if seed is not None:
            rng = np.random.default_rng(seed)
            self.rng = np.random.default_rng(seed + 1)
        else:
            rng = self.rng

        placements = sample_randomized_items(
            self.cfg_data,
            rng=rng,
            num_items=num_items,
            force_front_up=force_front_up,
        )
        conv = self.cfg_data["conveyor"]
        scene_cfg = SceneConfig(
            conveyor_x=float(conv["x"]),
            conveyor_half_len_y=float(conv["half_len_y"]),
            conveyor_half_width_x=float(conv["half_width_x"]),
            conveyor_top_z=float(conv["top_z"]),
            belt_speed_y=self.belt_speed_y,
            robot=self.robot,
            items=placements,
            sorting_zones=self.zones,
            seed=seed,
        )
        spec, scene_cfg = build_sorting_scene(scene_cfg)
        model = spec.compile()
        data = mujoco.MjData(model)
        # Initialize robot in clean home/park pose clear of overhead belt view
        if self.robot == "litearm":
            home = {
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
            for jname, qval in home.items():
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                if jid >= 0:
                    data.qpos[model.jnt_qposadr[jid]] = qval
            for aid in range(model.nu):
                aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
                if aname in home:
                    data.ctrl[aid] = home[aname]
        mujoco.mj_forward(model, data)

        self.state = SceneResetState(
            seed=seed,
            placements=placements,
            label_to_category=dict(self.cfg_data["label_to_category"]),
            category_to_zone=dict(self.cfg_data["category_to_zone"]),
            cfg=scene_cfg,
            spec=spec,
            model=model,
            data=data,
        )
        return self.state


def validate_placements(
    placements: tuple[ItemPlacementSpec, ...],
    cfg_data: dict[str, Any],
) -> dict[str, Any]:
    """Checks non-overlap, belt bounds, and workspace bounds for a set of placements."""
    conv = cfg_data["conveyor"]
    rand_cfg = cfg_data["randomization"]
    belt_cx = float(conv["x"])
    belt_hw = float(conv["half_width_x"])
    ws_x_lo, ws_x_hi = [float(v) for v in rand_cfg["workspace_x_range_m"]]
    ws_y_lo, ws_y_hi = [float(v) for v in rand_cfg["workspace_y_range_m"]]

    overlaps = []
    out_of_belt = []
    out_of_ws = []
    for i, p in enumerate(placements):
        hx_rot, hy_rot = rotated_aabb_half_extents(p.size_xyz_m[0], p.size_xyz_m[1], p.init_yaw_rad)
        if p.init_x - hx_rot < belt_cx - belt_hw or p.init_x + hx_rot > belt_cx + belt_hw:
            out_of_belt.append(p.name)
        if not (ws_x_lo <= p.init_x <= ws_x_hi and ws_y_lo <= p.init_y <= ws_y_hi):
            out_of_ws.append(p.name)
        for j in range(i + 1, len(placements)):
            q = placements[j]
            if obbs_overlap(
                p.init_x, p.init_y, p.size_xyz_m[0], p.size_xyz_m[1], p.init_yaw_rad,
                q.init_x, q.init_y, q.size_xyz_m[0], q.size_xyz_m[1], q.init_yaw_rad,
                clearance_m=0.0,
            ):
                overlaps.append((p.name, q.name))
    return {
        "valid": not (overlaps or out_of_belt or out_of_ws),
        "overlaps": overlaps,
        "out_of_belt": out_of_belt,
        "out_of_workspace": out_of_ws,
    }
