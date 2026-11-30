"""Moving-conveyor end-to-end acceptance tests for multi-item Detect -> Flip -> Re-inspect -> Sort / Exception."""

from __future__ import annotations

from dataclasses import replace
import json
import os

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from conveyor_sorting.paths import OUTPUTS_DIR, PROJECT_ROOT
from conveyor_sorting.control.multi_item_controller import MultiItemEpisodeResult, MultiItemSortingController
from conveyor_sorting.simulation.multi_item_scene import build_sorting_zones, load_scene_items_config, sample_randomized_items
from conveyor_sorting.simulation.scene_builder import ItemPlacementSpec, SceneConfig, build_sorting_scene


def _evaluate_physical_placements(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    placements: tuple[ItemPlacementSpec, ...],
    cfg_data: dict,
) -> list[dict]:
    zones = cfg_data["sorting_zones"]
    out = []
    for p in placements:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{p.name}__{p.item_type}")
        pos = data.xpos[bid].copy()
        in_zones = []
        for zname, zmeta in zones.items():
            cx, cy = [float(v) for v in zmeta["center_xy"]]
            hx = float(zmeta["size_xy"][0]) * 0.5 - float(zmeta["wall_t"])
            hy = float(zmeta["size_xy"][1]) * 0.5 - float(zmeta["wall_t"])
            if (cx - hx <= pos[0] <= cx + hx) and (cy - hy <= pos[1] <= cy + hy) and (0.0 <= pos[2] <= 0.095):
                in_zones.append(zname)
        out.append({
            "name": p.name,
            "item_type": p.item_type,
            "label_id": p.label_id,
            "front_up_init": p.front_up,
            "expected_zone": p.sorting_zone,
            "final_pos": [round(float(v), 4) for v in pos],
            "in_zones": in_zones,
            "in_expected_zone": (p.sorting_zone in in_zones),
            "in_any_zone": (len(in_zones) > 0),
        })
    return out


def _build_moving_scene(
    cfg_data: dict,
    placements: tuple[ItemPlacementSpec, ...],
    belt_speed_y: float = -0.045,
    conveyor_half_len_y: float = 0.72,
    seed: int | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, SceneConfig]:
    conv = cfg_data["conveyor"]
    zones = build_sorting_zones(cfg_data)
    cfg = SceneConfig(
        conveyor_x=float(conv["x"]),
        conveyor_half_len_y=float(conveyor_half_len_y),
        conveyor_half_width_x=float(conv["half_width_x"]),
        conveyor_top_z=float(conv["top_z"]),
        belt_speed_y=float(belt_speed_y),
        robot="litearm",
        items=placements,
        sorting_zones=zones,
        seed=seed,
    )
    spec, cfg = build_sorting_scene(cfg)
    model = spec.compile()
    data = mujoco.MjData(model)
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
    return model, data, cfg


def _upstream_placements_from_seed(
    cfg_data: dict,
    seed: int,
    num_items: int,
    force_front_up: bool | None = None,
    y_slots: tuple[float, ...] = (0.10, 0.29, 0.48),
) -> tuple[ItemPlacementSpec, ...]:
    sampled = sample_randomized_items(cfg_data, seed=seed, num_items=num_items, force_front_up=force_front_up)
    out = []
    for idx, p in enumerate(sampled):
        y_up = float(y_slots[idx]) if idx < len(y_slots) else float(y_slots[-1] + 0.19 * (idx - len(y_slots) + 1))
        out.append(replace(p, init_y=y_up))
    return tuple(out)


def _run_moving_mixed_trials(cfg_data: dict) -> dict:
    trials = [
        ("moving_mixed_seed_42", 42, 3, None, -0.045, (0.09, 0.28, 0.47)),
        ("moving_mixed_seed_77", 77, 3, None, -0.045, (0.09, 0.28, 0.47)),
        ("moving_regress_seed_202", 202, 3, None, -0.042, (0.09, 0.28, 0.47)),
        ("moving_back_only_seed_102", 102, 2, False, -0.040, (0.11, 0.33)),
    ]
    reports = []
    total_direct = 0
    total_flipped = 0

    for label, seed, n_items, force_front, vy, y_slots in trials:
        placements = _upstream_placements_from_seed(
            cfg_data, seed=seed, num_items=n_items, force_front_up=force_front, y_slots=y_slots
        )
        model, data, cfg = _build_moving_scene(cfg_data, placements, belt_speed_y=vy, seed=seed)
        ctrl = MultiItemSortingController(model, data, cfg, cfg_data=cfg_data)

        frames = []
        r_vid = None
        last_cap = [-1.0]
        if label == "moving_mixed_seed_42":
            r_vid = mujoco.Renderer(model, height=720, width=1280)

        def on_step(d: mujoco.MjData) -> None:
            if r_vid is not None and (float(d.time) - last_cap[0] >= 1.0 / 30.0 - 1e-9):
                last_cap[0] = float(d.time)
                r_vid.update_scene(d, camera="main_camera")
                frames.append(r_vid.render())

        res: MultiItemEpisodeResult = ctrl.run_episode(frame_cb=on_step if r_vid is not None else None)
        phys = _evaluate_physical_placements(model, data, placements, cfg_data)

        if frames:
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(str(OUTPUTS_DIR / "multi_item_moving_seed42.mp4"), frames, fps=30, macro_block_size=1)
            idxs = np.linspace(0, len(frames) - 1, 8, dtype=int)
            cols, rows = 4, 2
            cw, ch = 640, 360
            cs = Image.new("RGB", (cols * cw, rows * ch), (20, 20, 24))
            draw = ImageDraw.Draw(cs)
            for k, fi in enumerate(idxs):
                im = Image.fromarray(frames[fi]).resize((cw, ch), Image.Resampling.BILINEAR)
                x0, y0 = (k % cols) * cw, (k // cols) * ch
                cs.paste(im, (x0, y0))
                draw.text((x0 + 10, y0 + 10), f"t={fi/30.0:.1f}s", fill=(255, 240, 120))
            cs.save(OUTPUTS_DIR / "multi_item_moving_contact_sheet.png")

        assert abs(ctrl.belt_vy_est - vy) < 0.008, f"{label}: bad vy estimate {ctrl.belt_vy_est} vs {vy}"
        assert all(item["in_expected_zone"] for item in phys), f"{label} physical placement failed: {phys}"
        assert res.exception_count == 0, f"{label} unexpected exceptions: {res.exceptions}"
        assert res.sorted_count == len(placements), f"{label} sorted_count mismatch: {res.sorted_count} vs {len(placements)}"

        total_direct += res.direct_sorted_count
        total_flipped += res.flipped_sorted_count
        reports.append({
            "trial": label,
            "seed": seed,
            "belt_speed_y": vy,
            "belt_vy_est": round(float(ctrl.belt_vy_est), 4),
            "items": [p.item_type for p in placements],
            "front_up_flags": [p.front_up for p in placements],
            "direct_sorted": res.direct_sorted_count,
            "flipped_sorted": res.flipped_sorted_count,
            "exceptions": res.exception_count,
            "sim_duration_s": res.sim_duration_s,
            "physical_eval": phys,
        })
        print(
            f"[PASS] {label:25s} | vy_est={ctrl.belt_vy_est:+.4f} direct={res.direct_sorted_count} "
            f"flipped={res.flipped_sorted_count} exc={res.exception_count} | t={res.sim_duration_s:.1f}s",
            flush=True,
        )

    assert total_direct >= 2, "Expected Route 1 direct_sort exercised on moving belt"
    assert total_flipped >= 2, "Expected Route 2 flipped_and_sorted exercised on moving belt"
    return {"trials": reports, "total_direct_sorted": total_direct, "total_flipped_sorted": total_flipped}


def _run_moving_exception_tests(cfg_data: dict) -> dict:
    # 3A: Moving back-up item whose template is removed -> flip succeeds, re-inspect fails, item stays out of bins
    p_a = _upstream_placements_from_seed(cfg_data, seed=102, num_items=2, force_front_up=False, y_slots=(0.14, 0.42))
    m_a, d_a, cfg_a = _build_moving_scene(cfg_data, p_a, belt_speed_y=-0.045, seed=102)
    ctrl_a = MultiItemSortingController(m_a, d_a, cfg_a, cfg_data=cfg_data)
    blocked_a = p_a[0]
    ctrl_a.matcher.templates = [t for t in ctrl_a.matcher.templates if t["label_id"] != blocked_a.label_id]
    res_a = ctrl_a.run_episode()
    phys_a = _evaluate_physical_placements(m_a, d_a, p_a, cfg_data)

    blocked_phys_a = [x for x in phys_a if x["name"] == blocked_a.name][0]
    other_phys_a = [x for x in phys_a if x["name"] != blocked_a.name]
    assert not blocked_phys_a["in_any_zone"], f"Moving exception item entered bin! {blocked_phys_a}"
    assert blocked_phys_a["final_pos"][1] < -0.15, f"Exception item did not continue moving downstream! {blocked_phys_a}"
    assert all(x["in_expected_zone"] for x in other_phys_a), f"Normal item failed on moving belt: {other_phys_a}"
    assert res_a.exception_count >= 1 and any("post_flip_" in exc["reason"] for exc in res_a.exceptions), f"Bad exc: {res_a.exceptions}"
    print(
        f"[PASS] moving_exc_reinspection_failed | paused={blocked_a.item_type} final_pos={blocked_phys_a['final_pos']} "
        f"other_sorted={len(other_phys_a)}"
    )

    # 3B: Moving front-up item with unmapped sorting zone -> paused, rides off downstream while second item sorts
    p_b = _upstream_placements_from_seed(cfg_data, seed=101, num_items=2, force_front_up=True, y_slots=(0.14, 0.36))
    m_b, d_b, cfg_b = _build_moving_scene(cfg_data, p_b, belt_speed_y=-0.045, seed=101)
    blocked_b = p_b[0]
    c2z_broken = dict(cfg_data["category_to_zone"])
    c2z_broken.pop(blocked_b.category, None)
    ctrl_b = MultiItemSortingController(m_b, d_b, cfg_b, cfg_data=cfg_data, category_to_zone=c2z_broken)
    res_b = ctrl_b.run_episode()
    phys_b = _evaluate_physical_placements(m_b, d_b, p_b, cfg_data)

    blocked_phys_b = [x for x in phys_b if cfg_data["items"][x["item_type"]]["category"] == blocked_b.category]
    normal_phys_b = [x for x in phys_b if cfg_data["items"][x["item_type"]]["category"] != blocked_b.category]
    assert all(not x["in_any_zone"] for x in blocked_phys_b), f"Moving unmapped item entered bin! {blocked_phys_b}"
    assert all(x["in_expected_zone"] for x in normal_phys_b), f"Normal item failed after unmapped exc: {normal_phys_b}"
    assert res_b.exception_count >= 1 and any("unmapped_category_or_zone" in exc["reason"] for exc in res_b.exceptions)
    print(f"[PASS] moving_exc_unmapped_zone       | paused_cat={blocked_b.category} exc={res_b.exceptions}")

    return {
        "reinspection_failed": {"physical": phys_a, "exceptions": res_a.exceptions},
        "unmapped_zone": {"physical": phys_b, "exceptions": res_b.exceptions},
    }


def _run_moving_4items_4zones_demo(cfg_data: dict) -> dict:
    """Runs 4 distinct items into 4 packaging-color-matched baskets on a moving conveyor and records video."""
    specs_raw = [
        ("item_0_protein_bar", "protein_bar", 0.355, 0.06, -0.35, True),
        ("item_1_cookie_orange", "cookie_orange", 0.345, 0.22, 0.48, False),
        ("item_2_choco_tin", "choco_tin", 0.365, 0.38, -0.62, True),
        ("item_3_pork_can", "pork_can", 0.350, 0.54, 0.40, True),
    ]
    items_cfg = cfg_data["items"]
    l2c = cfg_data["label_to_category"]
    c2z = cfg_data["category_to_zone"]
    placements = tuple(
        ItemPlacementSpec(
            name=nm,
            item_type=it,
            model_xml=PROJECT_ROOT / items_cfg[it]["model_xml"],
            label_id=str(items_cfg[it]["label_id"]),
            category=str(l2c[items_cfg[it]["label_id"]]),
            sorting_zone=str(c2z[l2c[items_cfg[it]["label_id"]]]),
            init_x=float(ix),
            init_y=float(iy),
            init_yaw_rad=float(yaw),
            front_up=bool(fu),
            size_xyz_m=tuple(float(v) for v in items_cfg[it]["size_xyz_m"]),
        )
        for nm, it, ix, iy, yaw, fu in specs_raw
    )
    vy = -0.045
    model, data, cfg = _build_moving_scene(cfg_data, placements, belt_speed_y=vy, conveyor_half_len_y=0.72, seed=404)
    ctrl = MultiItemSortingController(model, data, cfg, cfg_data=cfg_data)

    frames = []
    r_vid = mujoco.Renderer(model, height=720, width=1280)
    last_cap = [-1.0]

    def on_step(d: mujoco.MjData) -> None:
        if float(d.time) - last_cap[0] >= 1.0 / 30.0 - 1e-9:
            last_cap[0] = float(d.time)
            r_vid.update_scene(d, camera="main_camera")
            frames.append(r_vid.render())

    res = ctrl.run_episode(frame_cb=on_step)
    phys = _evaluate_physical_placements(model, data, placements, cfg_data)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    vid_path = OUTPUTS_DIR / "multi_item_moving_4zones.mp4"
    imageio.mimsave(str(vid_path), frames, fps=30, macro_block_size=1)
    idxs = np.linspace(0, len(frames) - 1, 8, dtype=int)
    cols, rows = 4, 2
    cw, ch = 640, 360
    cs = Image.new("RGB", (cols * cw, rows * ch), (20, 20, 24))
    draw = ImageDraw.Draw(cs)
    for k, fi in enumerate(idxs):
        im = Image.fromarray(frames[fi]).resize((cw, ch), Image.Resampling.BILINEAR)
        x0, y0 = (k % cols) * cw, (k // cols) * ch
        cs.paste(im, (x0, y0))
        draw.text((x0 + 10, y0 + 10), f"t={fi/30.0:.1f}s", fill=(255, 240, 120))
    cs.save(OUTPUTS_DIR / "multi_item_moving_4zones_contact_sheet.png")

    assert all(x["in_expected_zone"] for x in phys), f"4-zone placement failed: {phys}"
    assert len({tuple(x["in_zones"]) for x in phys}) == 4, f"Expected 4 distinct baskets filled: {phys}"
    assert res.exception_count == 0, f"Unexpected exceptions: {res.exceptions}"
    print(
        f"[PASS] moving_4items_4zones_demo | vy_est={ctrl.belt_vy_est:+.4f} direct={res.direct_sorted_count} "
        f"flipped={res.flipped_sorted_count} baskets=4/4 | t={res.sim_duration_s:.1f}s -> {vid_path}"
    )
    return {
        "trial": "moving_4items_4zones_demo",
        "belt_speed_y": vy,
        "belt_vy_est": round(float(ctrl.belt_vy_est), 4),
        "direct_sorted": res.direct_sorted_count,
        "flipped_sorted": res.flipped_sorted_count,
        "video": str(vid_path),
        "physical_eval": phys,
    }


def main() -> None:
    cfg_data = load_scene_items_config()
    mixed_report = _run_moving_mixed_trials(cfg_data)
    demo4_report = _run_moving_4items_4zones_demo(cfg_data)
    exc_report = _run_moving_exception_tests(cfg_data)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "moving_mixed_and_flip_trials": mixed_report,
        "moving_4items_4zones_demo": demo4_report,
        "moving_exception_route_tests": exc_report,
    }
    out_json = OUTPUTS_DIR / "multi_item_moving_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL MOVING-CONVEYOR MULTI-ITEM CONTROLLER CHECKS PASSED! Report: {out_json}")


if __name__ == "__main__":
    main()
