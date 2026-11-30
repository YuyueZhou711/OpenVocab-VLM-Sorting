"""Zero-shot generalization evaluation of frozen MultiItemSortingController on 5 new irregular SimReady items."""

from __future__ import annotations

import json
import os

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from conveyor_sorting.paths import OUTPUTS_DIR, PROJECT_ROOT
from conveyor_sorting.control.multi_item_controller import MultiItemSortingController
from conveyor_sorting.simulation.multi_item_scene import build_sorting_zones, load_scene_items_config
from conveyor_sorting.simulation.scene_builder import ItemPlacementSpec, SceneConfig, build_sorting_scene

IRREGULAR_ITEMS = ("boxed_drink", "banana", "mango", "onion", "potato")


def _build_scene_for_specs(
    cfg_data: dict,
    specs: tuple[ItemPlacementSpec, ...],
    belt_speed_y: float = 0.0,
    conveyor_half_len_y: float = 0.56,
    seed: int = 900,
) -> tuple[mujoco.MjModel, mujoco.MjData, SceneConfig]:
    conv = cfg_data["conveyor"]
    zones = build_sorting_zones(cfg_data)
    sc_cfg = SceneConfig(
        conveyor_x=float(conv["x"]),
        conveyor_half_len_y=float(conveyor_half_len_y),
        conveyor_half_width_x=float(conv["half_width_x"]),
        conveyor_top_z=float(conv["top_z"]),
        belt_speed_y=float(belt_speed_y),
        robot="litearm",
        items=specs,
        sorting_zones=zones,
        seed=seed,
    )
    spec, sc_cfg = build_sorting_scene(sc_cfg)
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
    return model, data, sc_cfg


def _make_spec(cfg_data: dict, name: str, item_type: str, x: float, y: float, yaw: float, front_up: bool) -> ItemPlacementSpec:
    meta = cfg_data["items"][item_type]
    lbl = str(meta["label_id"])
    cat = str(cfg_data["label_to_category"][lbl])
    zone = str(cfg_data["category_to_zone"][cat])
    return ItemPlacementSpec(
        name=name,
        item_type=item_type,
        model_xml=PROJECT_ROOT / meta["model_xml"],
        label_id=lbl,
        category=cat,
        sorting_zone=zone,
        init_x=float(x),
        init_y=float(y),
        init_yaw_rad=float(yaw),
        front_up=bool(front_up),
        size_xyz_m=tuple(float(v) for v in meta["size_xyz_m"]),
    )


def _eval_physical(model: mujoco.MjModel, data: mujoco.MjData, specs: tuple[ItemPlacementSpec, ...], cfg_data: dict) -> list[dict]:
    zones = cfg_data["sorting_zones"]
    out = []
    for p in specs:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{p.name}__{p.item_type}")
        pos = data.xpos[bid].copy()
        in_zones = []
        for zname, zmeta in zones.items():
            cx, cy = [float(v) for v in zmeta["center_xy"]]
            hx = float(zmeta["size_xy"][0]) * 0.5 - float(zmeta["wall_t"])
            hy = float(zmeta["size_xy"][1]) * 0.5 - float(zmeta["wall_t"])
            if (cx - hx <= pos[0] <= cx + hx) and (cy - hy <= pos[1] <= cy + hy) and (0.0 <= pos[2] <= 0.11):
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


def run_per_item_trials(cfg_data: dict) -> list[dict]:
    """Tests each irregular item individually on stationary belt in both front_up=True and front_up=False."""
    conv_x = float(cfg_data["conveyor"]["x"])
    results = []
    for idx, itype in enumerate(IRREGULAR_ITEMS):
        for front_up in (True, False):
            yaw = 0.45 if front_up else -0.52
            spec = _make_spec(cfg_data, f"irr_{itype}_{'f' if front_up else 'b'}", itype, conv_x, 0.03, yaw, front_up)
            model, data, sc_cfg = _build_scene_for_specs(cfg_data, (spec,), belt_speed_y=0.0, seed=910 + idx)
            ctrl = MultiItemSortingController(model, data, sc_cfg, cfg_data=cfg_data)
            res = ctrl.run_episode()
            phys = _eval_physical(model, data, (spec,), cfg_data)[0]
            rec = res.records[0] if res.records else None
            row = {
                "item_type": itype,
                "front_up_init": front_up,
                "yaw_rad": yaw,
                "route": rec.route if rec else "none",
                "detected_initial_label": rec.initial_label_id if rec else None,
                "final_label": rec.final_label_id if rec else None,
                "flipped_attempted": rec.flipped_attempted if rec else False,
                "flip_succeeded": rec.flip_succeeded if rec else False,
                "placed_in_zone_ctrl": rec.placed_in_zone if rec else False,
                "exception_reason": rec.exception_reason if rec else "",
                "in_expected_zone_phys": phys["in_expected_zone"],
                "in_zones_phys": phys["in_zones"],
                "final_pos": phys["final_pos"],
                "duration_s": res.sim_duration_s,
            }
            results.append(row)
            status = "PASS" if phys["in_expected_zone"] else "FAIL"
            print(
                f"[{status}] single | {itype:12s} front={str(front_up):5s} | route={row['route']:18s} "
                f"init_lbl={str(row['detected_initial_label']):10s} final_lbl={str(row['final_label']):10s} "
                f"in_bin={phys['in_expected_zone']} exc={row['exception_reason']}",
                flush=True,
            )
    return results


def run_batch_moving_demo(cfg_data: dict) -> dict:
    """Tests all 5 irregular items across two moving-conveyor episodes (front_up mixed) and records video."""
    conv_x = float(cfg_data["conveyor"]["x"])
    batches = [
        (
            "moving_irregular_batch1",
            [
                ("b1_boxed_drink", "boxed_drink", conv_x - 0.01, 0.12, 0.42, True),
                ("b1_banana", "banana", conv_x + 0.01, 0.31, -0.55, True),
                ("b1_mango", "mango", conv_x, 0.50, 0.68, True),
            ],
            True,
        ),
        (
            "moving_irregular_batch2",
            [
                ("b2_onion", "onion", conv_x - 0.01, 0.14, -0.40, True),
                ("b2_potato", "potato", conv_x + 0.01, 0.34, 0.50, True),
                ("b2_mango_back", "mango", conv_x, 0.54, -0.35, False),
            ],
            False,
        ),
    ]
    all_frames = []
    batch_reports = []
    for label, raw_specs, record_vid in batches:
        specs = tuple(_make_spec(cfg_data, nm, it, ix, iy, yaw, fu) for nm, it, ix, iy, yaw, fu in raw_specs)
        vy = -0.040
        model, data, sc_cfg = _build_scene_for_specs(cfg_data, specs, belt_speed_y=vy, conveyor_half_len_y=0.72, seed=950)
        ctrl = MultiItemSortingController(model, data, sc_cfg, cfg_data=cfg_data)
        frames = []
        r_vid = mujoco.Renderer(model, height=720, width=1280)
        last_cap = [-1.0]

        def on_step(d: mujoco.MjData) -> None:
            if float(d.time) - last_cap[0] >= 1.0 / 30.0 - 1e-9:
                last_cap[0] = float(d.time)
                r_vid.update_scene(d, camera="main_camera")
                frames.append(r_vid.render())

        res = ctrl.run_episode(frame_cb=on_step)
        r_vid.close()
        all_frames.extend(frames)
        phys = _eval_physical(model, data, specs, cfg_data)
        n_ok = sum(1 for x in phys if x["in_expected_zone"])
        print(
            f"[BATCH] {label:24s} | sorted={n_ok}/{len(specs)} vy_est={ctrl.belt_vy_est:+.4f} "
            f"direct={res.direct_sorted_count} flipped={res.flipped_sorted_count} exc={res.exception_count}",
            flush=True,
        )
        batch_reports.append({
            "batch": label,
            "sorted_phys": n_ok,
            "total": len(specs),
            "belt_vy_est": round(float(ctrl.belt_vy_est), 4),
            "direct_sorted": res.direct_sorted_count,
            "flipped_sorted": res.flipped_sorted_count,
            "exceptions": res.exceptions,
            "physical_eval": phys,
        })

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if all_frames:
        vid_path = OUTPUTS_DIR / "irregular_generalization.mp4"
        imageio.mimsave(str(vid_path), all_frames, fps=30, macro_block_size=1)
        idxs = np.linspace(0, len(all_frames) - 1, 8, dtype=int)
        cols, rows = 4, 2
        cw, ch = 640, 360
        cs = Image.new("RGB", (cols * cw, rows * ch), (20, 20, 24))
        draw = ImageDraw.Draw(cs)
        for k, fi in enumerate(idxs):
            im = Image.fromarray(all_frames[fi]).resize((cw, ch), Image.Resampling.BILINEAR)
            x0, y0 = (k % cols) * cw, (k // cols) * ch
            cs.paste(im, (x0, y0))
            draw.text((x0 + 10, y0 + 10), f"t={fi/30.0:.1f}s", fill=(255, 240, 120))
        cs.save(OUTPUTS_DIR / "irregular_generalization_contact_sheet.png")

    return {"batches": batch_reports}


def main() -> int:
    cfg_data = load_scene_items_config()
    single = run_per_item_trials(cfg_data)
    moving = run_batch_moving_demo(cfg_data)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUTS_DIR / "irregular_generalization_results.json"
    summary = {
        "single_item_stationary": single,
        "moving_conveyor_batches": moving,
        "single_pass_front": sum(1 for r in single if r["front_up_init"] and r["in_expected_zone_phys"]),
        "single_total_front": sum(1 for r in single if r["front_up_init"]),
        "single_pass_back": sum(1 for r in single if (not r["front_up_init"]) and r["in_expected_zone_phys"]),
        "single_total_back": sum(1 for r in single if not r["front_up_init"]),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nIrregular generalization benchmark complete! Saved to {out_json}")
    print(
        f"Front-up direct sort: {summary['single_pass_front']}/{summary['single_total_front']} | "
        f"Back-up flip+sort: {summary['single_pass_back']}/{summary['single_total_back']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
