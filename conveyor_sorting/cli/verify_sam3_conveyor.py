"""End-to-end MuJoCo verification for Thor SAM 3 sticker-free conveyor sorting.

Exercises all three controller routes against live Jetson Thor SAM 3 perception:
- Route 1 (direct_sort): natural appearance items (banana, mango, onion, potato,
  protein_bar, boxed_drink, pork_can, tomato_can, front cookie/tin/brownie).
- Route 2 (flipped_and_sorted): upside-down items whose undersides lack
  distinctive features (cookie_orange back, choco_tin back), forcing 180-deg
  flip -> SAM 3 re-inspection -> sorting.
- Route 3 (exception): template/concept removal -> post-flip recognition fails
  safely without entering any sorting bin.
- Moving conveyor 4-zone test (vy=-0.045 m/s) with visual contact sheet output.
"""

from __future__ import annotations

import json
import os

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from conveyor_sorting.cli.verify_multi_item_controller import _evaluate_physical_placements
from conveyor_sorting.cli.verify_multi_item_moving import _build_moving_scene
from conveyor_sorting.control.multi_item_controller import MultiItemSortingController
from conveyor_sorting.paths import OUTPUTS_DIR, PROJECT_ROOT
from conveyor_sorting.simulation.multi_item_scene import MultiItemSortingScene, load_scene_items_config
from conveyor_sorting.simulation.scene_builder import ItemPlacementSpec


def _spec_for(cfg_data: dict, item_type: str, y_m: float, yaw: float = 0.0, front_up: bool = True, x_m: float | None = None, name_prefix: str = "sam3") -> ItemPlacementSpec:
    meta = cfg_data["items"][item_type]
    lbl = str(meta["label_id"])
    cat = str(cfg_data["label_to_category"][lbl])
    zone = str(cfg_data["category_to_zone"][cat])
    bx = float(cfg_data["conveyor"]["x"]) if x_m is None else float(x_m)
    return ItemPlacementSpec(
        name=f"{name_prefix}_{item_type}",
        item_type=item_type,
        model_xml=PROJECT_ROOT / meta["model_xml"],
        label_id=lbl,
        category=cat,
        sorting_zone=zone,
        init_x=bx,
        init_y=float(y_m),
        init_yaw_rad=float(yaw),
        front_up=bool(front_up),
        size_xyz_m=tuple(float(v) for v in meta["size_xyz_m"]),
    )


def main() -> int:
    cfg_data = load_scene_items_config()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # 1. Stationary randomized mixed seeds (Route 1 + 2 natural appearance & strict orientation)
    asymmetric_items = {
        "boxed_drink",
        "brownie_box",
        "choco_tin",
        "cookie_brown",
        "cookie_orange",
        "pork_can",
        "protein_bar",
    }
    scene = MultiItemSortingScene(robot="litearm", belt_speed_y=0.0)
    stat_trials = []
    for tag, seed, n_items, force_front in [
        ("seed_42", 42, None, None),
        ("seed_77", 77, None, None),
        ("seed_102_back", 102, 3, False),
    ]:
        st = scene.reset(seed=seed, num_items=n_items, force_front_up=force_front)
        ctrl = MultiItemSortingController(st.model, st.data, st.cfg, cfg_data=cfg_data)
        res = ctrl.run_episode()
        phys = _evaluate_physical_placements(st.model, st.data, st.placements, cfg_data)
        assert all(x["in_expected_zone"] for x in phys), f"{tag} failed zone check: {phys} | records={res.records} | exc={res.exceptions}"
        assert res.exception_count == 0, f"{tag} unexpected exceptions: {res.exceptions}"
        for x in phys:
            if x["item_type"] in asymmetric_items:
                assert x["final_nz"] > 0.70, f"{tag} asymmetric item not front-up! {x}"
        stat_trials.append({
            "trial": tag,
            "items": [p.item_type for p in st.placements],
            "front_up": [p.front_up for p in st.placements],
            "final_nz": [x["final_nz"] for x in phys],
            "direct": res.direct_sorted_count,
            "flipped": res.flipped_sorted_count,
            "duration_s": round(res.sim_duration_s, 2),
        })
        print(
            f"[PASS] {tag:16s} | items={[p.item_type for p in st.placements]} "
            f"direct={res.direct_sorted_count} flipped={res.flipped_sorted_count} "
            f"nz={[x['final_nz'] for x in phys]}",
            flush=True,
        )
    report["stationary_seeds"] = stat_trials

    # 2. Explicit Route 2 Flip->Reinspect->Sort on upside-down items (must flip ALL back-up asymmetric items)
    p_flip = (
        _spec_for(cfg_data, "cookie_orange", -0.10, yaw=0.25, front_up=False, name_prefix="r2"),
        _spec_for(cfg_data, "choco_tin", 0.14, yaw=-0.20, front_up=False, name_prefix="r2"),
    )
    m_f, d_f, c_f = _build_moving_scene(cfg_data, p_flip, belt_speed_y=0.0, seed=1)
    ctrl_f = MultiItemSortingController(m_f, d_f, c_f, cfg_data=cfg_data)
    res_f = ctrl_f.run_episode()
    phys_f = _evaluate_physical_placements(m_f, d_f, p_flip, cfg_data)
    assert all(x["in_expected_zone"] for x in phys_f), f"Route 2 flip failed: {phys_f}"
    assert res_f.direct_sorted_count == 0 and res_f.flipped_sorted_count == 2, (
        f"Expected 0 direct & 2 flipped_and_sorted: {res_f}"
    )
    assert all(x["final_nz"] > 0.85 for x in phys_f), f"Flipped items did not land front-up: {phys_f}"
    report["route2_flip"] = {
        "direct": res_f.direct_sorted_count,
        "flipped": res_f.flipped_sorted_count,
        "phys": phys_f,
    }
    print(
        f"[PASS] route2_flip      | direct={res_f.direct_sorted_count} flipped={res_f.flipped_sorted_count} "
        f"nz={[x['final_nz'] for x in phys_f]}",
        flush=True,
    )

    # 3. Route 3 Exception: remove cookie_orange concept -> must NOT enter any sorting zone
    p_exc = (
        _spec_for(cfg_data, "cookie_orange", -0.10, yaw=0.0, front_up=False, name_prefix="r3"),
        _spec_for(cfg_data, "potato", 0.14, yaw=0.2, front_up=True, name_prefix="r3"),
    )
    m_e, d_e, c_e = _build_moving_scene(cfg_data, p_exc, belt_speed_y=0.0, seed=2)
    ctrl_e = MultiItemSortingController(m_e, d_e, c_e, cfg_data=cfg_data)
    ctrl_e.matcher.templates = [t for t in ctrl_e.matcher.templates if t["label_id"] != "LBL-CK-01"]
    res_e = ctrl_e.run_episode()
    phys_e = _evaluate_physical_placements(m_e, d_e, p_exc, cfg_data)
    exc_item = [x for x in phys_e if x["item_type"] == "cookie_orange"][0]
    ok_item = [x for x in phys_e if x["item_type"] == "potato"][0]
    assert not exc_item["in_any_zone"], f"Blocked item entered zone! {exc_item}"
    assert ok_item["in_expected_zone"], f"Valid potato failed during exception handling: {ok_item}"
    assert res_e.exception_count >= 1, f"Expected exception record: {res_e}"
    report["route3_exception"] = {"blocked": exc_item, "other": ok_item, "exceptions": res_e.exceptions}
    print(f"[PASS] route3_exception | blocked={exc_item['item_type']} in_any_zone={exc_item['in_any_zone']} other_ok={ok_item['in_expected_zone']}", flush=True)

    # 4. Moving-conveyor 4-zone episode + video + contact sheet
    p_mv = (
        _spec_for(cfg_data, "protein_bar", 0.06, yaw=-0.35, front_up=True, x_m=0.355, name_prefix="mv0"),
        _spec_for(cfg_data, "cookie_orange", 0.22, yaw=0.48, front_up=False, x_m=0.345, name_prefix="mv1"),
        _spec_for(cfg_data, "choco_tin", 0.38, yaw=-0.62, front_up=True, x_m=0.365, name_prefix="mv2"),
        _spec_for(cfg_data, "pork_can", 0.54, yaw=0.40, front_up=True, x_m=0.350, name_prefix="mv3"),
    )
    vy = -0.045
    m_m, d_m, c_m = _build_moving_scene(cfg_data, p_mv, belt_speed_y=vy, conveyor_half_len_y=0.72, seed=404)
    ctrl_m = MultiItemSortingController(m_m, d_m, c_m, cfg_data=cfg_data)
    frames = []
    r_vid = mujoco.Renderer(m_m, height=720, width=1280)
    last_cap = [-1.0]

    def on_step(d: mujoco.MjData) -> None:
        if float(d.time) - last_cap[0] >= 1.0 / 30.0 - 1e-9:
            last_cap[0] = float(d.time)
            r_vid.update_scene(d, camera="main_camera")
            frames.append(r_vid.render())

    res_m = ctrl_m.run_episode(frame_cb=on_step)
    r_vid.close()
    phys_m = _evaluate_physical_placements(m_m, d_m, p_mv, cfg_data)

    vid_path = OUTPUTS_DIR / "sam3_moving_4zones.mp4"
    imageio.mimsave(str(vid_path), frames, fps=30, macro_block_size=1)
    idxs = np.linspace(0, len(frames) - 1, 8, dtype=int)
    cs = Image.new("RGB", (4 * 640, 2 * 360), (20, 20, 24))
    draw = ImageDraw.Draw(cs)
    for k, fi in enumerate(idxs):
        im = Image.fromarray(frames[fi]).resize((640, 360), Image.Resampling.BILINEAR)
        x0, y0 = (k % 4) * 640, (k // 4) * 360
        cs.paste(im, (x0, y0))
        draw.text((x0 + 10, y0 + 10), f"t={fi/30.0:.1f}s", fill=(255, 240, 120))
    sheet_path = OUTPUTS_DIR / "sam3_moving_4zones_contact_sheet.png"
    cs.save(sheet_path)

    assert abs(ctrl_m.belt_vy_est - vy) < 0.008, f"Bad vy est: {ctrl_m.belt_vy_est} vs {vy}"
    assert all(x["in_expected_zone"] for x in phys_m), f"Moving 4-zone failed: {phys_m}"
    assert len({tuple(x["in_zones"]) for x in phys_m}) == 4, f"Expected 4 distinct zones: {phys_m}"
    assert res_m.direct_sorted_count == 3 and res_m.flipped_sorted_count == 1, (
        f"Expected 3 direct (front-up) + 1 flipped (back-up cookie_orange): "
        f"direct={res_m.direct_sorted_count} flipped={res_m.flipped_sorted_count} records={res_m.records}"
    )
    assert all(x["final_nz"] > 0.85 for x in phys_m), f"Moving 4-zone items not all front-up! {phys_m}"
    report["moving_4zones"] = {
        "vy_est": round(float(ctrl_m.belt_vy_est), 4),
        "direct": res_m.direct_sorted_count,
        "flipped": res_m.flipped_sorted_count,
        "video": str(vid_path),
        "sheet": str(sheet_path),
        "phys": phys_m,
    }
    print(
        f"[PASS] moving_4zones    | vy_est={ctrl_m.belt_vy_est:+.4f} "
        f"direct={res_m.direct_sorted_count} flipped={res_m.flipped_sorted_count} "
        f"baskets=4/4 nz={[x['final_nz'] for x in phys_m]}",
        flush=True,
    )

    out_json = OUTPUTS_DIR / "sam3_verification_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"ALL SAM 3 CONVEYOR CHECKS PASSED -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
