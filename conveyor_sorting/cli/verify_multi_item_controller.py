"""End-to-end verification of Detect -> Flip -> Re-inspect -> Sort / Exception branches in randomized scenes."""

from __future__ import annotations

import json
import os

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from conveyor_sorting.paths import OUTPUTS_DIR
from conveyor_sorting.control.multi_item_controller import MultiItemEpisodeResult, MultiItemSortingController
from conveyor_sorting.simulation.multi_item_scene import MultiItemSortingScene, load_scene_items_config
from conveyor_sorting.simulation.scene_builder import ItemPlacementSpec


def _evaluate_physical_placements(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    placements: tuple[ItemPlacementSpec, ...],
    cfg_data: dict,
) -> list[dict]:
    """Checks physical final coordinates of every spawned item against all sorting zone cavities."""
    zones = cfg_data["sorting_zones"]
    out = []
    for p in placements:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{p.name}__{p.item_type}")
        pos = data.xpos[bid].copy()
        final_nz = float(data.xmat[bid].reshape(3, 3)[2, 2])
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
            "final_nz": round(final_nz, 4),
            "front_up_final": bool(final_nz > 0.70),
            "expected_zone": p.sorting_zone,
            "final_pos": [round(float(v), 4) for v in pos],
            "in_zones": in_zones,
            "in_expected_zone": (p.sorting_zone in in_zones),
            "in_any_zone": (len(in_zones) > 0),
        })
    return out


def _run_randomized_mixed_trials() -> dict:
    """Verifies Route 1 (front-up direct sort) & Route 2 (back-up flip -> re-inspect -> sort) in randomized scenes."""
    scene = MultiItemSortingScene(robot="litearm", belt_speed_y=0.0)
    cfg_data = scene.cfg_data

    # Test mixed randomized seeds (42 has front+back, 77 has front+back, plus dedicated all-front & all-back)
    trial_configs = [
        ("mixed_seed_42", 42, None, None),
        ("mixed_seed_77", 77, None, None),
        ("front_only_seed_101", 101, None, True),
        ("back_only_seed_102", 102, 3, False),
        ("regress_seed_201", 201, None, None),
        ("regress_seed_202", 202, None, None),
        ("regress_seed_203", 203, None, None),
        ("regress_seed_204", 204, None, None),
    ]

    trial_reports = []
    total_direct = 0
    total_flipped = 0

    for label, seed, n_items, force_front in trial_configs:
        st = scene.reset(seed=seed, num_items=n_items, force_front_up=force_front)
        ctrl = MultiItemSortingController(st.model, st.data, st.cfg, cfg_data=cfg_data)

        # Record frames for mixed_seed_42 to generate video + contact sheet
        frames = []
        r_vid = None
        last_cap = [-1.0]
        if label == "mixed_seed_42":
            r_vid = mujoco.Renderer(st.model, height=720, width=1280)

        def on_step(d: mujoco.MjData) -> None:
            if r_vid is not None and (float(d.time) - last_cap[0] >= 1.0 / 30.0 - 1e-9):
                last_cap[0] = float(d.time)
                r_vid.update_scene(d, camera="main_camera")
                frames.append(r_vid.render())

        res: MultiItemEpisodeResult = ctrl.run_episode(frame_cb=on_step if r_vid is not None else None)
        phys = _evaluate_physical_placements(st.model, st.data, st.placements, cfg_data)

        if frames:
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            vid_path = OUTPUTS_DIR / "multi_item_sorting_seed42.mp4"
            imageio.mimsave(str(vid_path), frames, fps=30, macro_block_size=1)
            # Contact sheet (8 keyframes)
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
            cs.save(OUTPUTS_DIR / "multi_item_controller_contact_sheet.png")

        all_in_expected = all(item["in_expected_zone"] for item in phys)
        assert all_in_expected, f"{label} physical placement failed: {phys}"
        assert res.exception_count == 0, f"{label} had unexpected exceptions: {res.exceptions}"
        assert all(r.placed_in_zone for r in res.records), f"{label} controller record mismatch: {res.records}"
        assert res.sorted_count == len(st.placements), f"{label} sorted_count mismatch: {res.sorted_count} vs {len(st.placements)}"

        total_direct += res.direct_sorted_count
        total_flipped += res.flipped_sorted_count
        row = {
            "trial": label,
            "seed": seed,
            "items": [p.item_type for p in st.placements],
            "front_up_flags": [p.front_up for p in st.placements],
            "direct_sorted": res.direct_sorted_count,
            "flipped_sorted": res.flipped_sorted_count,
            "exceptions": res.exception_count,
            "sim_duration_s": res.sim_duration_s,
            "physical_eval": phys,
        }
        trial_reports.append(row)
        print(
            f"[PASS] {label:22s} | direct={res.direct_sorted_count} flipped={res.flipped_sorted_count} "
            f"exc={res.exception_count} | t={res.sim_duration_s:.1f}s",
            flush=True,
        )

    assert total_direct >= 2, "Expected Route 1 (direct_sort) exercised"
    assert total_flipped >= 2, "Expected Route 2 (flipped_and_sorted) exercised"
    return {"trials": trial_reports, "total_direct_sorted": total_direct, "total_flipped_sorted": total_flipped}


def _run_exception_route_tests() -> dict:
    """Verifies Route 3: post-flip recognition failure & unmapped category do NOT enter any sorting zone."""
    scene = MultiItemSortingScene(robot="litearm", belt_speed_y=0.0)
    cfg_data = scene.cfg_data

    # Test 3A: Back-up item whose Label cannot be recognized even after 180-deg flip
    # (simulated by removing that item's template from matcher -> camera detects sticker or fails recognition)
    st_a = scene.reset(seed=102, num_items=2, force_front_up=False)
    ctrl_a = MultiItemSortingController(st_a.model, st_a.data, st_a.cfg, cfg_data=cfg_data)
    blocked_item = st_a.placements[0]
    # Remove template for blocked_item.label_id so post-flip camera re-inspection returns label_unrecognized
    ctrl_a.matcher.templates = [t for t in ctrl_a.matcher.templates if t["label_id"] != blocked_item.label_id]
    res_a = ctrl_a.run_episode()
    phys_a = _evaluate_physical_placements(st_a.model, st_a.data, st_a.placements, cfg_data)

    blocked_phys_a = [x for x in phys_a if x["name"] == blocked_item.name][0]
    other_phys_a = [x for x in phys_a if x["name"] != blocked_item.name]
    assert not blocked_phys_a["in_any_zone"], f"Exception item entered bin! {blocked_phys_a}"
    assert all(x["in_expected_zone"] for x in other_phys_a), f"Normal item failed while handling exception: {other_phys_a}"
    assert res_a.exception_count == 1 and "post_flip_" in res_a.exceptions[0]["reason"], f"Unexpected exceptions: {res_a.exceptions}"
    print(f"[PASS] exception_reinspection_failed | paused={blocked_item.item_type} in_any_zone={blocked_phys_a['in_any_zone']} reason={res_a.exceptions[0]['reason']}")

    # Test 3B: Back-up item whose flipped Label has no mapped sorting zone -> paused, does NOT enter any bin
    st_b = scene.reset(seed=105, num_items=2, force_front_up=False)
    unmapped_item = st_b.placements[0]
    c2z_broken = dict(cfg_data["category_to_zone"])
    c2z_broken.pop(unmapped_item.category, None)
    ctrl_b = MultiItemSortingController(st_b.model, st_b.data, st_b.cfg, cfg_data=cfg_data, category_to_zone=c2z_broken)
    res_b = ctrl_b.run_episode()
    phys_b = _evaluate_physical_placements(st_b.model, st_b.data, st_b.placements, cfg_data)

    blocked_phys_b = [x for x in phys_b if x["category"] == unmapped_item.category] if "category" in phys_b[0] else [
        x for x in phys_b if cfg_data["items"][x["item_type"]]["category"] == unmapped_item.category
    ]
    assert all(not x["in_any_zone"] for x in blocked_phys_b), f"Unmapped category item entered bin! {blocked_phys_b}"
    assert res_b.exception_count >= 1 and any(
        "unmapped_category_or_zone" in exc["reason"] for exc in res_b.exceptions
    ), f"Expected unmapped_category_or_zone exception: {res_b.exceptions}"
    print(f"[PASS] exception_unmapped_zone       | paused_cat={unmapped_item.category} exc={res_b.exceptions}")

    # Test 3C: Mid-transit grasp loss -> controller must detect drop, abort placement, and enter exception flow
    st_c = scene.reset(seed=202, num_items=3, force_front_up=True)
    ctrl_c = MultiItemSortingController(st_c.model, st_c.data, st_c.cfg, cfg_data=cfg_data)
    orig_exec = ctrl_c._execute_planned_transit
    slip_triggered = [False]

    def slip_during_first_transit(wp_qs, duration_s, finger_target, frame_cb=None):
        if not slip_triggered[0]:
            slip_triggered[0] = True
            return orig_exec(wp_qs, duration_s, ctrl_c.finger_open, frame_cb=frame_cb)
        return orig_exec(wp_qs, duration_s, finger_target, frame_cb=frame_cb)

    ctrl_c._execute_planned_transit = slip_during_first_transit
    res_c = ctrl_c.run_episode()
    phys_c = _evaluate_physical_placements(st_c.model, st_c.data, st_c.placements, cfg_data)
    dropped_recs = [r for r in res_c.records if r.route == "exception" and "transit_grasp_lost" in r.exception_reason]
    assert len(dropped_recs) == 1 and not dropped_recs[0].placed_in_zone, f"Transit drop not caught cleanly: {res_c.records}"
    assert sum(1 for x in phys_c if not x["in_any_zone"]) == 1, f"Dropped item should stay outside all bins: {phys_c}"
    assert sum(1 for x in phys_c if x["in_expected_zone"]) == 2, f"Other 2 items should still sort cleanly: {phys_c}"
    print(f"[PASS] exception_transit_grasp_lost  | exc={res_c.exceptions}")

    # Render snapshot of final exception state (item paused on belt, not in bins)
    r_exc = mujoco.Renderer(st_a.model, height=540, width=960)
    r_exc.update_scene(st_a.data, camera="main_camera")
    img_m = r_exc.render()
    r_exc_o = mujoco.Renderer(st_a.model, height=540, width=720)
    r_exc_o.update_scene(st_a.data, camera="overhead_camera")
    img_o = r_exc_o.render()
    exc_sheet = Image.new("RGB", (960 + 720, 540), (20, 20, 24))
    exc_sheet.paste(Image.fromarray(img_m), (0, 0))
    exc_sheet.paste(Image.fromarray(img_o), (960, 0))
    d_draw = ImageDraw.Draw(exc_sheet)
    d_draw.text((16, 16), f"Route 3 Exception: {blocked_item.item_type} flipped & paused on belt ({res_a.exceptions[0]['reason']})", fill=(255, 160, 120))
    exc_sheet.save(OUTPUTS_DIR / "multi_item_exception_state.png")

    return {
        "reinspection_failed_test": {"item": blocked_item.item_type, "in_any_zone": blocked_phys_a["in_any_zone"], "exceptions": res_a.exceptions},
        "unmapped_zone_test": {"unmapped_category": unmapped_item.category, "exceptions": res_b.exceptions},
        "transit_grasp_lost_test": {"exceptions": res_c.exceptions, "phys": phys_c},
    }


def main() -> int:
    mixed_report = _run_randomized_mixed_trials()
    exc_report = _run_exception_route_tests()

    report = {"route_1_and_2": mixed_report, "route_3_exception": exc_report}
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUTS_DIR / "multi_item_controller_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL 3 CONTROLLER ROUTES VERIFIED! Report saved to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
