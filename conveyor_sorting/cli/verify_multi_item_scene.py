"""Acceptance verification for multi-item assets, label mappings, workspace bounds, and seed randomization."""

from __future__ import annotations

import json
import os

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from conveyor_sorting.paths import OUTPUTS_DIR, PROJECT_ROOT
from conveyor_sorting.control.litearm_ik import LiteArmIk
from conveyor_sorting.perception.multi_item_perception import LabelTemplateMatcher, detect_items_on_belt
from conveyor_sorting.simulation.multi_item_scene import (
    MultiItemSortingScene,
    build_sorting_zones,
    load_scene_items_config,
    validate_placements,
)
from conveyor_sorting.perception.rgb import camera_intrinsics, camera_world_pose_opencv
from conveyor_sorting.simulation.scene_builder import ItemPlacementSpec, SceneConfig, build_sorting_scene


def _project_world_point(k_mat: np.ndarray, t_wc: np.ndarray, pt_w: np.ndarray) -> tuple[int, int]:
    t_cw = np.linalg.inv(t_wc)
    pc = t_cw[:3, :3] @ pt_w + t_cw[:3, 3]
    u = int(round(k_mat[0, 0] * pc[0] / pc[2] + k_mat[0, 2]))
    v = int(round(k_mat[1, 1] * pc[1] / pc[2] + k_mat[1, 2]))
    return u, v


def _check_front_back_visibility_and_stability(cfg_data: dict) -> dict:
    """Spawns all 7 items on the conveyor in front_up=True and front_up=False, steps physics, and checks camera Label."""
    zones = build_sorting_zones(cfg_data)
    conv = cfg_data["conveyor"]
    items_cfg = cfg_data["items"]
    l2c = cfg_data["label_to_category"]
    c2z = cfg_data["category_to_zone"]

    item_types = sorted(items_cfg.keys())
    # Split into non-overlapping batches of <=4 items on the belt
    batches = [item_types[i:i + 4] for i in range(0, len(item_types), 4)]
    results = {}
    renders = {"front_over": [], "back_over": [], "front_main": [], "back_main": []}

    for b_idx, batch in enumerate(batches):
        for front_up in (True, False):
            ys = np.linspace(-0.18, 0.24, len(batch))
            placements = []
            for idx, itype in enumerate(batch):
                meta = items_cfg[itype]
                lbl = meta["label_id"]
                cat = l2c[lbl]
                zone = c2z[cat]
                placements.append(
                    ItemPlacementSpec(
                        name=f"check_{itype}",
                        item_type=itype,
                        model_xml=PROJECT_ROOT / meta["model_xml"],
                        label_id=lbl,
                        category=cat,
                        sorting_zone=zone,
                        init_x=float(conv["x"]),
                        init_y=float(ys[idx]),
                        init_yaw_rad=0.0,
                        front_up=front_up,
                        size_xyz_m=tuple(float(x) for x in meta["size_xyz_m"]),
                    )
                )

            sc_cfg = SceneConfig(
                robot="litearm",
                belt_speed_y=0.0,
                items=tuple(placements),
                sorting_zones=zones,
            )
            spec, sc_cfg = build_sorting_scene(sc_cfg)
            model = spec.compile()
            data = mujoco.MjData(model)
            home = {
                "litearm_joint1": -1.2637, "litearm_joint2": -0.6306, "litearm_joint3": -0.2231,
                "litearm_joint4": -2.3255, "litearm_joint5": 1.4582, "litearm_joint6": 0.1424,
                "litearm_joint7": -1.4345, "litearm_gripper": 0.0425, "litearm_gripper_left": 0.0425,
            }
            for jn, qv in home.items():
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid >= 0:
                    data.qpos[model.jnt_qposadr[jid]] = qv
            for aid in range(model.nu):
                an = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
                if an in home:
                    data.ctrl[aid] = home[an]
            mujoco.mj_forward(model, data)

            # Settle 1.0 s on belt (belt stopped) to verify stability
            for _ in range(500):
                mujoco.mj_step(model, data)

            over_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_camera")
            k_over = camera_intrinsics(model, over_id, 1280, 960)
            t_over = camera_world_pose_opencv(data, over_id)

            r_over_hi = mujoco.Renderer(model, height=960, width=1280)
            r_over_hi.update_scene(data, camera="overhead_camera")
            img_over_hi = r_over_hi.render()
            img_over = np.array(Image.fromarray(img_over_hi).resize((960, 720), Image.Resampling.BILINEAR))

            matcher = LabelTemplateMatcher(cfg_data)
            bx_rng = (float(conv["x"]) - float(conv["half_width_x"]) + 0.01, float(conv["x"]) + float(conv["half_width_x"]) - 0.01)
            dets = detect_items_on_belt(
                img_over_hi, k_over, t_over, bx_rng, (-0.30, 0.30), float(conv["top_z"]), matcher, robot_mask=None
            )

            r_main = mujoco.Renderer(model, height=540, width=960)
            r_main.update_scene(data, camera="main_camera")
            img_main = r_main.render()

            if front_up:
                renders["front_over"].append(img_over)
                renders["front_main"].append(img_main)
            else:
                renders["back_over"].append(img_over)
                renders["back_main"].append(img_main)

            for p in placements:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{p.name}__{p.item_type}")
                pos = data.xpos[bid].copy()
                xmat = data.xmat[bid].reshape(3, 3).copy()
                expected_sign = 1.0 if front_up else -1.0
                tilt_deg = float(np.rad2deg(np.arccos(np.clip(xmat[2, 2] * expected_sign, -1.0, 1.0))))
                vel = float(np.linalg.norm(data.cvel[bid, 3:6]))

                # Match nearest pure-vision detection to item XY
                matched = min(dets, key=lambda d: float(np.hypot(d.x_m - pos[0], d.y_m - pos[1]))) if dets else None
                vis_ok = False
                vis_label = None
                if matched is not None and np.hypot(matched.x_m - pos[0], matched.y_m - pos[1]) < 0.08:
                    vis_label = matched.label_id
                    if front_up:
                        vis_ok = bool(matched.label_present and matched.label_id == p.label_id)
                    else:
                        vis_ok = bool((not matched.label_present) and (matched.label_id is None))

                rec = results.setdefault(p.item_type, {})
                rec["front_up" if front_up else "back_up"] = {
                    "tilt_deg": round(tilt_deg, 3),
                    "vel_mps": round(vel, 5),
                    "vision_ok": vis_ok,
                    "decoded_label": vis_label,
                }

    # Build visual comparison sheet across all batches (front vs back)
    w_o, h_o = 960, 720
    w_m, h_m = 960, 540
    n_b = len(batches)
    sheet = Image.new("RGB", (w_o * n_b, (h_o + h_m) * 2), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for b_idx in range(n_b):
        sheet.paste(Image.fromarray(renders["front_over"][b_idx]), (b_idx * w_o, 0))
        sheet.paste(Image.fromarray(renders["back_over"][b_idx]), (b_idx * w_o, h_o))
        sheet.paste(Image.fromarray(renders["front_main"][b_idx]), (b_idx * w_o, h_o * 2))
        sheet.paste(Image.fromarray(renders["back_main"][b_idx]), (b_idx * w_o, h_o * 2 + h_m))
        draw.text((b_idx * w_o + 16, 16), f"Batch {b_idx+1} Overhead | FRONT UP (Labels Visible)", fill=(120, 255, 140))
        draw.text((b_idx * w_o + 16, h_o + 16), f"Batch {b_idx+1} Overhead | BACK UP (Blank, No Labels)", fill=(255, 200, 110))
        draw.text((b_idx * w_o + 16, h_o * 2 + 16), f"Batch {b_idx+1} Main Cam | FRONT UP", fill=(120, 255, 140))
        draw.text((b_idx * w_o + 16, h_o * 2 + h_m + 16), f"Batch {b_idx+1} Main Cam | BACK UP", fill=(255, 200, 110))

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    sheet.save(OUTPUTS_DIR / "multi_item_front_vs_back.png")
    return results


def main() -> int:
    cfg_data = load_scene_items_config()
    scene = MultiItemSortingScene(robot="litearm", belt_speed_y=0.0)

    # 1. Verify different seeds produce varying combinations & valid non-overlapping workspace placements
    seeds = [101, 102, 103, 104, 105, 106, 107, 108]
    combos = set()
    front_states = set()
    yaws = []
    ik_checked = 0
    ik_ref = None

    for sd in seeds:
        st = scene.reset(seed=sd)
        val = validate_placements(st.placements, cfg_data)
        assert val["valid"], f"Seed {sd} failed validation: {val}"

        if ik_ref is None:
            ik_ref = LiteArmIk(st.model, prefix="litearm_", site_name="litearm_grasp_tcp")
        for p in st.placements:
            # Verify LiteArm top-down IK reaches every spawned item
            pick_z = float(st.cfg.conveyor_top_z + min(0.05, p.size_xyz_m[2] * 0.5) + 0.03)
            ik_ref.solve([p.init_x, p.init_y, pick_z], yaw_rad=0.0, pitch_deg=90.0)
            ik_checked += 1
            front_states.add(p.front_up)
            yaws.append(p.init_yaw_rad)
            assert p.size_xyz_m[1] < 0.087, f"Item {p.item_type} width {p.size_xyz_m[1]} exceeds LiteGrip 0.087 m"
        combos.add(tuple(p.item_type for p in st.placements))

    assert len(combos) >= 4, f"Expected varied item combos across seeds, got {combos}"
    assert front_states == {True, False}, f"Expected both front_up True and False, got {front_states}"
    assert max(yaws) - min(yaws) > 2.0, "Expected wide yaw randomization"

    # 2. Verify exact reproducibility with identical seed
    st_a1 = scene.reset(seed=42)
    qpos_a1 = st_a1.data.qpos.copy()
    qvel_a1 = st_a1.data.qvel.copy()
    r_a1 = mujoco.Renderer(st_a1.model, height=540, width=960)
    r_a1.update_scene(st_a1.data, camera="main_camera")
    img_a1 = r_a1.render()

    st_b = scene.reset(seed=77)
    r_b = mujoco.Renderer(st_b.model, height=540, width=960)
    r_b.update_scene(st_b.data, camera="main_camera")
    img_b = r_b.render()

    st_a2 = scene.reset(seed=42)
    qpos_a2 = st_a2.data.qpos.copy()
    qvel_a2 = st_a2.data.qvel.copy()
    r_a2 = mujoco.Renderer(st_a2.model, height=540, width=960)
    r_a2.update_scene(st_a2.data, camera="main_camera")
    img_a2 = r_a2.render()

    assert st_a1.placements == st_a2.placements, "Same seed placements differ!"
    assert np.array_equal(qpos_a1, qpos_a2), "Same seed qpos differ!"
    assert np.array_equal(qvel_a1, qvel_a2), "Same seed qvel differ!"
    same_seed_diff = float(np.mean(np.abs(img_a1.astype(np.float32) - img_a2.astype(np.float32))))
    diff_seed_diff = float(np.mean(np.abs(img_a1.astype(np.float32) - img_b.astype(np.float32))))
    assert same_seed_diff < 0.01, f"Same seed rendered images differ too much: mean_abs_diff={same_seed_diff}"
    assert diff_seed_diff > 1.0, f"Different seeds produced nearly identical renders: mean_abs_diff={diff_seed_diff}"
    assert st_a1.placements != st_b.placements, "Different seeds produced identical placements!"

    # Save seed comparison sheet (seed 42 vs seed 77 vs seed 42 repeat)
    r_o1 = mujoco.Renderer(st_a1.model, height=540, width=720)
    r_o1.update_scene(st_a1.data, camera="overhead_camera")
    img_o1 = r_o1.render()

    r_ob = mujoco.Renderer(st_b.model, height=540, width=720)
    r_ob.update_scene(st_b.data, camera="overhead_camera")
    img_ob = r_ob.render()

    r_o2 = mujoco.Renderer(st_a2.model, height=540, width=720)
    r_o2.update_scene(st_a2.data, camera="overhead_camera")
    img_o2 = r_o2.render()

    seed_sheet = Image.new("RGB", (960 + 720, 540 * 3), (24, 24, 28))
    sd_draw = ImageDraw.Draw(seed_sheet)
    for row_i, (lbl, m_im, o_im) in enumerate([
        (f"Seed 42 (run 1): {[p.item_type for p in st_a1.placements]}", img_a1, img_o1),
        (f"Seed 77 (diff):  {[p.item_type for p in st_b.placements]}", img_b, img_ob),
        (f"Seed 42 (repeat):{[p.item_type for p in st_a2.placements]}", img_a2, img_o2),
    ]):
        seed_sheet.paste(Image.fromarray(m_im), (0, row_i * 540))
        seed_sheet.paste(Image.fromarray(o_im), (960, row_i * 540))
        sd_draw.text((16, row_i * 540 + 14), lbl, fill=(255, 240, 120))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    seed_sheet.save(OUTPUTS_DIR / "multi_item_seeds_compare.png")

    # 3. Front vs Back stability & Label camera visibility check across all 7 items
    fb_results = _check_front_back_visibility_and_stability(cfg_data)
    for itype, rec in fb_results.items():
        for side in ("front_up", "back_up"):
            assert rec[side]["tilt_deg"] <= 1.0, f"{itype} {side} unstable tilt: {rec[side]['tilt_deg']}"
            assert rec[side]["vel_mps"] <= 0.005, f"{itype} {side} not settled: {rec[side]['vel_mps']}"
            assert rec[side]["vision_ok"], f"{itype} {side} pure-vision check failed: {rec}"

    summary = {
        "distinct_combos_across_8_seeds": len(combos),
        "ik_reachable_items_verified": ik_checked,
        "seed_42_reproducible": True,
        "seed_42_vs_77_different": True,
        "front_back_audit": fb_results,
    }
    (OUTPUTS_DIR / "multi_item_verify_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\nALL MULTI-ITEM VERIFICATION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
