"""Environmental generalization stress test for Thor SAM 3 conveyor sorting.

Evaluates zero-shot perception robustness (without any per-environment prompt tuning)
and closed-loop sorting performance across 9 distinct visual environments:
  1. baseline           : Default green PVC belt + neutral studio lighting
  2. belt_black         : Matte black industrial rubber belt
  3. belt_white         : Bright white food-grade PU belt
  4. belt_blue          : Royal blue food-grade PVC belt
  5. light_dim          : Low-light warehouse (0.32x brightness)
  6. light_bright_glare : Harsh overexposed overhead spotlight + specular glare
  7. light_warm_3000k   : Warm tungsten yellow-orange factory lighting
  8. light_cool_7000k   : Cool cyan-blue fluorescent lighting
  9. light_side_shadow  : Low-angle grazing side light casting heavy shadows

Outputs:
  - outputs/env_generalization_report.json
  - outputs/env_generalization_grid.png (3x3 overhead visual comparison with overlays)
"""

from __future__ import annotations

import json
import os
from typing import Any

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from PIL import Image

from conveyor_sorting.cli.verify_multi_item_controller import _evaluate_physical_placements
from conveyor_sorting.cli.verify_multi_item_moving import _build_moving_scene
from conveyor_sorting.cli.verify_sam3_conveyor import _spec_for
from conveyor_sorting.control.multi_item_controller import MultiItemSortingController
from conveyor_sorting.paths import OUTPUTS_DIR, PROJECT_ROOT
from conveyor_sorting.perception.multi_item_perception import SAM3ConceptMatcher, detect_items_on_belt
from conveyor_sorting.perception.rgb import camera_intrinsics, camera_world_pose_opencv
from conveyor_sorting.simulation.multi_item_scene import build_sorting_zones, load_scene_items_config
from conveyor_sorting.simulation.scene_builder import ItemPlacementSpec, SceneConfig, build_sorting_scene

ASYMMETRIC_ITEMS = {
    "boxed_drink",
    "brownie_box",
    "choco_tin",
    "cookie_brown",
    "cookie_orange",
    "pork_can",
    "protein_bar",
}

ENV_PRESETS: tuple[tuple[str, str], ...] = (
    ("baseline", "Default Green Belt + Neutral Studio Light"),
    ("belt_black", "Matte Black Rubber Belt"),
    ("belt_white", "Bright White Food-Grade PU Belt"),
    ("belt_blue", "Royal Blue Food-Grade PVC Belt"),
    ("light_dim", "Dim Warehouse Light (0.32x)"),
    ("light_bright_glare", "Harsh Overhead Glare (1.80x)"),
    ("light_warm_3000k", "Warm Tungsten Yellow Light (3000K)"),
    ("light_cool_7000k", "Cool Blue Fluorescent Light (7000K)"),
    ("light_side_shadow", "Grazing Side Shadow + Low Fill"),
)


def apply_environment_preset(model: mujoco.MjModel, preset: str) -> None:
    """Mutates belt material color and scene lights on a compiled MuJoCo model."""
    belt_mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "mat_belt")
    rgb_role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)

    if preset == "baseline":
        return

    if preset == "belt_black":
        model.mat_texid[belt_mid, rgb_role] = -1
        model.mat_rgba[belt_mid] = [0.075, 0.078, 0.085, 1.0]
        model.mat_specular[belt_mid] = 0.20
    elif preset == "belt_white":
        model.mat_texid[belt_mid, rgb_role] = -1
        model.mat_rgba[belt_mid] = [0.88, 0.89, 0.90, 1.0]
        model.mat_specular[belt_mid] = 0.35
    elif preset == "belt_blue":
        model.mat_texid[belt_mid, rgb_role] = -1
        model.mat_rgba[belt_mid] = [0.14, 0.34, 0.72, 1.0]
        model.mat_specular[belt_mid] = 0.40
    elif preset == "light_dim":
        model.light_diffuse[:] *= 0.32
        model.light_specular[:] *= 0.30
        model.vis.headlight.ambient[:] *= 0.32
        model.vis.headlight.diffuse[:] *= 0.32
        model.vis.headlight.specular[:] *= 0.30
    elif preset == "light_bright_glare":
        model.light_diffuse[:] *= 1.80
        model.light_specular[:] *= 1.60
        model.light_pos[0] = [0.36, 0.0, 1.35]
        model.light_dir[0] = [0.0, 0.0, -1.0]
        model.vis.headlight.ambient[:] *= 1.50
        model.vis.headlight.diffuse[:] *= 1.60
        model.vis.headlight.specular[:] *= 1.80
    elif preset == "light_warm_3000k":
        tint = np.array([1.32, 0.84, 0.38], dtype=np.float32)
        model.light_diffuse[:] *= tint[None, :]
        model.light_specular[:] *= tint[None, :]
        model.vis.headlight.ambient[:] *= tint
        model.vis.headlight.diffuse[:] *= tint
    elif preset == "light_cool_7000k":
        tint = np.array([0.48, 0.84, 1.35], dtype=np.float32)
        model.light_diffuse[:] *= tint[None, :]
        model.light_specular[:] *= tint[None, :]
        model.vis.headlight.ambient[:] *= tint
        model.vis.headlight.diffuse[:] *= tint
    elif preset == "light_side_shadow":
        # Low-angle grazing key light casting long shadows across the belt
        model.light_pos[0] = [1.25, 0.55, 0.62]
        model.light_dir[0] = [-0.85, -0.35, -0.38]
        model.light_diffuse[0] = [1.35, 1.28, 1.15]
        model.light_diffuse[1] *= 0.15
        model.light_diffuse[2] *= 0.15
        model.vis.headlight.ambient[:] *= 0.35
        model.vis.headlight.diffuse[:] *= 0.35
    else:
        raise ValueError(f"Unknown environment preset: {preset}")


def _set_home_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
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
    for jn, qv in home.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = qv
    mujoco.mj_forward(model, data)
    for _ in range(250):
        mujoco.mj_step(model, data)


def _draw_env_tile(
    rgb: np.ndarray,
    preset: str,
    title: str,
    summary_line: str,
    dets: list[Any],
) -> np.ndarray:
    img = rgb.copy()
    for d in dets:
        col = (60, 225, 120) if d.label_present else (255, 165, 45)
        u, v = int(round(d.u_px)), int(round(d.v_px))
        cv2.circle(img, (u, v), 8, col, 2)
        tag = f"{d.label_id}({d.label_score:.2f})" if d.label_present else f"BACK({d.label_score:.2f})"
        cv2.putText(img, tag, (max(8, u - 55), max(30, v - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2, cv2.LINE_AA)

    # Top banner
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], 76), (15, 18, 24), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0.0, img)
    cv2.putText(img, f"{preset}: {title}", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 248, 255), 2, cv2.LINE_AA)
    cv2.putText(img, summary_line, (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 235, 165), 2, cv2.LINE_AA)
    return img


def main() -> int:
    cfg_data = load_scene_items_config()
    zones = build_sorting_zones(cfg_data)
    conv = cfg_data["conveyor"]
    items_cfg = cfg_data["items"]
    matcher = SAM3ConceptMatcher(cfg_data)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # 8 test items covering ALL 7 asymmetric packaged items + 1 natural produce item (banana)
    batches = [
        ["protein_bar", "cookie_orange", "choco_tin", "pork_can"],
        ["boxed_drink", "brownie_box", "cookie_brown", "banana"],
    ]

    env_results: list[dict[str, Any]] = []
    grid_tiles: list[np.ndarray] = []

    print("=== PART A: Zero-Shot Perception Generalization across 9 Environments (16 samples/env) ===", flush=True)
    for preset, title in ENV_PRESETS:
        s1_found = 0
        s1_total = 0
        fb_ok = 0
        zone_ok = 0
        zone_total = 0
        xy_errs_mm: list[float] = []
        failures: list[dict[str, Any]] = []
        preview_rgb: np.ndarray | None = None
        preview_dets: list[Any] = []

        for b_idx, batch in enumerate(batches):
            for front_up in (True, False):
                ys = np.linspace(-0.20, 0.20, len(batch))
                placements = []
                for idx, it in enumerate(batch):
                    meta = items_cfg[it]
                    cat = cfg_data["label_to_category"][meta["label_id"]]
                    placements.append(
                        ItemPlacementSpec(
                            name=f"env_{it}",
                            item_type=it,
                            model_xml=PROJECT_ROOT / meta["model_xml"],
                            label_id=meta["label_id"],
                            category=cat,
                            sorting_zone=cfg_data["category_to_zone"][cat],
                            init_x=float(conv["x"]),
                            init_y=float(ys[idx]),
                            init_yaw_rad=0.25 * (idx - 1),
                            front_up=front_up,
                            size_xyz_m=tuple(float(x) for x in meta["size_xyz_m"]),
                        )
                    )
                spec, sc_cfg = build_sorting_scene(
                    SceneConfig(robot="litearm", belt_speed_y=0.0, items=tuple(placements), sorting_zones=zones)
                )
                m = spec.compile()
                apply_environment_preset(m, preset)
                d = mujoco.MjData(m)
                _set_home_pose(m, d)

                r = mujoco.Renderer(m, height=960, width=1280)
                r.update_scene(d, camera="overhead_camera")
                rgb = r.render()
                r.close()

                cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_camera")
                k_mat = camera_intrinsics(m, cam_id, 1280, 960)
                t_wc = camera_world_pose_opencv(d, cam_id)
                bx = (sc_cfg.conveyor_x - 0.080, sc_cfg.conveyor_x + 0.080)
                by = (-sc_cfg.conveyor_half_len_y + 0.03, sc_cfg.conveyor_half_len_y - 0.03)

                dets = detect_items_on_belt(rgb, k_mat, t_wc, bx, by, sc_cfg.conveyor_top_z, matcher)
                if b_idx == 0 and front_up:
                    preview_rgb = rgb
                    preview_dets = dets

                for p in placements:
                    s1_total += 1
                    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{p.name}__{p.item_type}")
                    gx, gy = float(d.xpos[bid][0]), float(d.xpos[bid][1])
                    exp_front = True if (p.item_type not in ASYMMETRIC_ITEMS) else front_up
                    if exp_front:
                        zone_total += 1

                    # Match nearest detection within 4.5 cm
                    cands = [det for det in dets if float(np.hypot(det.x_m - gx, det.y_m - gy)) < 0.045]
                    if not cands:
                        failures.append({
                            "item": p.item_type,
                            "side": "FRONT" if front_up else "BACK",
                            "error": "STAGE1_MISS",
                        })
                        continue
                    det = min(cands, key=lambda x: float(np.hypot(x.x_m - gx, x.y_m - gy)))
                    s1_found += 1
                    err_mm = float(np.hypot(det.x_m - gx, det.y_m - gy) * 1000.0)
                    xy_errs_mm.append(err_mm)

                    fb_match = (det.label_present == exp_front)
                    if fb_match:
                        fb_ok += 1
                    else:
                        failures.append({
                            "item": p.item_type,
                            "side": "FRONT" if front_up else "BACK",
                            "error": "WRONG_ORIENTATION",
                            "pred_front": det.label_present,
                            "pred_label": det.label_id,
                            "score": round(det.label_score, 3),
                            "reason": det.failure_reason,
                        })

                    if exp_front and det.label_present and det.label_id is not None:
                        pred_cat = cfg_data["label_to_category"].get(det.label_id)
                        pred_zone = cfg_data["category_to_zone"].get(pred_cat) if pred_cat else None
                        if pred_zone == p.sorting_zone:
                            zone_ok += 1
                        else:
                            failures.append({
                                "item": p.item_type,
                                "side": "FRONT" if front_up else "BACK",
                                "error": "WRONG_ZONE",
                                "pred_label": det.label_id,
                                "pred_zone": pred_zone,
                                "exp_zone": p.sorting_zone,
                                "score": round(det.label_score, 3),
                            })

        mean_err = round(float(np.mean(xy_errs_mm)), 2) if xy_errs_mm else -1.0
        max_err = round(float(np.max(xy_errs_mm)), 2) if xy_errs_mm else -1.0
        rec = {
            "preset": preset,
            "title": title,
            "stage1_recall": f"{s1_found}/{s1_total}",
            "stage1_recall_pct": round(100.0 * s1_found / max(1, s1_total), 1),
            "front_back_acc": f"{fb_ok}/{s1_total}",
            "front_back_pct": round(100.0 * fb_ok / max(1, s1_total), 1),
            "zone_acc": f"{zone_ok}/{zone_total}",
            "zone_acc_pct": round(100.0 * zone_ok / max(1, zone_total), 1),
            "xy_mean_err_mm": mean_err,
            "xy_max_err_mm": max_err,
            "failures": failures,
        }
        env_results.append(rec)
        summary = f"S1={s1_found}/{s1_total} | F/B={fb_ok}/{s1_total} | Zone={zone_ok}/{zone_total} | XY={mean_err:.1f}mm"
        print(f"  [{preset:18s}] {summary} | fails={len(failures)}", flush=True)
        for fl in failures:
            print(f"      -> FAIL: {fl}", flush=True)

        if preview_rgb is not None:
            grid_tiles.append(_draw_env_tile(preview_rgb, preset, title, summary, preview_dets))

    # Build 3x3 visual contact sheet
    sheet_path = OUTPUTS_DIR / "env_generalization_grid.png"
    cols, rows = 3, 3
    tw, th = 640, 480
    grid = Image.new("RGB", (cols * tw, rows * th), (18, 20, 24))
    for k, tile in enumerate(grid_tiles[:9]):
        im = Image.fromarray(tile).resize((tw, th), Image.Resampling.BILINEAR)
        grid.paste(im, ((k % cols) * tw, (k // cols) * th))
    grid.save(sheet_path)

    # Part B: Closed-Loop Moving Conveyor E2E Sorting under 3 Hard Non-Baseline Environments
    print("\n=== PART B: Closed-Loop Moving Conveyor 4-Zone E2E under Hard Environments ===", flush=True)
    e2e_results: list[dict[str, Any]] = []
    for preset in ("belt_white", "belt_black", "light_warm_3000k"):
        p_mv = (
            _spec_for(cfg_data, "protein_bar", 0.06, yaw=-0.35, front_up=True, x_m=0.355, name_prefix="e2e0"),
            _spec_for(cfg_data, "cookie_orange", 0.22, yaw=0.48, front_up=False, x_m=0.345, name_prefix="e2e1"),
            _spec_for(cfg_data, "choco_tin", 0.38, yaw=-0.62, front_up=True, x_m=0.365, name_prefix="e2e2"),
            _spec_for(cfg_data, "pork_can", 0.54, yaw=0.40, front_up=True, x_m=0.350, name_prefix="e2e3"),
        )
        vy = -0.045
        m_m, d_m, c_m = _build_moving_scene(cfg_data, p_mv, belt_speed_y=vy, conveyor_half_len_y=0.72, seed=404)
        apply_environment_preset(m_m, preset)
        ctrl_m = MultiItemSortingController(m_m, d_m, c_m, cfg_data=cfg_data)
        res_m = ctrl_m.run_episode()
        phys_m = _evaluate_physical_placements(m_m, d_m, p_mv, cfg_data)
        ok_zones = sum(1 for x in phys_m if x["in_expected_zone"])
        ok_front = sum(1 for x in phys_m if x["final_nz"] > 0.85)
        rec_e2e = {
            "preset": preset,
            "vy_est": round(float(ctrl_m.belt_vy_est), 4),
            "direct": res_m.direct_sorted_count,
            "flipped": res_m.flipped_sorted_count,
            "zones_ok": f"{ok_zones}/4",
            "front_up_ok": f"{ok_front}/4",
            "final_nz": [x["final_nz"] for x in phys_m],
            "exceptions": res_m.exceptions,
            "phys": phys_m,
        }
        e2e_results.append(rec_e2e)
        print(
            f"  [E2E {preset:16s}] vy_est={ctrl_m.belt_vy_est:+.4f} direct={res_m.direct_sorted_count} "
            f"flipped={res_m.flipped_sorted_count} zones={ok_zones}/4 front_up={ok_front}/4 "
            f"nz={[x['final_nz'] for x in phys_m]} exc={len(res_m.exceptions)}",
            flush=True,
        )

    out_json = OUTPUTS_DIR / "env_generalization_report.json"
    out_json.write_text(
        json.dumps(
            {
                "grid_image": str(sheet_path),
                "perception_environments": env_results,
                "closed_loop_e2e": e2e_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved report -> {out_json}\nSaved grid   -> {sheet_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
