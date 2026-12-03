"""Offline calibration, distortion, safety, and robosim_gauntlet verification tests."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

from litearm_sim2real.config_cal import (
    CameraCalibration,
    import_handeye_studio_result,
    load_calibration_bundle,
    load_camera_config,
)
from litearm_sim2real.constants import (
    D405_CONFIG_DIR,
    LEGACY_D435I_CONFIG_DIR,
    PARK_Q,
)
from litearm_sim2real.cup_controller import CupInvertController
from litearm_sim2real.cup_perception import CupDetection
from litearm_sim2real.cup_task import LiteArmCupInvertTask
from litearm_sim2real.safety import LiteArmSafetyAndIk


def test_d405_camera_config_and_uncalibrated_guard(tmp_path: Path) -> None:
    """Verifies D405 intrinsics/extrinsics load cleanly and uncalibrated stubs are blocked."""
    import json
    import shutil

    cfg = load_camera_config(D405_CONFIG_DIR)
    assert "D405" in cfg.camera_model
    assert cfg.camera_serial == "352122273814"
    assert cfg.image_width == 1280
    assert cfg.image_height == 720
    assert abs(cfg.depth_scale - 1e-4) < 1e-7
    assert np.any(np.abs(cfg.dist_coeffs) > 1e-3)

    # An uncalibrated stub MUST be blocked by load_calibration_bundle
    stub_dir = tmp_path / "uncal_d405"
    stub_dir.mkdir()
    shutil.copy2(D405_CONFIG_DIR / "camera_config.json", stub_dir / "camera_config.json")
    (stub_dir / "calib_extrinsics.json").write_text(
        json.dumps({"extrinsics_calibrated": False, "R_base_cam": None, "p_base_cam": None}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="not calibrated"):
        load_calibration_bundle(stub_dir)

    # Active D405 calib_extrinsics.json has calibrated T_base_cam; missing env files must still fail cleanly
    ext = json.loads((D405_CONFIG_DIR / "calib_extrinsics.json").read_text(encoding="utf-8"))
    assert ext["extrinsics_calibrated"] is True
    assert ext["R_base_cam"] is not None
    assert ext["p_base_cam"] is not None
    if not (D405_CONFIG_DIR / "mount_plane.json").exists():
        with pytest.raises(FileNotFoundError, match="mount_plane.json"):
            load_calibration_bundle(D405_CONFIG_DIR)


def test_distortion_projection_roundtrip_accuracy() -> None:
    """Verifies Brown-Conrady undistort/project round-trip matches to < 0.02 px across D405 FOV."""
    cfg = load_camera_config(D405_CONFIG_DIR)
    r_bc = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    p_bc = np.array([0.05, 0.28, 0.65], dtype=np.float64)
    cam = CameraCalibration(
        k_mat=cfg.k_mat,
        k_inv=np.linalg.inv(cfg.k_mat),
        r_base_cam=r_bc,
        p_base_cam=p_bc,
        xy_matrix=np.eye(2),
        xy_matrix_inv=np.eye(2),
        xy_shift=np.zeros(2),
        depth_z_bias_m=0.0,
        image_width=cfg.image_width,
        image_height=cfg.image_height,
        scale_applied=False,
        dist_coeffs=cfg.dist_coeffs,
        camera_model=cfg.camera_model,
        camera_serial=cfg.camera_serial,
        depth_scale=cfg.depth_scale,
        extrinsics_calibrated=True,
    )

    for u, v in [(120.0, 100.0), (640.0, 360.0), (1160.0, 620.0), (220.0, 580.0)]:
        pt_d = cam.pixel_depth_to_base(u, v, 0.62)
        uv_d = cam.base_to_pixel(pt_d)
        assert float(np.linalg.norm(uv_d - np.array([u, v]))) < 0.02

        pt_r = cam.ray_plane_to_base(u, v, 0.02)
        uv_r = cam.base_to_pixel(pt_r)
        assert float(np.linalg.norm(uv_r - np.array([u, v]))) < 0.02

    # Mismatch guard must reject wrong serial or wrong K
    cam.validate_camera_match(live_serial=cfg.camera_serial, live_k=cfg.k_mat)
    with pytest.raises(RuntimeError, match="serial mismatch"):
        cam.validate_camera_match(live_serial="406122071187", live_k=cfg.k_mat)
    bad_k = cfg.k_mat.copy()
    bad_k[0, 0] += 250.0
    with pytest.raises(RuntimeError, match="intrinsics K mismatch"):
        cam.validate_camera_match(live_serial=cfg.camera_serial, live_k=bad_k)


def test_legacy_d435i_calibration_scale_and_z_accuracy() -> None:
    """Verifies archived 2026-11-26 D435i calibration still loads cleanly when explicitly requested."""
    cal_corr = load_calibration_bundle(LEGACY_D435I_CONFIG_DIR, apply_xy_correction=True)

    samples = [
        (310.0, 224.5, np.array([0.095770, 0.205105, 0.219953])),
        (319.0, 382.0, np.array([0.103061, 0.283502, 0.218481])),
        (488.0, 359.0, np.array([0.006482, 0.281676, 0.252707])),
        (683.5, 340.0, np.array([-0.091213, 0.287138, 0.217855])),
        (598.0, 268.0, np.array([-0.054114, 0.246531, 0.253322])),
        (371.0, 294.0, np.array([0.058155, 0.244895, 0.252867])),
    ]
    for u, v, gt in samples:
        p_ray = cal_corr.camera.ray_plane_to_base(u, v, float(gt[2]))
        assert np.linalg.norm(p_ray - gt) * 1000.0 < 3.0


def test_fk_matches_hardware_and_safety_guards() -> None:
    """Verifies MuJoCo FK parity with firmware and safety plane/table guards."""
    cal = load_calibration_bundle(LEGACY_D435I_CONFIG_DIR)
    safety = LiteArmSafetyAndIk(mount_plane=cal.mount_plane, table_z_m=cal.table_z_m)

    flange = safety.fk_flange(cal.place_q)
    assert np.linalg.norm(flange[:3, 3] - np.array([0.316754, 0.200182, 0.350468])) * 1000.0 < 0.05

    assert safety.check_joints_safe(PARK_Q) is None
    assert safety.check_joints_safe(cal.place_q) is None

    viol_mount = safety.check_joints_safe([0.0, 0.9, 0.0, -0.3, 0.0, 0.0, 0.0])
    assert viol_mount is not None


def test_cup_flip_planner_across_workspace() -> None:
    """Verifies collision-free 180-deg flip planning across reachable tabletop cup spots."""
    ctrl = CupInvertController(mode="sim", config_dir=LEGACY_D435I_CONFIG_DIR)
    for cx, cy in [(-0.04, 0.28), (0.08, 0.30), (-0.10, 0.25)]:
        det = CupDetection(
            center_base=np.array([cx, cy, ctrl.cal.table_z_m]),
            table_z_m=ctrl.cal.table_z_m,
            height_m=0.090,
            diameter_m=0.072,
            centroid_uv=(640.0, 360.0),
            area_px=3000,
            confidence=0.95,
        )
        plan = ctrl.plan_for_detection(det)
        assert abs(plan.roll_sign) == 1.0
        assert len(plan.q_flip_waypoints) == 8


def test_robosim_gauntlet_preflight_clean() -> None:
    """Ensures Task scene passes robosim_gauntlet preflight without issues."""
    from robosim_gauntlet import preflight

    task = LiteArmCupInvertTask(config_dir=LEGACY_D435I_CONFIG_DIR)
    issues = preflight.run(task)
    assert issues == []


def test_import_handeye_studio_result(tmp_path: Path) -> None:
    """Verifies importing HandEye Studio eye_to_hand JSON into a config directory."""
    import json
    import shutil

    cfg_dir = tmp_path / "d405"
    cfg_dir.mkdir()
    shutil.copy2(D405_CONFIG_DIR / "camera_config.json", cfg_dir / "camera_config.json")
    shutil.copy2(LEGACY_D435I_CONFIG_DIR / "mount_plane.json", cfg_dir / "mount_plane.json")
    shutil.copy2(LEGACY_D435I_CONFIG_DIR / "robot_home.json", cfg_dir / "robot_home.json")
    shutil.copy2(LEGACY_D435I_CONFIG_DIR / "place_pose.json", cfg_dir / "place_pose.json")

    cam_cfg = load_camera_config(cfg_dir)
    export_file = tmp_path / "handeye_export.json"
    t_bc = [
        [0.0, 1.0, 0.0, 0.05],
        [1.0, 0.0, 0.0, 0.28],
        [0.0, 0.0, -1.0, 0.65],
        [0.0, 0.0, 0.0, 1.0],
    ]
    export_file.write_text(
        json.dumps(
            {
                "mode": "eye_to_hand",
                "selected_method": "PARK",
                "metrics": {"median_translation_mm": 1.4, "median_rotation_deg": 0.3},
                "camera": {
                    "width": cam_cfg.image_width,
                    "height": cam_cfg.image_height,
                    "intrinsic_matrix": cam_cfg.k_mat.tolist(),
                    "distortion_coefficients": cam_cfg.dist_coeffs.tolist(),
                },
                "transforms": {"T_base_cam": {"matrix": t_bc}},
                "created_at": "2026-11-27T10:10:00+08:00",
            }
        ),
        encoding="utf-8",
    )

    # Also write table_z_m via calib_extrinsics stub or touches
    (cfg_dir / "calib_extrinsics.json").write_text(
        json.dumps({"table_z_m": 0.01}), encoding="utf-8"
    )
    out = import_handeye_studio_result(export_file, cfg_dir)
    assert out == cfg_dir / "calib_extrinsics.json"

    bundle = load_calibration_bundle(cfg_dir)
    assert bundle.camera.extrinsics_calibrated is True
    assert bundle.camera.camera_serial == "352122273814"
    assert np.allclose(bundle.camera.p_base_cam, [0.05, 0.28, 0.65])
    assert bundle.camera.has_distortion is True


def test_skip_safety_setup_and_pick_place_box_planner() -> None:
    """Verifies D405 bundle loads with skip_safety_setup=True and plans pick-in-box trajectory."""
    from litearm_sim2real.pick_place_box import DetectedBox, DetectedItem, PickPlaceBoxController

    ctrl = PickPlaceBoxController(config_dir=D405_CONFIG_DIR, skip_safety_setup=True)
    assert abs(ctrl.cal.tcp_offset_tip_m - 0.1626) < 1e-4

    item = DetectedItem(
        center_base=np.array([-0.178, 0.209, 0.115], dtype=np.float64),
        table_z_m=0.115,
        top_z_m=0.198,
        height_m=0.083,
        width_minor_m=0.064,
        width_major_m=0.064,
        grasp_yaw_rad=0.0,
        centroid_uv=(528.0, 370.0),
        area_px=4400,
        label="orange_cup",
        score=0.95,
    )
    box = DetectedBox(
        center_base=np.array([-0.265, 0.375, 0.115], dtype=np.float64),
        rim_z_m=0.235,
        span_xy_m=(0.20, 0.20),
        centroid_uv=(780.0, 440.0),
        score=0.9,
    )
    q_start = np.array([0.1977, -1.6622, 0.3561, -3.0119, 0.3592, -0.2039, -0.1219], dtype=np.float64)
    plan = ctrl.plan_pick_and_place(item, box, q_start=q_start)
    assert 0.15 <= plan.grip_norm_closed <= 0.72


def test_perception_stats_and_require_sam3_guard() -> None:
    """Verifies SAM 3 timing provenance and --require-sam3 strict failure guard."""
    from litearm_sim2real.pick_place_box import detect_items_and_box_rgbd_with_stats

    cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True)
    rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Uniform tabletop depth at ~0.56 m from camera (inside ROI)
    dep = np.full((720, 1280), 0.56, dtype=np.float32)

    class _FailingSam3:
        def segment(self, *args, **kwargs):
            raise ConnectionError("Thor offline")

    # Fallback mode works cleanly and records sam3_error
    _, _, stats_fb = detect_items_and_box_rgbd_with_stats(
        rgb, dep, cal.camera, sam3_client=_FailingSam3(), require_sam3=False
    )
    assert stats_fb.backend == "local_rgbd_fallback"
    assert "Thor offline" in stats_fb.sam3_error
    assert stats_fb.total_s >= 0.0

    # Strict mode raises RuntimeError immediately
    with pytest.raises(RuntimeError, match="require-sam3"):
        detect_items_and_box_rgbd_with_stats(
            rgb, dep, cal.camera, sam3_client=_FailingSam3(), require_sam3=True
        )


def test_loop_fast_observe_chaining_short_item_and_sag_tolerance() -> None:
    """Verifies fast q_observe chaining, short-object z_pick guard, and minor rest-stop sag."""
    from litearm_sim2real.pick_place_box import (
        OBSERVE_POSE_Q,
        DetectedBox,
        DetectedItem,
        PickPlaceBoxController,
    )

    ctrl = PickPlaceBoxController(config_dir=D405_CONFIG_DIR, skip_safety_setup=True)
    box = DetectedBox(
        center_base=np.array([-0.356, 0.340, 0.115], dtype=np.float64),
        rim_z_m=0.232,
        span_xy_m=(0.18, 0.18),
        centroid_uv=(800.0, 350.0),
        score=0.9,
    )
    item1 = DetectedItem(
        center_base=np.array([-0.236, 0.186, 0.115], dtype=np.float64),
        table_z_m=0.115,
        top_z_m=0.200,
        height_m=0.085,
        width_minor_m=0.035,
        width_major_m=0.040,
        grasp_yaw_rad=0.0,
        centroid_uv=(560.0, 290.0),
        area_px=3500,
        label="orange plastic cup",
        score=0.95,
    )
    # Short item (~2.2 cm tall, e.g. tape roll) must keep tip_z safely above platform
    item2_short = DetectedItem(
        center_base=np.array([-0.120, 0.264, 0.115], dtype=np.float64),
        table_z_m=0.115,
        top_z_m=0.137,
        height_m=0.022,
        width_minor_m=0.045,
        width_major_m=0.048,
        grasp_yaw_rad=0.4,
        centroid_uv=(600.0, 380.0),
        area_px=2200,
        label="tape",
        score=0.85,
    )

    # Simulate slight 2 mrad gravity sag past folded j2/j4 soft stops
    q_sagged = np.array([0.26, -1.729, 0.17, -3.073, 0.15, -0.23, -0.02], dtype=np.float64)
    plan1 = ctrl.plan_pick_and_place(item1, box, q_start=q_sagged, q_return=OBSERVE_POSE_Q)
    assert np.allclose(plan1.q_post_place, OBSERVE_POSE_Q, atol=2e-3)

    # Cycle 2 chains cleanly from OBSERVE_POSE_Q -> short item -> OBSERVE_POSE_Q
    plan2 = ctrl.plan_pick_and_place(item2_short, box, q_start=plan1.q_post_place, q_return=OBSERVE_POSE_Q)
    assert np.allclose(plan2.q_post_place, OBSERVE_POSE_Q, atol=2e-3)

    # Replay two cycles through the executor, feeding commands back as joint readings.
    # This catches redundant return_start commands even if the nominal endpoint is correct.
    from litearm_sim2real.constants import GOAL_POSITION_KEYS, JOINT_POSITION_KEYS

    class LoopbackDevice:
        def __init__(self, q):
            self.meas = dict(zip(JOINT_POSITION_KEYS.values(), [*q, 1.0], strict=True))

        def begin_stepping(self):
            return self.meas

        def step(self, commands):
            self.meas = {
                key: commands[GOAL_POSITION_KEYS[joint]] for joint, key in JOINT_POSITION_KEYS.items()
            }
            return self.meas

        def end_stepping(self):
            pass

    first = ctrl.plan_pick_and_place(item1, box, q_start=q_sagged, end_at_unfold=True)
    second = ctrl.plan_pick_and_place(
        item2_short, box, q_start=first.q_post_place, end_at_unfold=True,
    )
    assert second.skip_unfold_entry
    dl = LoopbackDevice(first.q_start)
    for plan in (first, second):
        phases = []
        ctrl.execute_plan(dl, plan, frame_callback=lambda _, label: phases.append(label))
        assert phases.index("release_hold") < phases.index("lift_clear_box") < phases.index("retract_unfold")
        assert phases[-1] == "settled"
        assert "return_start" not in phases and "observe_pose" not in phases
        np.testing.assert_allclose(ctrl._read_q_arm(dl.meas), plan.q_post_place, atol=1e-6)
    assert phases[1] == "pre_pick" and "unfold" not in phases

    single = ctrl.plan_pick_and_place(item1, box, q_start=first.q_start)
    phases = []
    ctrl.execute_plan(LoopbackDevice(single.q_start), single, frame_callback=lambda _, label: phases.append(label))
    assert "return_start" in phases
    np.testing.assert_allclose(single.q_post_place, single.q_start)

    # Non-round rectangular box MUST grasp along narrow axis (never 90 deg rotated onto long axis)
    rect_item = DetectedItem(
        center_base=np.array([-0.161, 0.308, 0.115], dtype=np.float64),
        table_z_m=0.115,
        top_z_m=0.233,
        height_m=0.118,
        width_minor_m=0.033,
        width_major_m=0.075,
        grasp_yaw_rad=float(np.deg2rad(-176.0)),
        centroid_uv=(600.0, 480.0),
        area_px=6300,
        label="black object",
        score=0.94,
    )
    plan_rect = ctrl.plan_pick_and_place(rect_item, box, q_start=OBSERVE_POSE_Q, q_return=OBSERVE_POSE_Q)
    jaw_y = ctrl.safety.fk_pad_tcp(plan_rect.q_pick)[:2, 1]
    jaw_y /= np.linalg.norm(jaw_y)
    des_y = np.array([np.cos(rect_item.grasp_yaw_rad), np.sin(rect_item.grasp_yaw_rad)])
    assert abs(float(np.dot(jaw_y, des_y))) > 0.95  # within ~18 deg of narrow axis (not 90 deg!)


def test_partitioned_box_drop_slots_separate_items() -> None:
    """Items placed into the same box should target distinct well-separated interior slots."""
    from litearm_sim2real.pick_place_box import (
        DetectedBox,
        DetectedItem,
        OBSERVE_POSE_Q,
        PickPlaceBoxController,
    )

    ctrl = PickPlaceBoxController(
        config_dir=D405_CONFIG_DIR,
        skip_safety_setup=True,
        table_z_m=-0.0001,
        gravity_sag_z_m=0.0050,
    )
    brown_box = DetectedBox(
        center_base=np.array([-0.385, 0.445, -0.0031], dtype=np.float64),
        rim_z_m=0.124,
        span_xy_m=(0.172, 0.231),
        centroid_uv=(800.0, 280.0),
        score=0.95,
        label="brown_box",
    )
    white_box = DetectedBox(
        center_base=np.array([-0.204, 0.495, -0.0031], dtype=np.float64),
        rim_z_m=0.085,
        span_xy_m=(0.191, 0.153),
        centroid_uv=(780.0, 520.0),
        score=0.95,
        label="white_box",
    )
    bottle = DetectedItem(
        center_base=np.array([-0.116, 0.260, -0.0031], dtype=np.float64),
        table_z_m=-0.0031,
        top_z_m=0.164,
        height_m=0.167,
        width_minor_m=0.034,
        width_major_m=0.044,
        grasp_yaw_rad=0.2,
        centroid_uv=(500.0, 460.0),
        area_px=3500,
        label="bottle",
        score=0.90,
        target_box_key="brown_box",
    )
    jelly = DetectedItem(
        center_base=np.array([-0.275, 0.163, -0.0031], dtype=np.float64),
        table_z_m=-0.0031,
        top_z_m=0.045,
        height_m=0.048,
        width_minor_m=0.060,
        width_major_m=0.064,
        grasp_yaw_rad=0.5,
        centroid_uv=(480.0, 290.0),
        area_px=6200,
        label="small container",
        score=0.93,
        target_box_key="brown_box",
    )
    pen = DetectedItem(
        center_base=np.array([-0.207, 0.221, -0.0031], dtype=np.float64),
        table_z_m=-0.0031,
        top_z_m=0.015,
        height_m=0.018,
        width_minor_m=0.014,
        width_major_m=0.125,
        grasp_yaw_rad=0.8,
        centroid_uv=(540.0, 380.0),
        area_px=1400,
        label="pen",
        score=0.88,
        target_box_key="white_box",
    )

    p_b1 = ctrl.plan_pick_and_place(bottle, brown_box, q_start=OBSERVE_POSE_Q, end_at_unfold=True)
    p_b2 = ctrl.plan_pick_and_place(
        jelly,
        brown_box,
        q_start=p_b1.q_post_place,
        end_at_unfold=True,
        placed_drop_xy=[p_b1.drop_target_xy],
        placed_max_top_z_m=bottle.top_z_m,
    )
    dist_brown = float(np.hypot(p_b2.drop_target_xy[0] - p_b1.drop_target_xy[0], p_b2.drop_target_xy[1] - p_b1.drop_target_xy[1]))
    assert dist_brown >= 0.055, f"brown_box drops too close: {p_b1.drop_target_xy} vs {p_b2.drop_target_xy}"
    z_ab_b2 = float(ctrl.safety.fk_pad_tcp(p_b2.q_above_box)[2, 3])
    assert z_ab_b2 >= bottle.top_z_m + 0.090

    p_w1 = ctrl.plan_pick_and_place(pen, white_box, q_start=OBSERVE_POSE_Q, end_at_unfold=True)
    p_w2 = ctrl.plan_pick_and_place(
        pen,
        white_box,
        q_start=p_w1.q_post_place,
        end_at_unfold=True,
        placed_drop_xy=[p_w1.drop_target_xy],
        placed_max_top_z_m=pen.top_z_m,
    )
    dist_white = float(np.hypot(p_w2.drop_target_xy[0] - p_w1.drop_target_xy[0], p_w2.drop_target_xy[1] - p_w1.drop_target_xy[1]))
    assert 0.025 <= dist_white <= 0.045, f"white_box pen drops should stay close to center: {p_w1.drop_target_xy} vs {p_w2.drop_target_xy}"


