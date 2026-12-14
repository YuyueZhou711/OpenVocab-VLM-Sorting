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
    D435I_CONFIG_DIR,
    DEFAULT_CONFIG_DIR,
    LEGACY_D435I_CONFIG_DIR,
    PARK_Q,
    REALSENSE_SERIAL_DEFAULT,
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
    assert dist_white >= 0.038, f"white_box pen drops should separate across opposite 2-quadrant strips: {p_w1.drop_target_xy} vs {p_w2.drop_target_xy}"
    assert p_w1.drop_quadrants.isdisjoint(p_w2.drop_quadrants)
    # Neither pen may hug the box walls (>= 5.0 cm clearance from outer rim)
    for drop_xy in (p_w1.drop_target_xy, p_w2.drop_target_xy):
        assert abs(drop_xy[1] - float(white_box.center_base[1])) <= 0.50 * white_box.span_xy_m[1] - 0.049


def test_plan_b_thin_and_regular_quadrant_strip_separation():
    """Plan B: long thin items occupy 2-quadrant strips without overlapping regular/tall items."""
    from litearm_sim2real.pick_place_box import (
        DetectedBox,
        DetectedItem,
        PlacedBoxDrop,
        generate_box_drop_slots,
        is_long_thin_for_box,
    )

    white_box = DetectedBox(
        center_base=np.array([-0.209, 0.497, -0.0062], dtype=np.float64),
        rim_z_m=0.074,
        span_xy_m=(0.196, 0.154),
        centroid_uv=(780.0, 520.0),
        score=0.95,
        label="white_box",
    )
    mouse = DetectedItem(
        center_base=np.array([-0.20, 0.30, -0.0062], dtype=np.float64),
        table_z_m=-0.0062,
        top_z_m=0.032,
        height_m=0.038,
        width_minor_m=0.058,
        width_major_m=0.095,
        grasp_yaw_rad=0.0,
        centroid_uv=(500.0, 400.0),
        area_px=3000,
        label="mouse",
        score=0.95,
        target_box_key="white_box",
    )
    bracket = DetectedItem(
        center_base=np.array([-0.22, 0.31, -0.0062], dtype=np.float64),
        table_z_m=-0.0062,
        top_z_m=0.053,
        height_m=0.059,
        width_minor_m=0.064,
        width_major_m=0.110,
        grasp_yaw_rad=0.4,
        centroid_uv=(510.0, 410.0),
        area_px=3500,
        label="bracket",
        score=0.92,
        target_box_key="white_box",
    )
    pen = DetectedItem(
        center_base=np.array([-0.18, 0.25, -0.0062], dtype=np.float64),
        table_z_m=-0.0062,
        top_z_m=0.012,
        height_m=0.018,
        width_minor_m=0.014,
        width_major_m=0.140,
        grasp_yaw_rad=0.8,
        centroid_uv=(540.0, 380.0),
        area_px=1400,
        label="pen",
        score=0.90,
        target_box_key="white_box",
    )
    eraser = DetectedItem(
        center_base=np.array([-0.16, 0.24, -0.0062], dtype=np.float64),
        table_z_m=-0.0062,
        top_z_m=0.010,
        height_m=0.016,
        width_minor_m=0.020,
        width_major_m=0.055,
        grasp_yaw_rad=0.2,
        centroid_uv=(520.0, 360.0),
        area_px=800,
        label="eraser",
        score=0.90,
        target_box_key="white_box",
    )
    assert is_long_thin_for_box(pen, white_box) is True
    assert is_long_thin_for_box(eraser, white_box) is False
    # Wide flat mouse (h=3.1cm < 3.2cm, w=5.3x9.7cm) must still use 1-quadrant slot, not slender strip
    flat_mouse = DetectedItem(
        center_base=mouse.center_base,
        table_z_m=mouse.table_z_m,
        top_z_m=0.025,
        height_m=0.031,
        width_minor_m=0.053,
        width_major_m=0.097,
        grasp_yaw_rad=0.0,
        centroid_uv=mouse.centroid_uv,
        area_px=3000,
        label="mouse",
        score=0.95,
        target_box_key="white_box",
    )
    assert is_long_thin_for_box(flat_mouse, white_box) is False
    assert len(generate_box_drop_slots(white_box, flat_mouse)[0].quadrants) == 1

    # Scenario 1 (Plan B): mouse + bracket (with pen queued -> reserve_strip_for_thin=True) -> pen #1 -> pen #2
    s_mouse = generate_box_drop_slots(white_box, mouse, reserve_strip_for_thin=True)[0]
    rec_mouse = PlacedBoxDrop(xy=s_mouse.xy, quadrants=s_mouse.quadrants, is_thin=False, footprint_xy=s_mouse.footprint_xy)

    s_bracket = generate_box_drop_slots(
        white_box, bracket, placed_drops=[rec_mouse], reserve_strip_for_thin=True
    )[0]
    rec_bracket = PlacedBoxDrop(xy=s_bracket.xy, quadrants=s_bracket.quadrants, is_thin=False, footprint_xy=s_bracket.footprint_xy)
    # Mouse + bracket must pack into the SAME long-axis half-strip (either {0,1} or {2,3}), leaving the other half completely free
    reg_quads = s_mouse.quadrants | s_bracket.quadrants
    assert reg_quads in (frozenset({0, 1}), frozenset({2, 3})), f"Expected same-side packing, got {reg_quads}"

    s_pen1 = generate_box_drop_slots(white_box, pen, placed_drops=[rec_mouse, rec_bracket])[0]
    assert s_pen1.quadrants.isdisjoint(reg_quads), f"Pen #1 overlapped regular quadrants: {s_pen1.quadrants} vs {reg_quads}"
    assert s_pen1.strict_yaw is True
    assert s_pen1.slot_kind.startswith("strip_long_")
    rec_pen1 = PlacedBoxDrop(xy=s_pen1.xy, quadrants=s_pen1.quadrants, is_thin=True, footprint_xy=s_pen1.footprint_xy)

    # Pen #2 shares ONLY the pen half-strip via a parallel sub-lane (never touches regular items or walls)
    s_pen2 = generate_box_drop_slots(white_box, pen, placed_drops=[rec_mouse, rec_bracket, rec_pen1])[0]
    assert s_pen2.quadrants.isdisjoint(reg_quads), f"Pen #2 invaded regular quadrants: {s_pen2.quadrants} vs {reg_quads}"
    assert s_pen2.slot_kind.startswith("strip_thin_sublane_")
    assert abs(s_pen2.xy[1] - s_pen1.xy[1]) >= 0.010
    assert abs(s_pen2.xy[1] - float(white_box.center_base[1])) <= 0.50 * white_box.span_xy_m[1] - 0.044

    # Scenario 5 (Screwdriver: thicker handle h=3.4cm >= 3.2cm, length=16.5cm):
    # - Recognized as elongated long item despite h >= 3.2cm
    # - In 19.6x15.4cm white_box (extra_long > 19.6-3.2), selects center diagonal strip so ends never clip rim
    # - In 17.2x19.8cm brown_box, selects straight long-axis strip kept >= 6.4 cm away from side walls
    screwdriver = DetectedItem(
        center_base=np.array([-0.20, 0.24, -0.0062], dtype=np.float64),
        table_z_m=-0.0062,
        top_z_m=0.028,
        height_m=0.034,
        width_minor_m=0.028,
        width_major_m=0.165,
        grasp_yaw_rad=0.3,
        centroid_uv=(520.0, 370.0),
        area_px=2100,
        label="screwdriver",
        score=0.92,
        target_box_key="white_box",
    )
    brown_box = DetectedBox(
        center_base=np.array([-0.385, 0.426, -0.0062], dtype=np.float64),
        rim_z_m=0.121,
        span_xy_m=(0.172, 0.198),
        centroid_uv=(750.0, 320.0),
        score=0.95,
        label="brown_box",
    )
    assert is_long_thin_for_box(screwdriver, white_box) is True
    s_sd_white = generate_box_drop_slots(white_box, screwdriver)[0]
    assert s_sd_white.slot_kind.startswith("strip_diag_")
    assert np.allclose(s_sd_white.xy, white_box.center_base[:2], atol=1e-4)
    s_sd_brown = generate_box_drop_slots(brown_box, screwdriver)[0]
    assert s_sd_brown.slot_kind.startswith("strip_long_")
    assert abs(s_sd_brown.xy[0] - float(brown_box.center_base[0])) <= 0.0221
    assert abs(s_sd_brown.xy[0] - float(brown_box.center_base[0])) <= 0.50 * brown_box.span_xy_m[0] - 0.050

    # Scenario 2 (Bidirectional): pen placed FIRST -> mouse must avoid BOTH quadrants of the pen's strip
    s_first_pen = generate_box_drop_slots(white_box, pen)[0]
    assert len(s_first_pen.quadrants) == 2
    rec_first_pen = PlacedBoxDrop(xy=s_first_pen.xy, quadrants=s_first_pen.quadrants, is_thin=True, footprint_xy=s_first_pen.footprint_xy)
    s_after_mouse = generate_box_drop_slots(white_box, mouse, placed_drops=[rec_first_pen])[0]
    assert s_after_mouse.quadrants.isdisjoint(s_first_pen.quadrants)

    # Scenario 3 (Diagonal fallback): when 2 regular items occupy opposite diagonals (Plan A / no pen queued),
    # an unexpected pen selects the open diagonal channel with strict diagonal yaw.
    s_m_diag = generate_box_drop_slots(white_box, mouse, reserve_strip_for_thin=False)[0]
    rec_m_diag = PlacedBoxDrop(xy=s_m_diag.xy, quadrants=s_m_diag.quadrants, is_thin=False, footprint_xy=s_m_diag.footprint_xy)
    s_b_diag = generate_box_drop_slots(
        white_box, bracket, placed_drops=[rec_m_diag], reserve_strip_for_thin=False
    )[0]
    rec_b_diag = PlacedBoxDrop(xy=s_b_diag.xy, quadrants=s_b_diag.quadrants, is_thin=False, footprint_xy=s_b_diag.footprint_xy)
    diag_reg = s_m_diag.quadrants | s_b_diag.quadrants
    assert diag_reg in (frozenset({0, 3}), frozenset({1, 2}))
    s_pen_diag = generate_box_drop_slots(white_box, pen, placed_drops=[rec_m_diag, rec_b_diag])[0]
    assert s_pen_diag.quadrants.isdisjoint(diag_reg)
    assert s_pen_diag.slot_kind.startswith("strip_diag_")
    assert s_pen_diag.strict_yaw is True

    # Scenario 4 (Short thin item): fits in 1 single quadrant and avoids occupied regular quadrant
    s_eraser = generate_box_drop_slots(white_box, eraser, placed_drops=[rec_mouse])[0]
    assert len(s_eraser.quadrants) == 1
    assert s_eraser.quadrants.isdisjoint(rec_mouse.quadrants)


def test_default_d435i_camera_profile_and_roundtrip() -> None:
    """Verifies the active default camera profile points to RealSense D435I (406122071187)."""
    from litearm_sim2real.pick_place_box import PickPlaceBoxController

    assert DEFAULT_CONFIG_DIR == D435I_CONFIG_DIR
    assert REALSENSE_SERIAL_DEFAULT == "406122071187"
    cfg = load_camera_config(DEFAULT_CONFIG_DIR)
    assert "D435I" in cfg.camera_model
    assert cfg.camera_serial == "406122071187"
    assert abs(cfg.depth_scale - 1e-3) < 1e-6

    ctrl = PickPlaceBoxController(skip_safety_setup=True)
    cam = ctrl.cal.camera
    assert cam.extrinsics_calibrated is True
    assert cam.camera_serial == "406122071187"
    cam.validate_camera_match(live_serial=cfg.camera_serial, live_k=cfg.k_mat)

    pt_r = cam.ray_plane_to_base(640.0, 360.0, 0.0)
    uv_r = cam.base_to_pixel(pt_r)
    assert float(np.linalg.norm(uv_r - np.array([640.0, 360.0]))) < 0.02


def test_radial_gravity_sag_lowers_near_base_ultra_thin_pick_safely() -> None:
    """Near-base ultra-thin picks scale gravity sag by reach while far reaches keep full sag."""
    from litearm_sim2real.constants import PAD_TCP_OFFSET_Z_M, TIP_TCP_OFFSET_Z_M
    from litearm_sim2real.pick_place_box import (
        OBSERVE_POSE_Q,
        DetectedBox,
        DetectedItem,
        PickPlaceBoxController,
    )
    from litearm_sim2real.safety import effective_gravity_sag_z

    assert abs(effective_gravity_sag_z((0.0, 0.16), 0.005) - 0.00125) < 1e-6
    assert abs(effective_gravity_sag_z((-0.0844, 0.1994), 0.005) - 0.001956) < 5e-5
    assert abs(effective_gravity_sag_z((-0.35, 0.30), 0.005) - 0.0050) < 1e-6

    fixed_z = -0.0085
    ctrl = PickPlaceBoxController(
        config_dir=DEFAULT_CONFIG_DIR,
        skip_safety_setup=True,
        table_z_m=fixed_z - 0.0020,
        gravity_sag_z_m=0.0050,
        safety_gravity_sag_z_m=0.0050,
    )
    box = DetectedBox(
        center_base=np.array([-0.418, 0.400, fixed_z], dtype=np.float64),
        rim_z_m=0.116,
        span_xy_m=(0.18, 0.20),
        centroid_uv=(300.0, 500.0),
        score=0.95,
        label="brown_box",
    )

    # Near-base 9 mm pen from run 20261209_140252: r=0.216 m
    pen_near = DetectedItem(
        center_base=np.array([-0.0844, 0.1994, fixed_z], dtype=np.float64),
        table_z_m=fixed_z,
        top_z_m=fixed_z + 0.010,
        height_m=0.010,
        width_minor_m=0.009,
        width_major_m=0.140,
        grasp_yaw_rad=np.deg2rad(35.0),
        centroid_uv=(640.0, 360.0),
        area_px=900,
        label="pen",
        score=0.95,
        target_box_key="brown_box",
    )
    plan_near = ctrl.plan_pick_and_place(
        pen_near, box, q_start=OBSERVE_POSE_Q, q_return=OBSERVE_POSE_Q
    )
    t_near = ctrl.safety.fk_pad_tcp(plan_near.q_pick)
    tip_near = t_near[:3, 3] + t_near[:3, 2] * (TIP_TCP_OFFSET_Z_M - PAD_TCP_OFFSET_Z_M)
    # Commanded tip is ~3.55 mm above fixed_table_z (physical ~1.6 mm after ~1.95 mm sag),
    # well below the 4.5 mm equator of a 9 mm pen and strictly above the radial safety floor.
    assert 0.0030 <= (tip_near[2] - fixed_z) <= 0.0042
    assert ctrl.safety.check_joints_safe(plan_near.q_pick) is None

    # Far-reach pen (r=0.461 m) retains full 5.0 mm gravity sag compensation
    pen_far = DetectedItem(
        center_base=np.array([-0.350, 0.300, fixed_z], dtype=np.float64),
        table_z_m=fixed_z,
        top_z_m=fixed_z + 0.010,
        height_m=0.010,
        width_minor_m=0.009,
        width_major_m=0.140,
        grasp_yaw_rad=np.deg2rad(35.0),
        centroid_uv=(500.0, 360.0),
        area_px=900,
        label="pen",
        score=0.95,
        target_box_key="brown_box",
    )
    plan_far = ctrl.plan_pick_and_place(
        pen_far, box, q_start=OBSERVE_POSE_Q, q_return=OBSERVE_POSE_Q
    )
    t_far = ctrl.safety.fk_pad_tcp(plan_far.q_pick)
    tip_far = t_far[:3, 3] + t_far[:3, 2] * (TIP_TCP_OFFSET_Z_M - PAD_TCP_OFFSET_Z_M)
    assert (tip_far[2] - fixed_z) >= 0.0060
    assert (tip_far[2] - tip_near[2]) >= 0.0025

    # Hard radial safety floor still blocks pushing tip below local sag-compensated table height
    bad_pad = t_near[:3, 3].copy()
    bad_pad[2] = (
        ctrl.safety.min_allowed_tip_z(pen_near.center_base[:2])
        + (TIP_TCP_OFFSET_Z_M - PAD_TCP_OFFSET_Z_M)
        - 0.0025
    )
    q_bad = ctrl.safety.solve_se3_ik(
        bad_pad, t_near[:3, :3], q_seed=plan_near.q_pick, enforce_safety=False, only_given_seed=True
    )
    viol = ctrl.safety.check_joints_safe(q_bad)
    assert viol is not None and viol.reason == "tip_table_clearance"


def test_right_detection_roi_reaches_before_camera_base_and_excludes_stand() -> None:
    """Workspace ROI extends to x=+0.37 m (3 cm before camera base) while excluding stand at >=0.40 m."""
    from dataclasses import dataclass

    from conveyor_sorting.perception.async_scene_analyzer import NovelForegroundTracker
    from litearm_sim2real.pick_place_box import (
        DEFAULT_SORTING_ROI_BASE_XY,
        detect_items_and_boxes_rgbd_with_stats,
    )

    cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True).camera
    tracker = NovelForegroundTracker(cal)
    assert DEFAULT_SORTING_ROI_BASE_XY[1] == 0.37
    assert tracker.roi_base_xy == DEFAULT_SORTING_ROI_BASE_XY

    h, w = 720, 1280
    u_g, v_g = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z_tbl = -0.0085
    # Ray-intersect z_tbl cleanly so depth matches the calibrated D405 tabletop
    t_cam = cal.r_base_cam
    p0 = cal.p_base_cam
    fx, fy, cx_k, cy_k = cal.k_mat[0, 0], cal.k_mat[1, 1], cal.k_mat[0, 2], cal.k_mat[1, 2]
    dirs_cam = np.stack([(u_g - cx_k) / fx, (v_g - cy_k) / fy, np.ones_like(u_g)], axis=-1)
    dirs_base = dirs_cam @ t_cam.T
    depth_m = ((z_tbl - p0[2]) / np.where(np.abs(dirs_base[..., 2]) > 1e-5, dirs_base[..., 2], -1.0)).astype(
        np.float32
    )
    rgb = np.full((h, w, 3), 220, dtype=np.uint8)

    # Paint valid object at x=+0.173, y=+0.297 (rightmost bread) and fixture on stand at x=+0.415, y=+0.290
    uv_bread = cal.base_to_pixel(np.array([0.173, 0.297, z_tbl + 0.03]))
    uv_stand = cal.base_to_pixel(np.array([0.415, 0.290, z_tbl + 0.03]))
    bu, bv = int(round(uv_bread[0])), int(round(uv_bread[1]))
    su, sv = int(round(uv_stand[0])), int(round(uv_stand[1]))
    m_bread = np.zeros((h, w), dtype=bool)
    m_bread[bv - 22 : bv + 22, bu - 22 : bu + 22] = True
    m_stand = np.zeros((h, w), dtype=bool)
    m_stand[sv - 22 : sv + 22, su - 22 : su + 22] = True
    depth_m[m_bread] -= 0.045
    depth_m[m_stand] -= 0.045

    @dataclass
    class _Det:
        prompt: str
        score: float
        mask: np.ndarray

    @dataclass
    class _Resp:
        detections: list
        timing_ms: dict

    class _FakeSAM3:
        def __init__(self):
            self.last_crop = None

        def segment(self, rgb_in, **kwargs):
            self.last_crop = kwargs.get("crop_xyxy")
            return _Resp(
                detections=[
                    _Det("snack", 0.92, m_bread),
                    _Det("object", 0.92, m_stand),
                ],
                timing_ms={},
            )

    sam = _FakeSAM3()
    items, _, _ = detect_items_and_boxes_rgbd_with_stats(
        rgb,
        depth_m,
        cal,
        sam3_client=sam,
        box_prompts_by_key={"white_box": ("white box",)},
        item_prompt_to_box={"snack": "", "object": ""},
        fixed_table_z_m=z_tbl,
    )
    assert sam.last_crop is not None
    # SAM 3 crop covers the bread well inside x=+0.37m while staying strictly left of stand pixel (~934 px)
    assert sam.last_crop[2] >= bu + 10
    assert sam.last_crop[2] < su
    assert len(items) == 1
    assert abs(float(items[0].center_base[0]) - 0.173) < 0.025


def test_shallow_wooden_tray_and_clear_glass_plate_receptacle_detection() -> None:
    """Adapts shallow wooden trays (~1.8 cm) and transparent glass plates (with depth holes) as receptacles."""
    from dataclasses import dataclass

    from conveyor_sorting.cli.sort_items_boxes_live import DEFAULT_BOX_PROMPTS
    from litearm_sim2real.pick_place_box import (
        classify_items_with_qwen,
        detect_items_and_boxes_rgbd_with_stats,
    )

    assert "wooden tray" in DEFAULT_BOX_PROMPTS["brown_box"]
    assert "clear glass plate" in DEFAULT_BOX_PROMPTS["white_box"]
    assert "glass bowl" in DEFAULT_BOX_PROMPTS["white_box"]

    cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True).camera
    h, w = 720, 1280
    u_g, v_g = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z_tbl = -0.0085
    t_cam = cal.r_base_cam
    p0 = cal.p_base_cam
    fx, fy, cx_k, cy_k = cal.k_mat[0, 0], cal.k_mat[1, 1], cal.k_mat[0, 2], cal.k_mat[1, 2]
    dirs_cam = np.stack([(u_g - cx_k) / fx, (v_g - cy_k) / fy, np.ones_like(u_g)], axis=-1)
    dirs_base = dirs_cam @ t_cam.T
    depth_m = ((z_tbl - p0[2]) / np.where(np.abs(dirs_base[..., 2]) > 1e-5, dirs_base[..., 2], -1.0)).astype(
        np.float32
    )
    pts_all = cal.project_depth_grid_to_base(depth_m, stride=1, dtype=np.float64)
    rgb = np.full((h, w, 3), 220, dtype=np.uint8)

    # 1) Shallow wooden tray at (-0.17, 0.49), 30x20 cm, 1.8 cm wall height
    m_tray = (
        (pts_all[..., 0] >= -0.32)
        & (pts_all[..., 0] <= -0.02)
        & (pts_all[..., 1] >= 0.39)
        & (pts_all[..., 1] <= 0.59)
    )
    depth_m[m_tray] -= 0.018

    # 2) Clear glass plate at (+0.17, 0.49), diameter 20 cm, with heavy transparent D405 depth holes (d=0)
    dist_plate = np.hypot(pts_all[..., 0] - 0.17, pts_all[..., 1] - 0.49)
    m_plate = dist_plate <= 0.10
    depth_m[m_plate] = 0.0  # simulate near-total depth dropout over transparent glass

    # 3) One item outside both trays at (+0.05, 0.30)
    uv_item = cal.base_to_pixel(np.array([0.05, 0.30, z_tbl + 0.04]))
    iu, iv = int(round(uv_item[0])), int(round(uv_item[1]))
    m_item = np.zeros((h, w), dtype=bool)
    m_item[iv - 22 : iv + 22, iu - 22 : iu + 22] = True
    depth_m[m_item] -= 0.055

    @dataclass
    class _Det:
        prompt: str
        score: float
        mask: np.ndarray

    @dataclass
    class _Resp:
        detections: list
        timing_ms: dict

    class _FakeSAM3:
        def segment(self, rgb_in, **kwargs):
            return _Resp(
                detections=[
                    _Det("wooden tray", 0.94, m_tray),
                    _Det("clear glass plate", 0.91, m_plate),
                    _Det("food", 0.93, m_item),
                ],
                timing_ms={},
            )

    items, boxes, _ = detect_items_and_boxes_rgbd_with_stats(
        rgb,
        depth_m,
        cal,
        sam3_client=_FakeSAM3(),
        box_prompts_by_key=DEFAULT_BOX_PROMPTS,
        item_prompt_to_box={"food": ""},
        fixed_table_z_m=z_tbl,
    )
    assert set(boxes.keys()) == {"brown_box", "white_box"}
    assert boxes["brown_box"].matched_prompt == "wooden tray"
    assert abs(float(boxes["brown_box"].center_base[0]) - (-0.17)) < 0.03
    assert boxes["brown_box"].rim_z_m >= z_tbl + 0.012
    assert boxes["white_box"].matched_prompt == "clear glass plate"
    assert abs(float(boxes["white_box"].center_base[0]) - 0.17) < 0.03
    assert boxes["white_box"].rim_z_m >= z_tbl + 0.025
    assert len(items) == 1

    captured_boxes = {}

    class _FakeQwen:
        def classify_and_route_batch(self, rgb_in, objects, available_boxes, **kwargs):
            captured_boxes.update(available_boxes)
            from conveyor_sorting.perception.qwen_vlm_client import VLMBatchResult, VLMObjectClassification

            return VLMBatchResult(
                classifications={
                    1: VLMObjectClassification(
                        index=1, object_name="bread", category="food", target_box="white_box", confidence=0.95
                    )
                },
                raw_text="1|bread|food|white_box",
                wall_ms=10.0,
                server_timing_ms={},
                box_themes={"white_box": "food", "brown_box": "beverage"},
            )

    routed, _, _ = classify_items_with_qwen(
        rgb,
        items,
        boxes,
        _FakeQwen(),
    )
    assert "wooden tray" in captured_boxes["brown_box"]
    assert "clear glass plate" in captured_boxes["white_box"]
    assert routed[0].target_box_key == "white_box"


def test_round_gift_box_single_receptacle_detection() -> None:
    """Round gift box (e.g. shredded-paper filled circular box) maps to white_box via DEFAULT_BOX_PROMPTS."""
    from dataclasses import dataclass

    from conveyor_sorting.cli.sort_items_boxes_live import DEFAULT_BOX_PROMPTS
    from litearm_sim2real.pick_place_box import detect_items_and_boxes_rgbd_with_stats

    for prompt in ("open round box", "round box", "round gift box", "round container"):
        assert prompt in DEFAULT_BOX_PROMPTS["white_box"]
    assert "round cardboard box" in DEFAULT_BOX_PROMPTS["brown_box"]

    cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True).camera
    h, w = 720, 1280
    u_g, v_g = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z_tbl = -0.0085
    t_cam = cal.r_base_cam
    p0 = cal.p_base_cam
    fx, fy, cx_k, cy_k = cal.k_mat[0, 0], cal.k_mat[1, 1], cal.k_mat[0, 2], cal.k_mat[1, 2]
    dirs_cam = np.stack([(u_g - cx_k) / fx, (v_g - cy_k) / fy, np.ones_like(u_g)], axis=-1)
    dirs_base = dirs_cam @ t_cam.T
    depth_m = ((z_tbl - p0[2]) / np.where(np.abs(dirs_base[..., 2]) > 1e-5, dirs_base[..., 2], -1.0)).astype(
        np.float32
    )
    pts_all = cal.project_depth_grid_to_base(depth_m, stride=1, dtype=np.float64)
    rgb = np.full((h, w, 3), 220, dtype=np.uint8)

    # Single round gift box at (-0.067, 0.512), diameter ~0.20 m, filled/rim ~8.0 cm tall
    uv_round = cal.base_to_pixel(np.array([-0.067, 0.512, z_tbl + 0.080]))
    ru, rv = int(round(uv_round[0])), int(round(uv_round[1]))
    dz_per_d = np.where(np.abs(dirs_base[..., 2]) > 1e-5, dirs_base[..., 2], -1.0)
    m_round = np.hypot(u_g - ru, v_g - rv) <= 105.0
    depth_m[m_round] = (((z_tbl + 0.080) - p0[2]) / dz_per_d[m_round]).astype(np.float32)

    @dataclass
    class _Det:
        prompt: str
        score: float
        mask: np.ndarray

    @dataclass
    class _Resp:
        detections: list
        timing_ms: dict

    class _FakeSAM3:
        def segment(self, rgb_in, **kwargs):
            return _Resp(detections=[_Det("open round box", 0.51, m_round)], timing_ms={})

    _, boxes, _ = detect_items_and_boxes_rgbd_with_stats(
        rgb,
        depth_m,
        cal,
        sam3_client=_FakeSAM3(),
        box_prompts_by_key=DEFAULT_BOX_PROMPTS,
        item_prompt_to_box={"bottle": ""},
        fixed_table_z_m=z_tbl,
    )
    assert set(boxes.keys()) == {"white_box"}
    assert boxes["white_box"].matched_prompt == "open round box"
    assert abs(float(boxes["white_box"].center_base[0]) - (-0.067)) < 0.035
    assert abs(float(boxes["white_box"].center_base[1]) - 0.512) < 0.035
    assert boxes["white_box"].rim_z_m >= z_tbl + 0.060



def test_tall_transparent_bottle_height_ceiling_and_flying_pixel_rescue() -> None:
    """Tall standing bottles (21–24 cm, even with top-5% stereo spikes) survive detection while >26 cm poles drop."""
    from dataclasses import dataclass

    from litearm_sim2real.pick_place_box import detect_items_and_boxes_rgbd_with_stats

    cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True).camera
    h, w = 720, 1280
    u_g, v_g = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z_tbl = -0.0085
    t_cam = cal.r_base_cam
    p0 = cal.p_base_cam
    fx, fy, cx_k, cy_k = cal.k_mat[0, 0], cal.k_mat[1, 1], cal.k_mat[0, 2], cal.k_mat[1, 2]
    dirs_cam = np.stack([(u_g - cx_k) / fx, (v_g - cy_k) / fy, np.ones_like(u_g)], axis=-1)
    dirs_base = dirs_cam @ t_cam.T
    dz_per_d = np.where(np.abs(dirs_base[..., 2]) > 1e-5, dirs_base[..., 2], -1.0)
    # Synthetic raw depth: the projection pipeline adds cal.depth_z_bias_m, so subtract it
    # here to keep the painted geometry at the intended physical heights.
    depth_m = (((z_tbl - p0[2]) / dz_per_d) - float(cal.depth_z_bias_m)).astype(np.float32)
    rgb = np.full((h, w, 3), 220, dtype=np.uint8)

    def _paint_cylinder(x0: float, y0: float, height: float, spike_frac: float = 0.0) -> np.ndarray:
        uv = cal.base_to_pixel(np.array([x0, y0, z_tbl + height]))
        iu, iv = int(round(uv[0])), int(round(uv[1]))
        m = np.zeros((h, w), dtype=bool)
        m[iv - 24 : iv + 24, iu - 24 : iu + 24] = True
        target_z = z_tbl + height
        depth_m[m] = (
            ((target_z - p0[2]) / dz_per_d[m]) - float(cal.depth_z_bias_m)
        ).astype(np.float32)
        if spike_frac > 0.0:
            ys_m, xs_m = np.where(m)
            n_spike = max(1, int(round(spike_frac * len(xs_m))))
            spike_z = z_tbl + 0.32
            depth_m[ys_m[:n_spike], xs_m[:n_spike]] = (
                ((spike_z - p0[2]) / dz_per_d[ys_m[:n_spike], xs_m[:n_spike]])
                - float(cal.depth_z_bias_m)
            ).astype(np.float32)
        return m

    # 1) 22.8 cm standing bottle (previously dropped by old 0.22 m ceiling)
    m_bottle_23 = _paint_cylinder(-0.24, 0.25, 0.228)
    # 2) 21.4 cm transparent bottle with 7% stereo flying pixels at 32 cm -> rescued via h90!
    m_bottle_spike = _paint_cylinder(-0.08, 0.27, 0.214, spike_frac=0.07)
    # 3) Genuine 34 cm tall fixture -> must still be rejected with item_drop_counts["height"] >= 1
    m_pole_34 = _paint_cylinder(0.10, 0.28, 0.340)

    @dataclass
    class _Det:
        prompt: str
        score: float
        mask: np.ndarray

    @dataclass
    class _Resp:
        detections: list
        timing_ms: dict

    class _FakeSAM3:
        def segment(self, rgb_in, **kwargs):
            return _Resp(
                detections=[
                    _Det("bottle", 0.94, m_bottle_23),
                    _Det("bottle", 0.91, m_bottle_spike),
                    _Det("object", 0.90, m_pole_34),
                ],
                timing_ms={},
            )

    items, _, stats = detect_items_and_boxes_rgbd_with_stats(
        rgb,
        depth_m,
        cal,
        sam3_client=_FakeSAM3(),
        box_prompts_by_key={"brown_box": ("wooden tray",)},
        item_prompt_to_box={"bottle": "", "object": ""},
        fixed_table_z_m=z_tbl,
    )
    assert len(items) == 2
    heights = sorted(round(float(it.height_m), 3) for it in items)
    assert 0.205 <= heights[0] <= 0.222
    assert 0.220 <= heights[1] <= 0.236
    assert all(it.top_cap_xy is not None for it in items)
    assert stats.item_drop_counts.get("height", 0) >= 1


def test_tall_bottle_pca_fallback_cap_grasp_full_close_and_zero_tilt_lift() -> None:
    """Tall-bottle PCA fallback targets cap/neck, commands full close (0.0), and lifts straight up with <2.5 mm arc."""
    from litearm_sim2real.pick_place_box import (
        DetectedBox,
        DetectedItem,
        OBSERVE_POSE_Q,
        PickPlaceBoxController,
    )

    z_tbl = -0.0085
    ctrl = PickPlaceBoxController(config_dir=D405_CONFIG_DIR, skip_safety_setup=True, table_z_m=z_tbl)
    tray = DetectedBox(
        center_base=np.array([-0.17, 0.49, z_tbl], dtype=np.float64),
        rim_z_m=0.015,
        span_xy_m=(0.30, 0.20),
        centroid_uv=(600.0, 300.0),
        score=0.95,
        label="brown_box",
    )
    # Exact 20261210_101303 C1 transparent bottle pose with top_cap_xy offset slightly by parallax
    bottle = DetectedItem(
        center_base=np.array([-0.2603, 0.2544, z_tbl], dtype=np.float64),
        table_z_m=z_tbl,
        top_z_m=z_tbl + 0.213,
        height_m=0.213,
        width_minor_m=0.051,
        width_major_m=0.055,
        grasp_yaw_rad=0.1,
        centroid_uv=(280.0, 440.0),
        area_px=4200,
        label="bottle",
        score=0.95,
        target_box_key="brown_box",
        grasp_source="pca_fallback",
        top_cap_xy=(-0.252, 0.251),
    )

    plan = ctrl.plan_pick_and_place(bottle, tray, q_start=OBSERVE_POSE_Q, q_return=OBSERVE_POSE_Q)
    assert plan.grasp_source == "pca_fallback"
    assert plan.grip_norm_closed == 0.0

    t_pick = ctrl.safety.fk_pad_tcp(plan.q_pick)
    t_lift = ctrl.safety.fk_pad_tcp(plan.q_lift)
    p_pick = t_pick[:3, 3]
    # XY targets top_cap_xy, Z targets cap/neck (~top_z - 3.2 cm + sag), NOT 0.55*h mid-body!
    assert np.hypot(p_pick[0] - (-0.252), p_pick[1] - 0.251) < 0.003
    sag_p = ctrl.effective_gravity_sag_z((-0.2603, 0.2544))
    assert abs(p_pick[2] - (bottle.top_z_m - 0.032 + sag_p)) < 0.003

    # Lift preserves pick tilt (< 1 deg change) and produces < 2.5 mm lateral arc
    pick_tilt = float(np.rad2deg(np.arccos(np.clip(-t_pick[2, 2], -1.0, 1.0))))
    lift_tilt = float(np.rad2deg(np.arccos(np.clip(-t_lift[2, 2], -1.0, 1.0))))
    assert abs(lift_tilt - pick_tilt) < 1.0
    max_lat_arc = max(
        float(
            np.hypot(
                ctrl.safety.fk_pad_tcp((1.0 - u) * plan.q_pick + u * plan.q_lift)[0, 3] - p_pick[0],
                ctrl.safety.fk_pad_tcp((1.0 - u) * plan.q_pick + u * plan.q_lift)[1, 3] - p_pick[1],
            )
        )
        for u in np.linspace(0.0, 1.0, 21)
    )
    assert max_lat_arc < 0.0025

    # Also verify tall cardboard box (rim_z = 0.124 m) plans safely with zero safety violations
    tall_box = DetectedBox(
        center_base=np.array([-0.35, 0.42, z_tbl], dtype=np.float64),
        rim_z_m=0.124,
        span_xy_m=(0.18, 0.20),
        centroid_uv=(780.0, 300.0),
        score=0.95,
        label="brown_box",
    )
    plan_tall_box = ctrl.plan_pick_and_place(bottle, tall_box, q_start=OBSERVE_POSE_Q, q_return=OBSERVE_POSE_Q)
    assert plan_tall_box.grip_norm_closed == 0.0
    assert ctrl.safety.check_path_safe(plan_tall_box.q_pick, plan_tall_box.q_lift, steps=16, gripper_norm=0.0) is None


def test_damped_drop_descent_settle_payload_defaults_and_table_z() -> None:
    """Deep drops scale duration by vertical dz (<=0.14 m/s), settle before release, and configure LiteGrip payload."""
    from litearm_sim2real.constants import (
        ARM_JOINTS,
        GOAL_POSITION_KEYS,
        GRIPPER_JOINT,
        JOINT_POSITION_KEYS,
        LITEGRIP_PAYLOAD_COM_M,
        LITEGRIP_PAYLOAD_MASS_KG,
    )
    from litearm_sim2real.pick_place_box import (
        DetectedBox,
        DetectedItem,
        OBSERVE_POSE_Q,
        PickPlaceBoxController,
    )
    from litearm_sim2real.real_devices import LiteArmRealFollowerDevice

    assert 0.50 <= LITEGRIP_PAYLOAD_MASS_KG <= 0.65
    assert LITEGRIP_PAYLOAD_COM_M[2] > 0.03

    z_tbl = -0.0010
    ctrl = PickPlaceBoxController(
        config_dir=D405_CONFIG_DIR,
        skip_safety_setup=True,
        table_z_m=z_tbl - 0.0020,
        gravity_sag_z_m=0.0050,
        safety_gravity_sag_z_m=0.0050,
        motion_time_scale=0.60,
        max_joint_speed_rad_s=1.20,
    )
    follower = LiteArmRealFollowerDevice(safety=ctrl.safety, enable_motion=False)
    assert follower._payload_mass_kg == LITEGRIP_PAYLOAD_MASS_KG
    assert follower._payload_com_m == LITEGRIP_PAYLOAD_COM_M

    # Reproduce 105554 C3 deep drop (~22.8 cm) above a previously placed 21 cm bottle
    white_box = DetectedBox(
        center_base=np.array([-0.217, 0.508, z_tbl], dtype=np.float64),
        rim_z_m=0.058,
        span_xy_m=(0.21, 0.21),
        centroid_uv=(340.0, 200.0),
        score=0.95,
        label="white_box",
    )
    burger = DetectedItem(
        center_base=np.array([-0.2626, 0.2686, z_tbl], dtype=np.float64),
        table_z_m=z_tbl,
        top_z_m=z_tbl + 0.086,
        height_m=0.086,
        width_minor_m=0.064,
        width_major_m=0.068,
        grasp_yaw_rad=0.0,
        centroid_uv=(270.0, 400.0),
        area_px=3000,
        label="food",
        score=0.95,
        target_box_key="white_box",
    )
    plan = ctrl.plan_pick_and_place(
        burger, white_box, q_start=OBSERVE_POSE_Q, q_return=OBSERVE_POSE_Q, placed_max_top_z_m=0.2065
    )

    class _RecordingDL:
        def __init__(self, q0):
            self.meas = {JOINT_POSITION_KEYS[j]: float(q0[i]) for i, j in enumerate(ARM_JOINTS)}
            self.meas[JOINT_POSITION_KEYS[GRIPPER_JOINT]] = 1.0
            self.q_prev = q0.copy()
            self.phase_steps: dict[str, int] = {}
            self.max_drop_step_rad = 0.0
            self.cur_label = ""

        def begin_stepping(self):
            return dict(self.meas)

        def step(self, cmd):
            q_new = np.array([float(cmd[GOAL_POSITION_KEYS[j]]) for j in ARM_JOINTS], dtype=np.float64)
            if self.cur_label == "descend_drop":
                self.max_drop_step_rad = max(self.max_drop_step_rad, float(np.max(np.abs(q_new - self.q_prev))))
            self.q_prev = q_new
            for i, j in enumerate(ARM_JOINTS):
                self.meas[JOINT_POSITION_KEYS[j]] = float(q_new[i])
            self.meas[JOINT_POSITION_KEYS[GRIPPER_JOINT]] = float(cmd[GOAL_POSITION_KEYS[GRIPPER_JOINT]])
            return dict(self.meas)

        def end_stepping(self):
            pass

    dl = _RecordingDL(OBSERVE_POSE_Q)
    ctrl._frame_stride = 1
    seen_order: list[str] = []

    def _cb(_m, lbl: str) -> None:
        dl.cur_label = lbl
        dl.phase_steps[lbl] = dl.phase_steps.get(lbl, 0) + 1
        if not seen_order or seen_order[-1] != lbl:
            seen_order.append(lbl)

    res = ctrl.execute_plan(dl, plan, stage="full", frame_callback=_cb, initial_q_cmd=OBSERVE_POSE_Q)
    assert res["status"] == "done"
    # Deep ~22.8 cm drop must take >= 1.4 s (>= 70 steps @ 50 Hz) instead of old 0.51 s (~25 steps)
    assert dl.phase_steps.get("descend_drop", 0) >= 70
    # drop_settle must occur between descend_drop and release
    assert "drop_settle" in seen_order
    assert seen_order.index("descend_drop") < seen_order.index("drop_settle") < seen_order.index("release")
    # Peak joint speed during descend_drop stays strictly under 1.0 rad/s (<= 0.020 rad per 20 ms tick)
    assert dl.max_drop_step_rad / 0.02 <= 1.0


def test_heavy_lying_spray_bottle_equator_grip_and_centered_round_box_drop() -> None:
    """Heavy lying spray bottle grips equator firmly (~40N) and centers full length+nozzle in round box."""
    from types import SimpleNamespace

    from conveyor_sorting.perception.graspgen_client import GraspGenResponse
    from litearm_sim2real.pick_place_box import (
        DetectedBox,
        DetectedItem,
        OBSERVE_POSE_Q,
        PickPlaceBoxController,
        PlacedBoxDrop,
        enrich_item_with_graspgen,
        generate_box_drop_slots,
        is_long_lying_for_box,
        is_long_thin_for_box,
    )

    round_box = DetectedBox(
        center_base=np.array([-0.024, 0.480, -0.001], dtype=np.float64),
        rim_z_m=0.071,
        span_xy_m=(0.213, 0.187),
        centroid_uv=(600.0, 200.0),
        score=0.52,
        label="white_box",
        matched_prompt="open round box",
    )
    # 19.5 cm lying spray bottle (heavy body center at y=0.31, low nozzle pulls full midpoint to y=0.28)
    spray_bottle = DetectedItem(
        center_base=np.array([0.185, 0.310, -0.001], dtype=np.float64),
        table_z_m=-0.001,
        top_z_m=0.071,  # 7.2 cm stereo height on a 4.5 cm cylinder
        height_m=0.072,
        width_minor_m=0.045,
        width_major_m=0.145,
        grasp_yaw_rad=0.0,  # jaw X, bottle barrel Y
        centroid_uv=(760.0, 380.0),
        area_px=3800,
        label="bottle",
        score=0.94,
        target_box_key="white_box",
        vlm_category="beverage",
        vlm_confidence=0.95,
        full_center_xy=(0.185, 0.280),
        full_length_m=0.195,
        full_axis_yaw_rad=0.5 * np.pi,
    )
    assert is_long_thin_for_box(spray_bottle, round_box) is False
    assert is_long_lying_for_box(spray_bottle, round_box) is True

    # Even with 3 smaller items already placed in quadrants Q1, Q2, Q4, extra-long bottle picks centered slot
    prior = [
        PlacedBoxDrop(xy=(0.014, 0.442), quadrants=frozenset({0}), is_thin=False),
        PlacedBoxDrop(xy=(-0.062, 0.442), quadrants=frozenset({1}), is_thin=False),
        PlacedBoxDrop(xy=(-0.062, 0.506), quadrants=frozenset({3}), is_thin=False),
    ]
    slots = generate_box_drop_slots(round_box, spray_bottle, placed_drops=prior)
    assert slots[0].slot_kind.startswith(("strip_center_", "strip_diag_"))
    assert np.allclose(slots[0].xy, round_box.center_base[:2], atol=1e-4)

    ctrl = PickPlaceBoxController(
        config_dir=D405_CONFIG_DIR,
        skip_safety_setup=True,
        table_z_m=-0.003,
        gravity_sag_z_m=0.005,
        safety_gravity_sag_z_m=0.005,
    )
    plan = ctrl.plan_pick_and_place(
        spray_bottle, round_box, q_start=OBSERVE_POSE_Q, placed_drops=prior
    )
    fk_pick = ctrl.safety.fk_pad_tcp(plan.q_pick)
    fk_drop = ctrl.safety.fk_pad_tcp(plan.q_drop)
    # 1) Rigid bottle MUST NOT use soft 14 N capping; uses full firm clamping
    assert plan.soft_target_force_n == 0.0
    # 2) Pad descends cleanly to cylinder equator (~22-24 mm + sag), not inflated 30+ mm top curve
    assert float(fk_pick[2, 3]) <= spray_bottle.table_z_m + 0.025 + 0.005
    # 3) Off-center grasp (-3 cm from full_center_xy along barrel) is compensated so full bottle
    #    midpoint lands near box center (-0.024, 0.480) -> both base & nozzle stay inside rim!
    axis_pick = np.array([0.0, 1.0])
    s_along = float(np.dot(np.array([0.185, 0.280]) - fk_pick[:2, 3], axis_pick))
    jp = fk_pick[:2, 1] / np.linalg.norm(fk_pick[:2, 1])
    jd = fk_drop[:2, 1] / np.linalg.norm(fk_drop[:2, 1])
    cos_r = float(np.clip(np.dot(jp, jd), -1.0, 1.0))
    sin_r = float(jp[0] * jd[1] - jp[1] * jd[0])
    axis_drop = np.array([cos_r * axis_pick[0] - sin_r * axis_pick[1], sin_r * axis_pick[0] + cos_r * axis_pick[1]])
    landed_mid = fk_drop[:2, 3] + s_along * axis_drop
    assert np.hypot(landed_mid[0] - round_box.center_base[0], landed_mid[1] - round_box.center_base[1]) < 0.015

    # Verify enrich_item_with_graspgen keeps lying bottle within 2.4 cm of CoM and caps pad Z near equator
    k_mat = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_bc = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    p_bc = np.array([0.185, 0.310, 0.60], dtype=np.float64)
    t_bc = np.eye(4, dtype=np.float64)
    t_bc[:3, :3], t_bc[:3, 3] = r_bc, p_bc
    t_cb = np.linalg.inv(t_bc)
    cal = SimpleNamespace(k_mat=k_mat, r_base_cam=r_bc, p_base_cam=p_bc)
    depth_m = np.full((480, 640), 0.60, dtype=np.float32)
    mask = np.zeros((480, 640), dtype=bool)
    mask[200:280, 300:340] = True
    depth_m[200:280, 300:340] = 0.53  # h = 7 cm

    def _gg_pose(pos_ref: np.ndarray) -> np.ndarray:
        t_root = np.eye(4, dtype=np.float64)
        # Panda +Z = -Z_base, +X = +X_base, +Y = -Y_base
        r_ref = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        t_root[:3, :3] = r_ref
        t_root[:3, 3] = pos_ref - (0.10527314 - 0.004) * r_ref[:, 2]
        return t_cb @ t_root

    # Candidate 1: 3.4 cm off-center (old 3.8 cm cap allowed it, now rejected!)
    # Candidate 2: centered at (0.185, 0.310, 0.024) -> accepted!
    g_far = _gg_pose(np.array([0.185, 0.344, 0.024]))
    g_mid = _gg_pose(np.array([0.185, 0.310, 0.024]))

    class _MockGG:
        def predict_from_points(self, pts, **_kw):
            return GraspGenResponse(
                gripper_name="franka_panda",
                grasps_cam=np.stack([g_far, g_mid], axis=0),
                confidences=np.array([0.85, 0.60], dtype=np.float64),
                object_center_cam=np.zeros(3),
                num_object_points=100,
                num_raw_grasps=2,
                collision_filtered=True,
                timing_ms={},
            )

    from dataclasses import replace

    enriched, _ = enrich_item_with_graspgen(
        replace(spray_bottle, mask_bool=mask), depth_m, cal, _MockGG()
    )
    assert len(enriched.graspgen_candidates) == 1
    assert abs(float(enriched.graspgen_candidates[0].pad_pos_ref[1]) - 0.310) < 0.01


def test_black_multi_compartment_organizer_box_detection() -> None:
    """Black 3x2 organizer box maps to brown_box via DEFAULT_BOX_PROMPTS without leaking in-box items."""
    from dataclasses import dataclass

    from conveyor_sorting.cli.sort_items_boxes_live import DEFAULT_BOX_PROMPTS
    from litearm_sim2real.pick_place_box import detect_items_and_boxes_rgbd_with_stats

    for prompt in ("black organizer box", "black compartment box", "black storage box"):
        assert prompt in DEFAULT_BOX_PROMPTS["brown_box"]

    cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True).camera
    h, w = 720, 1280
    u_g, v_g = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z_tbl = -0.001
    t_cam = cal.r_base_cam
    p0 = cal.p_base_cam
    fx, fy, cx_k, cy_k = cal.k_mat[0, 0], cal.k_mat[1, 1], cal.k_mat[0, 2], cal.k_mat[1, 2]
    dirs_cam = np.stack([(u_g - cx_k) / fx, (v_g - cy_k) / fy, np.ones_like(u_g)], axis=-1)
    dirs_base = dirs_cam @ t_cam.T
    dz_per_d = np.where(np.abs(dirs_base[..., 2]) > 1e-5, dirs_base[..., 2], -1.0)
    depth_m = ((z_tbl - p0[2]) / dz_per_d).astype(np.float32)
    rgb = np.full((h, w, 3), 220, dtype=np.uint8)

    # Black organizer box at (-0.035, 0.491), ~27 x 16 cm, ~9 cm rim height
    uv_box = cal.base_to_pixel(np.array([-0.035, 0.491, z_tbl + 0.090]))
    bu, bv = int(round(uv_box[0])), int(round(uv_box[1]))
    m_org = np.zeros((h, w), dtype=bool)
    m_org[bv - 80 : bv + 80, bu - 140 : bu + 140] = True
    depth_m[m_org] = (((z_tbl + 0.090) - p0[2]) / dz_per_d[m_org]).astype(np.float32)

    # Occupied item sitting inside top-left compartment must be suppressed by inside_box
    m_inbox = np.zeros((h, w), dtype=bool)
    m_inbox[bv - 50 : bv - 10, bu - 110 : bu - 65] = True

    @dataclass
    class _Det:
        prompt: str
        score: float
        mask: np.ndarray

    @dataclass
    class _Resp:
        detections: list
        timing_ms: dict

    class _FakeSAM3:
        def segment(self, rgb_in, **kwargs):
            return _Resp(
                detections=[
                    _Det("black organizer box", 0.90, m_org),
                    _Det("tool", 0.85, m_inbox),
                ],
                timing_ms={},
            )

    items, boxes, stats = detect_items_and_boxes_rgbd_with_stats(
        rgb,
        depth_m,
        cal,
        sam3_client=_FakeSAM3(),
        box_prompts_by_key=DEFAULT_BOX_PROMPTS,
        item_prompt_to_box={"tool": ""},
        fixed_table_z_m=z_tbl,
    )
    assert set(boxes.keys()) == {"brown_box"}
    assert boxes["brown_box"].matched_prompt == "black organizer box"
    assert abs(float(boxes["brown_box"].center_base[0]) - (-0.035)) < 0.035
    assert boxes["brown_box"].rim_z_m >= z_tbl + 0.065
    assert len(items) == 0
    assert stats.item_drop_counts.get("inside_box", 0) == 1
