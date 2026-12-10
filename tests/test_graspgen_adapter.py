"""Unit tests for GraspGen -> LiteArm + LiteGrip SE(3) coordinate frame adapter."""

from __future__ import annotations

import os

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from conveyor_sorting.control.litearm_ik import LiteArmIk
from conveyor_sorting.perception.graspgen_client import (
    FRANKA_PANDA_GRIPPER_DEPTH_M,
    LITEGRIP_TIP_BEYOND_PAD_M,
    R_PANDA_TO_CONVEYOR_GTCP_0,
    R_PANDA_TO_CONVEYOR_GTCP_1,
    R_PANDA_TO_LITEGRIP_PAD_0,
    R_PANDA_TO_LITEGRIP_PAD_1,
    convert_graspgen_to_litegrip,
)
from conveyor_sorting.simulation.multi_item_scene import MultiItemSortingScene
from litearm_sim2real.config_cal import MountPlane
from litearm_sim2real.safety import LiteArmSafetyAndIk


def _make_panda_root_from_tcp(
    p_tcp_ref: np.ndarray,
    approach_ref: np.ndarray,
    jaw_axis_ref: np.ndarray,
    depth_m: float = FRANKA_PANDA_GRIPPER_DEPTH_M,
) -> np.ndarray:
    """Constructs a 4x4 T_ref_panda_root whose TCP lands at p_tcp_ref with given axes."""
    z = np.asarray(approach_ref, dtype=np.float64)
    z = z / np.linalg.norm(z)
    x = np.asarray(jaw_axis_ref, dtype=np.float64)
    x = x - np.dot(x, z) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.column_stack([x, y, z])
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = r
    t[:3, 3] = np.asarray(p_tcp_ref, dtype=np.float64) - depth_m * z
    return t


def test_fixed_frame_rotations_are_proper_so3():
    for mat in (
        R_PANDA_TO_LITEGRIP_PAD_0,
        R_PANDA_TO_LITEGRIP_PAD_1,
        R_PANDA_TO_CONVEYOR_GTCP_0,
        R_PANDA_TO_CONVEYOR_GTCP_1,
    ):
        assert np.allclose(mat.T @ mat, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(mat), 1.0, atol=1e-12)


def test_pad_tcp_convention_matches_calibrated_litearm_fk():
    """Verifies physical finger-pad alignment in LiteArmSafetyAndIk (pad_tcp, real flange +90 deg)."""
    safety = LiteArmSafetyAndIk(
        mount_plane=MountPlane(
            normal=np.array([0.0, 1.0, 0.0]),
            point=np.array([0.0, -0.30, 0.0]),
        ),
        table_z_m=-0.0031,
    )
    # Camera placed overhead looking straight down (-Z_base): OpenCV +Z_cam = -Z_base
    t_base_cam = np.eye(4, dtype=np.float64)
    t_base_cam[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    t_base_cam[:3, 3] = np.array([-0.15, 0.30, 0.67])
    t_cam_base = np.linalg.inv(t_base_cam)

    # Desired grasp in base frame: pad center at (-0.12, 0.32, 0.08), tilted 12 deg, jaw along +35 deg XY
    jaw_angle = np.deg2rad(35.0)
    des_approach = np.array([0.0, np.sin(np.deg2rad(12.0)), -np.cos(np.deg2rad(12.0))])
    des_jaw = np.array([np.cos(jaw_angle), np.sin(jaw_angle), 0.0])
    des_pad = np.array([-0.12, 0.32, 0.08])

    t_base_panda = _make_panda_root_from_tcp(des_pad, des_approach, des_jaw)
    t_cam_panda = t_cam_base @ t_base_panda

    cands = convert_graspgen_to_litegrip(
        t_cam_panda[None, :, :],
        np.array([0.92]),
        t_base_cam,
        convention="pad_tcp",
        axial_offset_m=0.0,
        support_z_m=-0.0031,
    )
    assert len(cands) == 1
    c = cands[0]
    assert np.allclose(c.pad_pos_ref, des_pad, atol=1e-6)
    assert np.isclose(c.tilt_deg, 12.0, atol=1e-4)

    # Solve IK on LiteArmSafetyAndIk for rot_ref_0 and verify actual MuJoCo finger bodies!
    q = safety.solve_se3_ik(
        c.pad_pos_ref,
        c.rot_ref_0,
        q_seed=np.array([0.35, 0.1, 0.0, -1.6, 0.0, -1.1, 0.0]),
        site="pad_tcp",
    )
    safety._set_q(q, gripper_norm=1.0)
    mujoco.mj_kinematics(safety.model, safety.data)

    # Check actual pad_tcp site pose
    p_fk = safety.data.site_xpos[safety.pad_site_id]
    r_fk = safety.data.site_xmat[safety.pad_site_id].reshape(3, 3)
    assert np.linalg.norm(p_fk - des_pad) < 0.002
    # Approach axis (+Z_pad) matches GraspGen +Z_panda
    assert float(np.dot(r_fk[:, 2], des_approach / np.linalg.norm(des_approach))) > 0.999

    # Check actual finger slider positions (slider2 - slider1) lie along GraspGen jaw opening axis!
    g1 = safety.data.geom_xpos[safety.model.geom("finger_1_pad_collision").id]
    g2 = safety.data.geom_xpos[safety.model.geom("finger_2_pad_collision").id]
    finger_vec = g2 - g1
    finger_dir = finger_vec / np.linalg.norm(finger_vec)
    des_jaw_ortho = des_jaw - np.dot(des_jaw, des_approach) * des_approach
    des_jaw_ortho /= np.linalg.norm(des_jaw_ortho)
    assert abs(float(np.dot(finger_dir, des_jaw_ortho))) > 0.995


def test_conveyor_gtcp_convention_matches_conveyor_mjcf_fk():
    """Verifies physical finger-pad alignment in conveyor_sorting LiteArmIk (grasp_tcp)."""
    scene = MultiItemSortingScene(robot="litearm", belt_speed_y=0.0)
    st = scene.reset(seed=42, num_items=1)
    ik = LiteArmIk(st.model, prefix="litearm_", site_name="litearm_grasp_tcp")

    # Overhead camera in conveyor scene
    cam_id = mujoco.mj_name2id(st.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_camera")
    t_wc = np.eye(4, dtype=np.float64)
    t_wc[:3, :3] = st.data.cam_xmat[cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    t_wc[:3, 3] = st.data.cam_xpos[cam_id]
    t_cw = np.linalg.inv(t_wc)

    # Pure top-down grasp over conveyor belt with jaw opening along 25 deg in world XY
    des_pad = np.array([st.cfg.conveyor_x, 0.02, st.cfg.conveyor_top_z + 0.025])
    des_approach = np.array([0.0, 0.0, -1.0])
    jaw_angle = np.deg2rad(25.0)
    des_jaw = np.array([np.cos(jaw_angle), np.sin(jaw_angle), 0.0])

    t_w_panda = _make_panda_root_from_tcp(des_pad, des_approach, des_jaw)
    t_c_panda = t_cw @ t_w_panda

    cands = convert_graspgen_to_litegrip(
        t_c_panda[None, :, :],
        np.array([0.88]),
        t_wc,
        convention="conveyor_gtcp",
        axial_offset_m=0.0,
        support_z_m=st.cfg.conveyor_top_z,
    )
    assert len(cands) == 1
    c = cands[0]
    assert np.allclose(c.pad_pos_ref, des_pad, atol=1e-6)
    assert c.tilt_deg < 1e-4

    # Verify rot_ref_0 matches LiteArmIk.make_topdown_target_rotmat for yaw!
    # In make_topdown_target_rotmat(yaw, 90), col0=+X_gtcp=[0,0,-1], col1=+Y_gtcp=[-sin(yaw), cos(yaw), 0]
    # So jaw_axis = +Y_gtcp -> yaw = jaw_angle - pi/2!
    r_expected = LiteArmIk.make_topdown_target_rotmat(yaw_rad=jaw_angle - 0.5 * np.pi, pitch_deg=90.0)
    assert np.allclose(c.rot_ref_0, r_expected, atol=1e-6)

    # Also verify physically via MuJoCo FK of finger_1/2_pad_collision!
    q = ik.solve(des_pad - c.rot_ref_0 @ np.array([0.0302, 0.0, 0.0]), yaw_rad=jaw_angle - 0.5 * np.pi, pitch_deg=90.0)
    ik._set_kin_q(q, gripper_open_m=0.0425)
    mujoco.mj_kinematics(st.model, ik.kin)
    g1 = ik.kin.geom_xpos[st.model.geom("litearm_finger_1_pad_collision").id]
    g2 = ik.kin.geom_xpos[st.model.geom("litearm_finger_2_pad_collision").id]
    pad_mid = 0.5 * (g1 + g2)
    finger_dir = (g2 - g1) / np.linalg.norm(g2 - g1)
    assert np.linalg.norm(pad_mid - des_pad) < 0.002
    assert abs(float(np.dot(finger_dir, des_jaw))) > 0.995


def test_filtering_rejects_bottom_up_tilted_and_floor_colliding_grasps():
    t_wc = np.eye(4, dtype=np.float64)
    # 1) Valid top-down grasp above belt
    g_good = _make_panda_root_from_tcp(
        np.array([0.35, 0.0, 0.095]), np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
    )
    # 2) Bottom-up grasp (approach +Z_world) -> must be rejected
    g_bottom = _make_panda_root_from_tcp(
        np.array([0.35, 0.0, 0.095]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    )
    # 3) Too tilted (70 deg) -> must be rejected
    ang = np.deg2rad(70.0)
    g_tilt = _make_panda_root_from_tcp(
        np.array([0.35, 0.0, 0.12]), np.array([np.sin(ang), 0.0, -np.cos(ang)]), np.array([0.0, 1.0, 0.0])
    )
    # 4) Fingertips penetrate belt (pad at belt + 5 mm -> tip at belt - 10.8 mm) -> must be rejected
    g_floor = _make_panda_root_from_tcp(
        np.array([0.35, 0.0, 0.068 + 0.005]), np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
    )
    # 5) Far XY outlier -> must be rejected
    g_far = _make_panda_root_from_tcp(
        np.array([0.55, 0.0, 0.095]), np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
    )

    grasps = np.stack([g_good, g_bottom, g_tilt, g_floor, g_far], axis=0)
    confs = np.array([0.75, 0.99, 0.95, 0.98, 0.99])

    cands = convert_graspgen_to_litegrip(
        grasps,
        confs,
        t_wc,
        convention="conveyor_gtcp",
        axial_offset_m=0.0,
        support_z_m=0.068,
        min_tip_clearance_m=0.002,
        max_tilt_deg=40.0,
        expected_center_xy=(0.35, 0.0),
        max_xy_offset_m=0.08,
    )
    assert len(cands) == 1
    assert np.isclose(cands[0].confidence, 0.75)
    assert np.isclose(cands[0].tip_pos_ref[2], 0.095 - LITEGRIP_TIP_BEYOND_PAD_M, atol=1e-6)


def test_conveyor_graspgen_6dof_pick_and_place_in_mujoco():
    """Verifies MultiItemSortingController executes a GraspGen 6-DoF pick physically in MuJoCo."""
    from conveyor_sorting.control.multi_item_controller import MultiItemSortingController
    from conveyor_sorting.perception.multi_item_perception import DetectedItem
    from conveyor_sorting.perception.rgb import camera_world_pose_opencv

    scene = MultiItemSortingScene(robot="litearm", belt_speed_y=0.0)
    st = scene.reset(seed=42, num_items=1, force_front_up=True)
    ctrl = MultiItemSortingController(st.model, st.data, st.cfg)
    ctrl._step_sim(ctrl.q_park, ctrl.finger_open)

    # Read actual item world pose ONLY to construct a realistic synthetic GraspGen camera-frame pose
    spec = st.placements[0]
    body_id = mujoco.mj_name2id(st.model, mujoco.mjtObj.mjOBJ_BODY, f"{spec.name}_body")
    if body_id < 0:
        # Find the spawned freejoint item body
        free_bodies = [
            b for b in range(1, st.model.nbody)
            if st.model.body_jntnum[b] == 1 and st.model.jnt_type[st.model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE
        ]
        body_id = free_bodies[0]
    p_item = st.data.xpos[body_id].copy()

    # Construct a slightly tilted (8 deg) 6-DoF GraspGen Panda root pose in overhead camera frame
    t_wc = camera_world_pose_opencv(st.data, ctrl.over_cam_id)
    t_cw = np.linalg.inv(t_wc)
    tilt = np.deg2rad(8.0)
    approach_w = np.array([np.sin(tilt), 0.0, -np.cos(tilt)], dtype=np.float64)
    jaw_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    pad_target_w = np.array([p_item[0], p_item[1], st.cfg.conveyor_top_z + 0.022], dtype=np.float64)
    t_w_panda = _make_panda_root_from_tcp(pad_target_w, approach_w, jaw_w)
    t_c_panda = t_cw @ t_w_panda

    cands = convert_graspgen_to_litegrip(
        t_c_panda[None, :, :],
        np.array([0.93]),
        t_wc,
        convention="conveyor_gtcp",
        axial_offset_m=0.0,
        support_z_m=st.cfg.conveyor_top_z,
    )
    assert len(cands) == 1

    det = DetectedItem(
        x_m=float(p_item[0]),
        y_m=float(p_item[1]),
        z_m=float(p_item[2]),
        yaw_rad=0.0,
        area_px=2000.0,
        u_px=640.0,
        v_px=480.0,
        span_x_m=0.05,
        span_y_m=0.05,
        span_major_m=0.06,
        span_minor_m=0.04,
        aspect_ratio=1.2,
        is_tall_cylinder=False,
        label_present=True,
        label_id=spec.label_id,
        label_score=0.95,
        failure_reason="ok",
        patch_rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        grasp_candidates=tuple(cands),
        grasp_source="graspgen",
    )

    ok, msg = ctrl._pick_and_place_to_zone(det, spec.sorting_zone)
    assert ok, f"GraspGen 6-DoF MuJoCo pick_and_place failed: {msg}"
    assert len(ctrl.graspgen_logs) == 1 and ctrl.graspgen_logs[0]["source"] == "graspgen"
    # Verify physical item actually landed inside the target sorting zone!
    p_final = st.data.xpos[body_id].copy()
    z_cx, z_cy = ctrl.zone_centers[spec.sorting_zone]
    assert np.hypot(p_final[0] - z_cx, p_final[1] - z_cy) < 0.12, (
        f"Item did not land in target zone {spec.sorting_zone}: final={p_final}, zone=({z_cx},{z_cy})"
    )


def test_enrich_item_with_graspgen_tall_bottle_vertical_cap_preference():
    """Tall standing bottle (h>=12.5 cm) must prefer tilt<=8 deg centered on cap over tilted/off-center."""
    from types import SimpleNamespace
    from conveyor_sorting.perception.graspgen_client import GraspGenResponse
    from litearm_sim2real.pick_place_box import DetectedItem, enrich_item_with_graspgen

    # Simple overhead pinhole camera looking straight down from z=0.67 m
    k_mat = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_bc = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    p_bc = np.array([-0.15, 0.30, 0.67], dtype=np.float64)
    t_bc = np.eye(4, dtype=np.float64)
    t_bc[:3, :3], t_bc[:3, 3] = r_bc, p_bc
    t_cb = np.linalg.inv(t_bc)
    cal = SimpleNamespace(k_mat=k_mat, r_base_cam=r_bc, p_base_cam=p_bc)

    # Synthetic 17 cm tall bottle centered at base (-0.15, 0.30) with cap at z=0.17 m (depth=0.50 m)
    h_img, w_img = 480, 640
    depth_m = np.full((h_img, w_img), 0.67, dtype=np.float32)
    mask = np.zeros((h_img, w_img), dtype=bool)
    mask[220:260, 300:340] = True
    depth_m[220:260, 300:340] = 0.50  # z_base = 0.67 - 0.50 = 0.17 m

    cap_center = np.array([-0.15, 0.30, 0.155])
    # 1) High-conf 15 deg tilted grasp (should be rejected in <= 8 deg pass)
    t15 = np.deg2rad(15.0)
    g_tilt15 = t_cb @ _make_panda_root_from_tcp(
        cap_center + np.array([0.004, 0.0, 0.0]),
        np.array([np.sin(t15), 0.0, -np.cos(t15)]),
        np.array([0.0, 1.0, 0.0]),
    )
    # 2) High-conf vertical grasp 3.0 cm off-center (should be rejected by 1.8 cm cap radius)
    g_far = t_cb @ _make_panda_root_from_tcp(
        cap_center + np.array([0.030, 0.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]),
    )
    # 3) High-conf 3.8 deg grasp inside Tier 1 (should lose to 1.5 deg despite higher conf!)
    t38 = np.deg2rad(3.8)
    g_t38 = t_cb @ _make_panda_root_from_tcp(
        cap_center + np.array([0.004, 0.0, 0.0]),
        np.array([np.sin(t38), 0.0, -np.cos(t38)]),
        np.array([0.0, 1.0, 0.0]),
    )
    # 4) Low-conf noise grasp (conf=0.22 < 0.35 Tier 1 threshold, even at 0.5 deg -> rejected in Tier 1!)
    t05 = np.deg2rad(0.5)
    g_noise = t_cb @ _make_panda_root_from_tcp(
        cap_center + np.array([0.002, 0.0, 0.0]),
        np.array([np.sin(t05), 0.0, -np.cos(t05)]),
        np.array([0.0, 1.0, 0.0]),
    )
    # 5) High-conf 7.5 deg Tier 2 grasp (excluded while Tier 1 <=4 deg exists!)
    t75 = np.deg2rad(7.5)
    g_t75 = t_cb @ _make_panda_root_from_tcp(
        cap_center + np.array([0.003, 0.0, 0.0]),
        np.array([np.sin(t75), 0.0, -np.cos(t75)]),
        np.array([0.0, 1.0, 0.0]),
    )
    # 6) Clean 1.5 deg vertical grasp (conf=0.58 >= 0.35) -> MUST rank #1 above t=3.8 deg (conf=0.95)!
    t15_v = np.deg2rad(1.5)
    g_best = t_cb @ _make_panda_root_from_tcp(
        cap_center + np.array([0.004, 0.0, 0.0]),
        np.array([np.sin(t15_v), 0.0, -np.cos(t15_v)]),
        np.array([0.0, 1.0, 0.0]),
    )

    class _MockGG:
        def __init__(self, gs, cs):
            self._gs = gs
            self._cs = cs

        def predict_from_points(self, pts, **_kw):
            assert len(pts) >= 24
            return GraspGenResponse(
                gripper_name="franka_panda",
                grasps_cam=np.stack(self._gs, axis=0),
                confidences=np.array(self._cs),
                object_center_cam=np.mean(pts, axis=0),
                num_object_points=len(pts),
                num_raw_grasps=len(self._gs),
                collision_filtered=False,
                timing_ms={},
            )

    item = DetectedItem(
        center_base=np.array([-0.15, 0.30, 0.0]),
        table_z_m=0.0,
        top_z_m=0.17,
        height_m=0.17,
        width_minor_m=0.036,
        width_major_m=0.042,
        grasp_yaw_rad=0.0,
        centroid_uv=(320.0, 240.0),
        area_px=1600,
        label="bottle",
        score=0.95,
        target_box_key="brown_box",
        mask_bool=mask,
    )
    # Case A: Tier 1 (<= 4 deg, conf >= 0.35) active -> 1.5 deg (0.58) beats 3.8 deg (0.95) & drops noise/7.5 deg
    enriched, _ = enrich_item_with_graspgen(
        item,
        depth_m,
        cal,
        _MockGG([g_tilt15, g_far, g_t38, g_noise, g_t75, g_best], [0.96, 0.95, 0.95, 0.22, 0.94, 0.58]),
    )
    assert enriched.grasp_source == "graspgen"
    assert len(enriched.graspgen_candidates) == 2
    assert enriched.graspgen_candidates[0].tilt_deg < 2.0
    assert np.isclose(enriched.graspgen_candidates[0].confidence, 0.58)
    assert enriched.graspgen_candidates[1].tilt_deg <= 4.0

    # Case B: No <= 4 deg valid candidate -> gracefully falls back to Tier 2 (<= 8 deg, conf >= 0.30)
    enriched_t2, _ = enrich_item_with_graspgen(
        item,
        depth_m,
        cal,
        _MockGG([g_tilt15, g_far, g_noise, g_t75], [0.96, 0.95, 0.22, 0.94]),
    )
    assert enriched_t2.grasp_source == "graspgen"
    assert len(enriched_t2.graspgen_candidates) == 1
    assert 4.0 < enriched_t2.graspgen_candidates[0].tilt_deg <= 8.0


def test_execute_plan_aborts_immediately_on_empty_grasp_at_lift():
    """When lift_abort_check reports force < 5N, execute_plan skips box transit and retracts."""
    from litearm_sim2real.constants import ARM_JOINTS, GOAL_POSITION_KEYS, GRIPPER_JOINT, JOINT_POSITION_KEYS
    from litearm_sim2real.pick_place_box import (
        DetectedBox,
        DetectedItem,
        OBSERVE_POSE_Q,
        PickPlaceBoxController,
        PickPlacePlan,
    )

    ctrl = PickPlaceBoxController(skip_safety_setup=True, table_z_m=-0.0031, motion_time_scale=0.35)
    q0 = OBSERVE_POSE_Q.copy()
    plan = PickPlacePlan(
        item=DetectedItem(
            center_base=np.array([-0.15, 0.30, 0.0]),
            table_z_m=0.0,
            top_z_m=0.10,
            height_m=0.10,
            width_minor_m=0.04,
            width_major_m=0.04,
            grasp_yaw_rad=0.0,
            centroid_uv=(320.0, 240.0),
            area_px=1000,
            label="bottle",
            score=0.9,
        ),
        box=DetectedBox(
            center_base=np.array([-0.35, 0.40, 0.0]),
            rim_z_m=0.12,
            span_xy_m=(0.18, 0.18),
            centroid_uv=(500.0, 240.0),
            score=0.9,
            label="brown_box",
        ),
        grip_norm_closed=0.15,
        q_start=q0,
        q_unfold=q0,
        q_pre_pick=q0,
        q_pick=q0,
        q_lift=q0,
        q_above_box=q0,
        q_drop=q0,
        drop_target_xy=(-0.35, 0.40),
        q_post_place=q0,
        skip_unfold_entry=True,
        end_at_unfold=True,
    )

    class _MockDL:
        def __init__(self):
            self.meas = {JOINT_POSITION_KEYS[j]: float(q0[i]) for i, j in enumerate(ARM_JOINTS)}
            self.meas[JOINT_POSITION_KEYS[GRIPPER_JOINT]] = 1.0

        def begin_stepping(self):
            return dict(self.meas)

        def step(self, cmd):
            return dict(self.meas)

        def end_stepping(self):
            pass

    seen_labels: list[str] = []
    res = ctrl.execute_plan(
        _MockDL(),
        plan,
        stage="full",
        frame_callback=lambda _m, lbl: seen_labels.append(lbl),
        lift_abort_check=lambda: "force_n=0.81N < 5.0N",
        initial_q_cmd=q0,
    )
    assert res["status"] == "aborted_empty_grasp"
    assert "0.81N" in res["reason"]
    assert "carry_to_box" not in seen_labels
    assert "descend_drop" not in seen_labels
    assert "release" not in seen_labels
    assert any("abort_release" in lbl or "abort_retract" in lbl for lbl in seen_labels)


def test_check_lift_grasp_telemetry_allows_compressed_soft_items_and_blocks_empty():
    """Soft/thin items pinched down to 0.4–2.0 mm with strong force must not false-abort."""
    from conveyor_sorting.cli.sort_items_boxes_live import check_lift_grasp_telemetry

    # Soft foam snack squeezed to 1.23 mm with 14.38 N clamping force -> valid grasp!
    assert check_lift_grasp_telemetry({"position_mm": 1.23, "force_n": 14.38}, min_lift_force_n=5.0) is None
    assert check_lift_grasp_telemetry({"position_mm": 0.76, "force_n": 8.62}, min_lift_force_n=5.0) is None

    # Genuine empty closures near mechanical zero stop with near-zero force -> abort
    err_empty = check_lift_grasp_telemetry({"position_mm": 0.08, "force_n": 0.27}, min_lift_force_n=5.0)
    assert err_empty is not None and "empty jaws closed" in err_empty

    # Bottomed-out hard-stop (< 0.40 mm) even with residual torque -> abort
    err_hard = check_lift_grasp_telemetry({"position_mm": 0.20, "force_n": 6.50}, min_lift_force_n=5.0)
    assert err_hard is not None and "empty jaws closed" in err_hard

    # Slipped wider item with insufficient force -> abort
    err_low_f = check_lift_grasp_telemetry({"position_mm": 44.2, "force_n": 0.71}, min_lift_force_n=5.0)
    assert err_low_f is not None and "force_n=0.71N" in err_low_f


def test_execute_plan_full_close_timing_applies_to_wide_graspgen_items():
    """Any full-close command (grip_norm_closed <= 0.15) must receive full-stroke close time."""
    from litearm_sim2real.constants import ARM_JOINTS, GOAL_POSITION_KEYS, GRIPPER_JOINT, JOINT_POSITION_KEYS
    from litearm_sim2real.pick_place_box import (
        DetectedBox,
        DetectedItem,
        PickPlaceBoxController,
        PickPlacePlan,
    )

    ctrl = PickPlaceBoxController(
        skip_safety_setup=True,
        table_z_m=-0.0085,
        motion_time_scale=0.60,
    )
    q0 = np.array([0.0, -0.75, 0.0, -1.95, 0.0, -0.70, 0.0], dtype=np.float64)
    plan = PickPlacePlan(
        item=DetectedItem(
            center_base=np.array([-0.28, 0.12, 0.02]),
            top_z_m=0.056,
            height_m=0.056,
            width_minor_m=0.047,  # > 24 mm, yet GraspGen commands full close (0.0)
            width_major_m=0.055,
            grasp_yaw_rad=0.0,
            table_z_m=-0.0085,
            centroid_uv=(400.0, 400.0),
            area_px=1500,
            label="snack",
            score=0.95,
        ),
        box=DetectedBox(
            center_base=np.array([-0.15, 0.47, 0.0]),
            rim_z_m=0.076,
            span_xy_m=(0.32, 0.24),
            centroid_uv=(600.0, 200.0),
            score=0.9,
            label="white_box",
        ),
        grip_norm_closed=0.0,
        q_start=q0,
        q_unfold=q0,
        q_pre_pick=q0,
        q_pick=q0,
        q_lift=q0,
        q_above_box=q0,
        q_drop=q0,
        drop_target_xy=(-0.15, 0.47),
        q_post_place=q0,
        skip_unfold_entry=True,
        end_at_unfold=True,
    )

    class _MockDL:
        def __init__(self):
            self.meas = {JOINT_POSITION_KEYS[j]: float(q0[i]) for i, j in enumerate(ARM_JOINTS)}
            self.meas[JOINT_POSITION_KEYS[GRIPPER_JOINT]] = 1.0
            self.closing_steps = 0
            self.capture_closing = False

        def begin_stepping(self):
            return dict(self.meas)

        def step(self, cmd):
            if self.capture_closing and float(cmd[GOAL_POSITION_KEYS[GRIPPER_JOINT]]) < 0.999:
                self.closing_steps += 1
            return dict(self.meas)

        def end_stepping(self):
            pass

    dl = _MockDL()

    def _on_phase(phase: str) -> None:
        if phase == "pre_pick_hold":
            dl.capture_closing = True
        elif phase == "grasp_hold":
            dl.capture_closing = False

    ctrl.execute_plan(
        dl,
        plan,
        stage="full",
        phase_callback=_on_phase,
        initial_q_cmd=q0,
    )
    # floor_s=0.78 + floor_s=0.35 at 50 Hz (20 ms) -> ~56 steps (~1.12 s),
    # whereas non-full-close timing at scale=0.60 was only ~29 steps (0.588 s).
    assert dl.closing_steps >= 52


def test_is_compressible_item_classification():
    """Soft/compressible bulky items should be flagged while bottles/pens/cans stay rigid."""
    from litearm_sim2real.pick_place_box import DetectedItem, is_compressible_item

    def _item(label: str, *, cat: str = "", h: float = 0.056, w: float = 0.047) -> DetectedItem:
        return DetectedItem(
            center_base=np.array([-0.25, 0.20, 0.0]),
            table_z_m=0.0,
            top_z_m=h,
            height_m=h,
            width_minor_m=w,
            width_major_m=max(w, 0.055),
            grasp_yaw_rad=0.0,
            centroid_uv=(320.0, 240.0),
            area_px=1200,
            label=label,
            vlm_category=cat,
            score=0.95,
        )

    assert is_compressible_item(_item("snack", cat="food")) is True
    assert is_compressible_item(_item("yellow bread bun", cat="bakery")) is True
    assert is_compressible_item(_item("dish sponge")) is True
    assert is_compressible_item(_item("bottle", cat="beverage", h=0.16, w=0.042)) is False
    assert is_compressible_item(_item("marker pen", cat="stationery", h=0.015, w=0.012)) is False
    assert is_compressible_item(_item("soda can", cat="food", h=0.11, w=0.065)) is False


def test_adaptive_grasp_prevents_crushing_ultra_soft_bread_and_catches_narrow_edges():
    """Closed-loop adaptive closing stops before flattening foam bread while still closing onto narrow lips."""
    from conveyor_sorting.cli.sort_items_boxes_live import check_lift_grasp_telemetry
    from litearm_sim2real.constants import ARM_JOINTS, GOAL_POSITION_KEYS, GRIPPER_JOINT, JOINT_POSITION_KEYS
    from litearm_sim2real.pick_place_box import (
        DetectedBox,
        DetectedItem,
        PickPlaceBoxController,
        PickPlacePlan,
    )

    ctrl = PickPlaceBoxController(
        skip_safety_setup=True,
        table_z_m=-0.0085,
        motion_time_scale=0.60,
    )
    q0 = np.array([0.0, -0.75, 0.0, -1.95, 0.0, -0.70, 0.0], dtype=np.float64)
    box = DetectedBox(
        center_base=np.array([-0.15, 0.47, 0.0]),
        rim_z_m=0.076,
        span_xy_m=(0.32, 0.24),
        centroid_uv=(600.0, 200.0),
        score=0.9,
        label="white_box",
    )

    def _make_soft_plan(width_mm: float = 47.0) -> PickPlacePlan:
        return PickPlacePlan(
            item=DetectedItem(
                center_base=np.array([-0.28, 0.12, 0.0]),
                table_z_m=-0.0085,
                top_z_m=0.048,
                height_m=0.056,
                width_minor_m=width_mm / 1000.0,
                width_major_m=max(width_mm / 1000.0, 0.055),
                grasp_yaw_rad=0.0,
                centroid_uv=(400.0, 400.0),
                area_px=1500,
                label="snack",
                vlm_category="food",
                score=0.95,
            ),
            box=box,
            grip_norm_closed=0.0,
            q_start=q0,
            q_unfold=q0,
            q_pre_pick=q0,
            q_pick=q0,
            q_lift=q0,
            q_above_box=q0,
            q_drop=q0,
            drop_target_xy=(-0.15, 0.47),
            q_post_place=q0,
            skip_unfold_entry=True,
            end_at_unfold=True,
            soft_close_start_norm=float(np.clip((0.82 * width_mm) / 80.0, 0.25, 0.85)),
            soft_close_floor_norm=float(np.clip((0.55 * width_mm) / 80.0, 0.20, 0.62)),
            soft_target_force_n=4.5,
            soft_min_contact_force_n=2.4,
            soft_max_indent_mm=min(12.0, 0.25 * width_mm),
            is_compressible=True,
        )

    class _FoamSimDL:
        def __init__(self, *, free_width_mm: float, stiffness_n_per_mm: float):
            self.free_width_mm = free_width_mm
            self.k = stiffness_n_per_mm
            self.meas = {JOINT_POSITION_KEYS[j]: float(q0[i]) for i, j in enumerate(ARM_JOINTS)}
            self.pos_mm = 80.0
            self.force_n = 0.0
            self.min_cmd_mm = 80.0
            self.meas[JOINT_POSITION_KEYS[GRIPPER_JOINT]] = 1.0

        def begin_stepping(self):
            return dict(self.meas)

        def step(self, cmd):
            cmd_mm = float(cmd[GOAL_POSITION_KEYS[GRIPPER_JOINT]]) * 80.0
            self.min_cmd_mm = min(self.min_cmd_mm, cmd_mm)
            # Quasi-static foam contact equilibrium: jaws compress until motor force matches foam spring
            # Motor static gain ~11.8 N/mm * (pos_mm - cmd_mm) = k * max(0, free_width - pos_mm)
            if cmd_mm >= self.free_width_mm:
                self.pos_mm = cmd_mm
                self.force_n = 0.0
            else:
                k_m = 11.8
                eq_pos = (k_m * cmd_mm + self.k * self.free_width_mm) / (k_m + self.k)
                self.pos_mm = max(0.0, eq_pos)
                self.force_n = self.k * max(0.0, self.free_width_mm - self.pos_mm)
            self.meas[JOINT_POSITION_KEYS[GRIPPER_JOINT]] = self.pos_mm / 80.0
            return dict(self.meas)

        def end_stepping(self):
            pass

        def tel(self) -> dict[str, float]:
            return {"position_mm": self.pos_mm, "force_n": self.force_n}

    # Case 1: Ultra-soft open-cell foam bread (only ~0.14 N/mm, would flatten to ~3 mm at 0 mm!)
    dl_ultra = _FoamSimDL(free_width_mm=47.0, stiffness_n_per_mm=0.14)
    plan_soft = _make_soft_plan(47.0)
    res_ultra = ctrl.execute_plan(
        dl_ultra,
        plan_soft,
        stage="full",
        gripper_telemetry_fn=dl_ultra.tel,
        lift_abort_check=lambda: check_lift_grasp_telemetry(
            dl_ultra.tel(), min_lift_force_n=5.0, is_compressible=plan_soft.is_compressible
        ),
        initial_q_cmd=q0,
    )
    assert res_ultra["status"] == "done"
    # Stopped cleanly at >=55% shape floor (~25.9 mm) instead of crushing down to 16-19 mm!
    assert dl_ultra.min_cmd_mm >= 25.0
    assert dl_ultra.pos_mm >= 25.5 or res_ultra["grip_norm_effective"] * 80.0 >= 25.0

    # Case 1b: Small yellow bun (54 mm, ~0.16 N/mm, real-robot C4/C8 regime) stops around ~31-33 mm via max-indent cap
    dl_bun = _FoamSimDL(free_width_mm=54.0, stiffness_n_per_mm=0.16)
    plan_bun = _make_soft_plan(54.0)
    res_bun = ctrl.execute_plan(
        dl_bun,
        plan_bun,
        stage="full",
        gripper_telemetry_fn=dl_bun.tel,
        lift_abort_check=lambda: check_lift_grasp_telemetry(
            dl_bun.tel(), min_lift_force_n=5.0, is_compressible=plan_bun.is_compressible
        ),
        initial_q_cmd=q0,
    )
    assert res_bun["status"] == "done"
    assert dl_bun.min_cmd_mm >= 29.5
    assert dl_bun.pos_mm >= 30.0 or res_bun["grip_norm_effective"] * 80.0 >= 29.5

    # Case 1c: Overestimated camera width (real bun 44 mm, perceived 56 mm): max-indent cap still prevents over-crushing
    dl_over = _FoamSimDL(free_width_mm=44.0, stiffness_n_per_mm=0.18)
    plan_over = _make_soft_plan(56.0)
    res_over = ctrl.execute_plan(
        dl_over,
        plan_over,
        stage="full",
        gripper_telemetry_fn=dl_over.tel,
        lift_abort_check=lambda: check_lift_grasp_telemetry(
            dl_over.tel(), min_lift_force_n=5.0, is_compressible=plan_over.is_compressible
        ),
        initial_q_cmd=q0,
    )
    assert res_over["status"] == "done"
    assert dl_over.min_cmd_mm >= 24.0

    # Case 2: Firmer foam bun (~0.55 N/mm): stops gently as soon as static force hits ~4.5 N (~37 mm)
    dl_firm = _FoamSimDL(free_width_mm=47.0, stiffness_n_per_mm=0.55)
    res_firm = ctrl.execute_plan(
        dl_firm,
        plan_soft,
        stage="full",
        gripper_telemetry_fn=dl_firm.tel,
        lift_abort_check=lambda: check_lift_grasp_telemetry(
            dl_firm.tel(), min_lift_force_n=5.0, is_compressible=plan_soft.is_compressible
        ),
        initial_q_cmd=q0,
    )
    assert res_firm["status"] == "done"
    assert dl_firm.min_cmd_mm >= 35.0

    # Case 3: Narrow 10 mm crust/lip (not touching at 25.9 mm): continues closing below floor to catch it
    dl_lip = _FoamSimDL(free_width_mm=10.0, stiffness_n_per_mm=6.0)
    res_lip = ctrl.execute_plan(
        dl_lip,
        plan_soft,
        stage="full",
        gripper_telemetry_fn=dl_lip.tel,
        lift_abort_check=lambda: check_lift_grasp_telemetry(
            dl_lip.tel(), min_lift_force_n=5.0, is_compressible=plan_soft.is_compressible
        ),
        initial_q_cmd=q0,
    )
    assert res_lip["status"] == "done"
    assert dl_lip.min_cmd_mm < 10.0

    # Case 4: Gentle wide hold (~2.1 N at 30 mm) passes lift telemetry, while genuine slip (0.8 N) still aborts
    assert check_lift_grasp_telemetry({"position_mm": 30.0, "force_n": 2.1}, min_lift_force_n=5.0, is_compressible=True) is None
    assert check_lift_grasp_telemetry({"position_mm": 22.0, "force_n": 0.8}, min_lift_force_n=5.0, is_compressible=True) is not None
    # Non-compressible item at 2.1 N still fails min_lift_force_n=5.0
    assert check_lift_grasp_telemetry({"position_mm": 30.0, "force_n": 2.1}, min_lift_force_n=5.0, is_compressible=False) is not None


def test_enrich_item_with_graspgen_tall_bottle_tier4_and_fallback_provenance():
    """Oblique tall bottle uses Tier-4 fallback (<=16 deg, <=22 mm), keeps top_cap_xy, and preserves fallback source."""
    from types import SimpleNamespace
    from conveyor_sorting.perception.graspgen_client import GraspGenResponse
    from litearm_sim2real.constants import D405_CONFIG_DIR
    from litearm_sim2real.pick_place_box import (
        DetectedBox,
        DetectedItem,
        OBSERVE_POSE_Q,
        PickPlaceBoxController,
        enrich_item_with_graspgen,
    )

    k_mat = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_bc = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    p_bc = np.array([-0.24, 0.25, 0.67], dtype=np.float64)
    t_bc = np.eye(4, dtype=np.float64)
    t_bc[:3, :3], t_bc[:3, 3] = r_bc, p_bc
    t_cb = np.linalg.inv(t_bc)
    cal = SimpleNamespace(k_mat=k_mat, r_base_cam=r_bc, p_base_cam=p_bc)

    # Cap sits at (-0.24, 0.25, z=0.21), while side-wall-shifted center_base is 20 mm away at (-0.26, 0.25)
    h_img, w_img = 480, 640
    depth_m = np.full((h_img, w_img), 0.67, dtype=np.float32)
    mask = np.zeros((h_img, w_img), dtype=bool)
    mask[220:260, 300:340] = True
    depth_m[220:260, 300:340] = 0.46  # z_base = 0.21 m

    cap_center = np.array([-0.24, 0.25, 0.19])
    t14 = np.deg2rad(14.0)
    # Candidate is 14 deg tilted and 15 mm from cap_xy (would have been killed by old 9/10/11 mm / 12 deg cap)
    g_t14 = t_cb @ _make_panda_root_from_tcp(
        cap_center + np.array([0.015, 0.0, 0.0]),
        np.array([np.sin(t14), 0.0, -np.cos(t14)]),
        np.array([0.0, 1.0, 0.0]),
    )

    class _MockGG:
        def __init__(self, gs, cs):
            self._gs = gs
            self._cs = cs

        def predict_from_points(self, pts, **_kw):
            return GraspGenResponse(
                gripper_name="franka_panda",
                grasps_cam=np.stack(self._gs, axis=0),
                confidences=np.array(self._cs),
                object_center_cam=np.mean(pts, axis=0),
                num_object_points=len(pts),
                num_raw_grasps=len(self._gs),
                collision_filtered=False,
                timing_ms={},
            )

    item = DetectedItem(
        center_base=np.array([-0.26, 0.25, 0.0]),
        table_z_m=0.0,
        top_z_m=0.21,
        height_m=0.21,
        width_minor_m=0.051,
        width_major_m=0.055,
        grasp_yaw_rad=0.0,
        centroid_uv=(320.0, 240.0),
        area_px=1600,
        label="bottle",
        score=0.95,
        target_box_key="brown_box",
        mask_bool=mask,
    )
    enriched, _ = enrich_item_with_graspgen(item, depth_m, cal, _MockGG([g_t14], [0.62]))
    assert enriched.grasp_source == "graspgen"
    assert len(enriched.graspgen_candidates) == 1
    assert enriched.top_cap_xy is not None
    assert np.hypot(enriched.top_cap_xy[0] - (-0.24), enriched.top_cap_xy[1] - 0.25) < 0.005

    # When GraspGen returns 0 valid candidates (e.g. all far away), plan preserves "pca_fallback"
    g_out = t_cb @ _make_panda_root_from_tcp(
        cap_center + np.array([0.08, 0.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]),
    )
    fb_item, _ = enrich_item_with_graspgen(item, depth_m, cal, _MockGG([g_out], [0.90]))
    assert fb_item.grasp_source == "pca_fallback"
    assert fb_item.top_cap_xy is not None

    ctrl = PickPlaceBoxController(config_dir=D405_CONFIG_DIR, skip_safety_setup=True, table_z_m=-0.0085)
    box = DetectedBox(
        center_base=np.array([-0.17, 0.49, -0.0085]),
        rim_z_m=0.015,
        span_xy_m=(0.30, 0.20),
        centroid_uv=(600.0, 300.0),
        score=0.95,
        label="brown_box",
    )
    plan_fb = ctrl.plan_pick_and_place(fb_item, box, q_start=OBSERVE_POSE_Q, q_return=OBSERVE_POSE_Q)
    assert plan_fb.grasp_source == "pca_fallback"
    assert plan_fb.grip_norm_closed == 0.0

    # When GraspGen has candidates that all fail reach/IK, plan reports "pca_fallback_ik"
    unreachable_cand = SimpleNamespace(
        pad_pos_ref=np.array([0.85, 0.85, 0.18]),
        approach_vec_ref=np.array([0.0, 0.0, -1.0]),
        rot_ref_0=np.eye(3),
        rot_ref_1=np.eye(3),
        confidence=0.9,
    )
    ik_fb_item = DetectedItem(
        center_base=np.array([-0.26, 0.25, -0.0085]),
        table_z_m=-0.0085,
        top_z_m=0.2045,
        height_m=0.213,
        width_minor_m=0.051,
        width_major_m=0.055,
        grasp_yaw_rad=0.0,
        centroid_uv=(320.0, 240.0),
        area_px=1600,
        label="bottle",
        score=0.95,
        graspgen_candidates=(unreachable_cand,),
        grasp_source="graspgen",
    )
    plan_ik_fb = ctrl.plan_pick_and_place(ik_fb_item, box, q_start=OBSERVE_POSE_Q, q_return=OBSERVE_POSE_Q)
    assert plan_ik_fb.grasp_source == "pca_fallback_ik"
