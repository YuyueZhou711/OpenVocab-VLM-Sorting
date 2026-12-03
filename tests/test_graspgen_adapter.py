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
    from litearm_sim2real.constants import ARM_JOINTS, GRIPPER_JOINT, JOINT_POSITION_KEYS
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
