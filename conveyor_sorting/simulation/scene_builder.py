"""Programmatic MuJoCo MjSpec builder for the YAM Pro + Moving Conveyor + Cookie Sorting scene."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from conveyor_sorting.paths import ASSETS_DIR
from conveyor_sorting.simulation.assets_gen import (
    generate_beveled_box_obj,
    generate_cardboard_box_visual_obj,
    generate_cookie_textures,
    generate_pillow_pack_obj,
)

REAL_ASSETS_DIR = ASSETS_DIR / "real"

LITEARM_COOKIE_HOME_QPOS = {
    "litearm_joint1": -1.204,
    "litearm_joint2": -0.6622,
    "litearm_joint3": 0.2572,
    "litearm_joint4": -2.957,
    "litearm_joint5": 2.2126,
    "litearm_joint6": 0.437,
    "litearm_joint7": 0.651,
    "litearm_gripper": 0.02,
    "litearm_gripper_left": 0.02,
}


def _add_tex(
    spec: mujoco.MjSpec,
    name: str,
    rel_path: str,
    srgb: bool = True,
    fallback_path: Path | None = None,
) -> str | None:
    """Loads a texture from assets/real/ with optional procedural fallback; returns texture name if loaded."""
    path = REAL_ASSETS_DIR / rel_path
    if not path.exists():
        if fallback_path is not None and fallback_path.exists():
            path = fallback_path
        else:
            return None
    cspace = (
        mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
        if srgb
        else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
    )
    spec.add_texture(
        name=name,
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=str(path),
        colorspace=cspace,
    )
    return name


def _bind_material_pbr(
    spec: mujoco.MjSpec,
    mat_name: str,
    rgb_tex: str | None = None,
    normal_tex: str | None = None,
    rough_tex: str | None = None,
    metallic_tex: str | None = None,
    **mat_kwargs,
) -> mujoco.MjsMaterial:
    mat = spec.add_material(name=mat_name, **mat_kwargs)
    if rgb_tex is not None:
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = rgb_tex
    if normal_tex is not None:
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL.value] = normal_tex
    if rough_tex is not None:
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS.value] = rough_tex
    if metallic_tex is not None:
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_METALLIC.value] = metallic_tex
    return mat


@dataclass(frozen=True)
class CookieSpec:
    name: str
    kind: str  # "orange" | "brown"
    init_x: float
    init_y: float
    init_yaw_rad: float = 0.0


@dataclass(frozen=True)
class ItemPlacementSpec:
    name: str
    item_type: str
    model_xml: Path
    label_id: str
    category: str
    sorting_zone: str
    init_x: float
    init_y: float
    init_yaw_rad: float
    front_up: bool
    size_xyz_m: tuple[float, float, float]


@dataclass(frozen=True)
class SortingZoneSpec:
    name: str
    center_xy: tuple[float, float]
    size_xy: tuple[float, float] = (0.155, 0.155)
    wall_h: float = 0.048
    wall_t: float = 0.005
    accent_rgb: tuple[int, int, int] = (180, 140, 100)
    label_text: str = ""


def _quat_mul_wxyz(q1: Sequence[float], q2: Sequence[float]) -> list[float]:
    w1, x1, y1, z1 = [float(v) for v in q1]
    w2, x2, y2, z2 = [float(v) for v in q2]
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def item_orientation_quat_wxyz(yaw_rad: float, front_up: bool) -> list[float]:
    """Returns [w, x, y, z] for planar yaw around world +Z and optional 180-deg flip around local X."""
    hy = 0.5 * float(yaw_rad)
    q_yaw = [float(np.cos(hy)), 0.0, 0.0, float(np.sin(hy))]
    if front_up:
        return q_yaw
    q_flip_x = [0.0, 1.0, 0.0, 0.0]  # 180 deg around X -> local +Z points to world -Z
    return _quat_mul_wxyz(q_yaw, q_flip_x)


@dataclass
class SceneConfig:
    assets_dir: Path = ASSETS_DIR
    conveyor_x: float = 0.36
    conveyor_half_len_y: float = 0.56
    conveyor_half_width_x: float = 0.088  # total belt width = 17.6 cm
    conveyor_top_z: float = 0.068         # 6.8 cm above tabletop
    belt_speed_y: float = -0.050          # moves along -Y toward front-right in camera view
    table_half_x: float = 0.42
    table_half_y: float = 0.54
    table_thickness: float = 0.04
    box_size_xy: tuple[float, float] = (0.165, 0.165)
    box_wall_h: float = 0.048
    box_wall_t: float = 0.005
    box_orange_center: tuple[float, float] = (0.185, 0.065)   # far box (+Y)
    box_brown_center: tuple[float, float] = (0.185, -0.115)   # near box (-Y)
    cookie_len: float = 0.086
    cookie_wid: float = 0.066
    cookie_h: float = 0.028
    cookie_mass: float = 0.055
    robot: str = "yam"  # "yam" | "litearm"
    cookies: tuple[CookieSpec, ...] = (
        CookieSpec("cookie_orange_0", "orange", 0.36, 0.10, 0.0),
        CookieSpec("cookie_brown_0", "brown", 0.36, 0.25, 0.04),
        CookieSpec("cookie_brown_1", "brown", 0.36, 0.40, -0.03),
        CookieSpec("cookie_orange_1", "orange", 0.36, 0.54, 0.02),
    )
    items: tuple[ItemPlacementSpec, ...] = ()
    sorting_zones: tuple[SortingZoneSpec, ...] = ()
    seed: int | None = None


def _add_cardboard_box(
    spec: mujoco.MjSpec,
    name: str,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    h: float,
    t: float,
    mat_name: str,
    vis_mesh_name: str = "cardboard_tray_vis_mesh",
) -> None:
    """Adds a hollow open-top cardboard box at z=0: collision primitives in group=3 + beveled/flapped visual mesh in group=2."""
    body = spec.worldbody.add_body(name=name, pos=[cx, cy, 0.0])
    hx, hy = sx * 0.5, sy * 0.5
    bt = 0.004  # bottom thickness

    # Visual-only hollow cardboard tray with rounded rim and outward flaps (group=2)
    body.add_geom(
        name=f"{name}_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=vis_mesh_name,
        material=mat_name,
        group=2,
        contype=0,
        conaffinity=0,
        mass=0.0,
        density=0.0,
    )

    # Bottom plate collision (z in [0, bt], hidden group=3)
    body.add_geom(
        name=f"{name}_bottom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, bt * 0.5],
        size=[hx, hy, bt * 0.5],
        group=3,
        rgba=[0.25, 0.65, 0.90, 0.40],
        condim=4,
        friction=[0.85, 0.02, 0.005],
    )
    # Four walls collision (z in [bt, h], hidden group=3)
    wh = (h - bt) * 0.5
    wz = bt + wh
    body.add_geom(
        name=f"{name}_wall_px",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[hx - t * 0.5, 0.0, wz],
        size=[t * 0.5, hy, wh],
        group=3,
        rgba=[0.25, 0.65, 0.90, 0.40],
        condim=4,
        friction=[0.8, 0.02, 0.005],
    )
    body.add_geom(
        name=f"{name}_wall_nx",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-(hx - t * 0.5), 0.0, wz],
        size=[t * 0.5, hy, wh],
        group=3,
        rgba=[0.25, 0.65, 0.90, 0.40],
        condim=4,
        friction=[0.8, 0.02, 0.005],
    )
    body.add_geom(
        name=f"{name}_wall_py",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, hy - t * 0.5, wz],
        size=[hx - t, t * 0.5, wh],
        group=3,
        rgba=[0.25, 0.65, 0.90, 0.40],
        condim=4,
        friction=[0.8, 0.02, 0.005],
    )
    body.add_geom(
        name=f"{name}_wall_ny",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -(hy - t * 0.5), wz],
        size=[hx - t, t * 0.5, wh],
        group=3,
        rgba=[0.25, 0.65, 0.90, 0.40],
        condim=4,
        friction=[0.8, 0.02, 0.005],
    )
    # Interior cavity site (group=4)
    body.add_site(
        name=f"{name}_cavity",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, bt + wh],
        size=[hx - t, hy - t, wh],
        group=4,
        rgba=[0.15, 0.85, 0.85, 0.25],
    )


def build_sorting_scene(cfg: SceneConfig | None = None) -> tuple[mujoco.MjSpec, SceneConfig]:
    """Builds the complete YAM Pro + Conveyor + Cookie Sorting MjSpec."""
    if cfg is None:
        cfg = SceneConfig()

    tex_dir = cfg.assets_dir / "textures"
    mesh_dir = cfg.assets_dir / "meshes"
    texs = generate_cookie_textures(tex_dir, real_dir=REAL_ASSETS_DIR)
    cookie_obj = generate_pillow_pack_obj(
        mesh_dir / "cookie_pack.obj",
        length_x=cfg.cookie_len,
        width_y=cfg.cookie_wid,
        height_z=cfg.cookie_h,
        nx=24,
        ny=16,
        with_detail=False,
    )
    cookie_vis_obj = generate_pillow_pack_obj(
        mesh_dir / "cookie_pack_vis.obj",
        length_x=cfg.cookie_len,
        width_y=cfg.cookie_wid,
        height_z=cfg.cookie_h,
        nx=48,
        ny=32,
        wrinkle_amp=0.0010,
        with_detail=True,
    )
    box_vis_obj = generate_cardboard_box_visual_obj(
        mesh_dir / "cardboard_tray_vis.obj",
        sx=cfg.box_size_xy[0],
        sy=cfg.box_size_xy[1],
        h=cfg.box_wall_h,
        t=cfg.box_wall_t,
    )
    belt_half_t = 0.006
    belt_vis_obj = generate_beveled_box_obj(
        mesh_dir / "belt_vis.obj",
        sx=2.0 * (cfg.conveyor_half_width_x - 0.001),
        sy=2.0 * cfg.conveyor_half_len_y,
        sz=2.0 * belt_half_t,
        fillet_r=0.005,
        tile_m=0.25,
    )
    table_vis_obj = generate_beveled_box_obj(
        mesh_dir / "table_vis.obj",
        sx=2.0 * cfg.table_half_x,
        sy=2.0 * cfg.table_half_y,
        sz=cfg.table_thickness,
        fillet_r=0.003,
        tile_m=0.40,
    )

    # Robot: YAM Pro (default) or LiteArm SE + LiteGrip, both in the same finish.
    robot_prefix = "yam_" if cfg.robot != "litearm" else "litearm_"
    if cfg.robot == "litearm":
        robot_xml = ASSETS_DIR / "litearm" / "mjcf" / "robot.xml"
        robot_spec = mujoco.MjSpec.from_file(str(robot_xml))
        # Match the YAM Pro finish: matte dark charcoal with subtle clear-coat.
        # Move the LiteArm collision geoms from group 0 to hidden group 3.
        for g in robot_spec.geoms:
            g.rgba = [0.165, 0.172, 0.195, 1.0]
            if int(g.group) == 0:
                g.group = 3
            if hasattr(g, "specular"):
                g.specular = 0.45
            if hasattr(g, "shininess"):
                g.shininess = 0.50
    else:
        # Combine YAM Pro + linear_4310 gripper into spec
        from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml

        robot_xml = combine_arm_and_gripper_xml(ArmType.YAM_PRO, GripperType.LINEAR_4310)
        robot_spec = mujoco.MjSpec.from_file(robot_xml)

        # Style robot meshes matte dark charcoal matching reference, with subtle clear-coat specular,
        # and disable self-collision between adjacent robot arm links (overlapping CAD STL hulls).
        for g in robot_spec.geoms:
            bname = g.parent.name if hasattr(g, "parent") and g.parent is not None else ""
            g.rgba = [0.165, 0.172, 0.195, 1.0]
            if "tip" in (bname or ""):
                g.condim = 4
                g.friction = [1.6, 0.03, 0.005]
                g.solref = [0.004, 1.0]
                g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
            elif "gripper" not in (bname or ""):
                g.contype = 0
                g.conaffinity = 0
                for attr, val in (("specular", 0.45), ("shininess", 0.50)):
                    if hasattr(g, attr):
                        setattr(g, attr, val)

        arm_links = ["base", "link1", "link2", "link3", "link4", "link5", "gripper", "tip_left", "tip_right"]
        for i in range(len(arm_links) - 1):
            robot_spec.add_exclude(bodyname1=arm_links[i], bodyname2=arm_links[i + 1])

        # Wrist camera mounted on gripper body looking down toward grasp_site
        grip_body = robot_spec.body("gripper")
        grip_body.add_camera(
            name="wrist_camera",
            pos=[-0.055, 0.0, -0.042],
            euler=[0.28, 0.0, -1.5707963],
            fovy=60.0,
        )

    # Create master scene spec
    spec = mujoco.MjSpec()
    spec.modelname = "litearm_cookie_sorting" if cfg.robot == "litearm" else "yam_pro_cookie_sorting"
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

    # Visual / global / quality settings
    spec.visual.global_.offwidth = 3840
    spec.visual.global_.offheight = 2160
    spec.visual.quality.shadowsize = 8192
    spec.visual.quality.offsamples = 8
    spec.visual.headlight.ambient = [0.30, 0.30, 0.30]
    spec.visual.headlight.diffuse = [0.40, 0.40, 0.40]
    spec.visual.headlight.specular = [0.12, 0.12, 0.12]
    spec.visual.map.znear = 0.02
    spec.visual.map.shadowclip = 1.10
    spec.visual.map.haze = 0.10

    # Skybox & dark navy/slate studio checker floor matching reference background
    spec.add_texture(
        name="sky_tex",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.11, 0.13, 0.17],
        rgb2=[0.04, 0.05, 0.07],
        width=256,
        height=256,
    )
    spec.add_texture(
        name="floor_checker",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.08, 0.09, 0.12],
        rgb2=[0.13, 0.15, 0.19],
        width=512,
        height=512,
    )
    floor_mat = spec.add_material(
        name="floor_mat",
        texrepeat=[16.0, 16.0],
        specular=0.10,
        shininess=0.15,
        reflectance=0.04,
        roughness=0.80,
    )
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "floor_checker"

    # Load real CC0 PBR textures with procedural fallbacks
    t_brown = _add_tex(spec, "tex_cookie_brown", "wrapper/wrapper_brown_basecolor.png", srgb=True, fallback_path=texs["brown"])
    t_brown_n = _add_tex(spec, "tex_cookie_brown_normal", "wrapper/foil_normal.png", srgb=False)
    t_brown_r = _add_tex(spec, "tex_cookie_brown_rough", "wrapper/foil_roughness.png", srgb=False)

    t_orange = _add_tex(spec, "tex_cookie_orange", "wrapper/wrapper_orange_basecolor.png", srgb=True, fallback_path=texs["orange"])
    t_orange_n = _add_tex(spec, "tex_cookie_orange_normal", "wrapper/foil_normal.png", srgb=False)
    t_orange_r = _add_tex(spec, "tex_cookie_orange_rough", "wrapper/foil_roughness.png", srgb=False)

    t_card = _add_tex(spec, "tex_cardboard", "cardboard/cardboard_basecolor.png", srgb=True, fallback_path=texs["cardboard"])
    t_card_n = _add_tex(spec, "tex_cardboard_normal", "cardboard/cardboard_normal.png", srgb=False)
    t_card_r = _add_tex(spec, "tex_cardboard_rough", "cardboard/cardboard_roughness.png", srgb=False)

    t_belt = _add_tex(spec, "tex_belt", "belt/belt_basecolor.png", srgb=True, fallback_path=texs["belt"])
    t_belt_n = _add_tex(spec, "tex_belt_normal", "belt/belt_normal.png", srgb=False)
    t_belt_r = _add_tex(spec, "tex_belt_rough", "belt/belt_roughness.png", srgb=False)

    t_table = _add_tex(spec, "tex_table", "table/table_basecolor.png", srgb=True, fallback_path=texs["table"])
    t_table_n = _add_tex(spec, "tex_table_normal", "table/table_normal.png", srgb=False)
    t_table_r = _add_tex(spec, "tex_table_rough", "table/table_roughness.png", srgb=False)

    t_alu = _add_tex(spec, "tex_aluminum", "aluminum/aluminum_basecolor.png", srgb=True)
    t_alu_n = _add_tex(spec, "tex_aluminum_normal", "aluminum/aluminum_normal.png", srgb=False)
    t_alu_r = _add_tex(spec, "tex_aluminum_rough", "aluminum/aluminum_roughness.png", srgb=False)
    t_alu_m = _add_tex(spec, "tex_aluminum_metallic", "aluminum/aluminum_metallic.png", srgb=False)

    # Robot subtle clear-coat material (used when no override)
    spec.add_material(
        name="mat_robot_charcoal",
        rgba=[0.165, 0.172, 0.195, 1.0],
        specular=0.45,
        shininess=0.50,
        reflectance=0.05,
        roughness=0.45,
        metallic=0.15,
    )

    _bind_material_pbr(
        spec, "mat_cookie_brown",
        rgb_tex=t_brown, normal_tex=t_brown_n, rough_tex=t_brown_r,
        specular=0.50, shininess=0.40, reflectance=0.06, roughness=0.42, metallic=0.15,
    )
    _bind_material_pbr(
        spec, "mat_cookie_orange",
        rgb_tex=t_orange, normal_tex=t_orange_n, rough_tex=t_orange_r,
        specular=0.55, shininess=0.45, reflectance=0.08, roughness=0.36, metallic=0.25,
    )
    _bind_material_pbr(
        spec, "mat_cardboard",
        rgb_tex=t_card, normal_tex=t_card_n, rough_tex=t_card_r,
        texrepeat=[1.0, 1.0], specular=0.04, shininess=0.10, reflectance=0.00, roughness=0.90, metallic=0.00,
    )
    _bind_material_pbr(
        spec, "mat_belt",
        rgb_tex=t_belt, normal_tex=t_belt_n, rough_tex=t_belt_r,
        texrepeat=[1.0, 4.0], specular=0.45, shininess=0.55, reflectance=0.10, roughness=0.48, metallic=0.05,
    )
    _bind_material_pbr(
        spec, "mat_table",
        rgb_tex=t_table, normal_tex=t_table_n, rough_tex=t_table_r,
        texrepeat=[1.0, 1.0], specular=0.26, shininess=0.34, reflectance=0.05, roughness=0.62, metallic=0.00,
    )
    _bind_material_pbr(
        spec, "mat_aluminum",
        rgb_tex=t_alu, normal_tex=t_alu_n, rough_tex=t_alu_r, metallic_tex=t_alu_m,
        texrepeat=[2.0, 2.0], rgba=[0.84, 0.86, 0.89, 1.0],
        specular=0.80, shininess=0.75, reflectance=0.35, roughness=0.28, metallic=0.90,
    )
    spec.add_material(
        name="mat_steel",
        rgba=[0.44, 0.46, 0.50, 1.0],
        specular=0.65,
        shininess=0.60,
        reflectance=0.20,
        roughness=0.35,
        metallic=0.80,
    )

    spec.add_mesh(name="cookie_pack_mesh", file=str(cookie_obj), maxhullvert=64)
    spec.add_mesh(name="cookie_pack_vis_mesh", file=str(cookie_vis_obj))
    spec.add_mesh(name="cardboard_tray_vis_mesh", file=str(box_vis_obj))
    spec.add_mesh(name="belt_vis_mesh", file=str(belt_vis_obj))
    spec.add_mesh(name="table_vis_mesh", file=str(table_vis_obj))

    # Cast soft studio shadows from front-right/above (+X, +Z) so arm doesn't shadow cookies under overhead camera!
    # Wait: let's test BOTH pos=[0.45, -0.35, 1.85] (shadow falls away from belt toward boxes slightly) vs [-0.55, 0.35, 1.65]
    # Actually let's check: overhead perception needs cookie shadows on belt NOT to merge with robot arm shadow!
    # Moving key slightly toward [-0.15, -0.55, 1.85] OR [+0.55, 0.30, 1.85]: wait from [-0.55, 0.35, 1.65], arm at (0,0) casts shadow toward (+X, -Y) = directly onto belt at x=0.35, y=0.05!
    # Whereas from [0.15, 0.55, 1.85] or [-0.45, -0.35, 1.85]: let's check reference_frame.png!
    # In reference_frame.png: look at cookie_brown_0's shadow in the box and boxes' shadows on table!
    # Shadows fall toward FRONT-RIGHT / +X, -Y slightly AND soft ambient fill keeps belt green everywhere (even in arm shadow)!
    #Wait: why was belt dark in shadow? Because specular/diffuse of headlight was low AND fill didn't reach overhead belt at v>40!
    spec.worldbody.add_light(
        name="key",
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        pos=[-0.55, 0.35, 1.75],
        dir=[0.42, -0.15, -1.0],
        cutoff=75.0,
        exponent=5.0,
        diffuse=[1.05, 1.00, 0.94],
        specular=[0.55, 0.55, 0.55],
        bulbradius=0.35,
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill",
        type=mujoco.mjtLightType.mjLIGHT_POINT,
        pos=[0.90, -0.45, 1.15],
        diffuse=[0.48, 0.52, 0.60],
        specular=[0.08, 0.08, 0.08],
        castshadow=False,
    )
    spec.worldbody.add_light(
        name="rim",
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        pos=[0.10, 0.90, 1.05],
        dir=[0.0, -1.0, -0.55],
        cutoff=68.0,
        exponent=8.0,
        diffuse=[0.58, 0.64, 0.74],
        specular=[0.40, 0.40, 0.40],
        castshadow=False,
    )

    # Dark checkered floor below table
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, -0.55],
        size=[0.0, 0.0, 0.05],
        material="floor_mat",
    )

    # Tabletop at z in [-table_thickness, 0.0]: visual beveled mesh (group=2) + untouched collision box (group=3)
    table_cx, table_cy = 0.24, 0.02
    table_body = spec.worldbody.add_body(name="table", pos=[table_cx, table_cy, 0.0])
    table_body.add_geom(
        name="table_top_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="table_vis_mesh",
        pos=[0.0, 0.0, -cfg.table_thickness * 0.5],
        material="mat_table",
        group=2,
        contype=0,
        conaffinity=0,
        mass=0.0,
        density=0.0,
    )
    table_body.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, -cfg.table_thickness * 0.5],
        size=[cfg.table_half_x, cfg.table_half_y, cfg.table_thickness * 0.5],
        group=3,
        rgba=[0.80, 0.75, 0.65, 0.35],
        condim=4,
        friction=[0.8, 0.02, 0.005],
    )

    # Attach the selected robot at (0, 0, 0) on tabletop
    robot_frame = spec.worldbody.add_frame(pos=[0.0, 0.0, 0.0])
    spec.attach(robot_spec, frame=robot_frame, prefix=robot_prefix)

    if cfg.robot != "litearm":
        # Position servos for YAM Pro 6 arm joints + 2 gripper finger joints
        arm_kp = [140.0, 160.0, 160.0, 90.0, 45.0, 35.0]
        arm_kv = [14.0, 16.0, 16.0, 8.0, 4.0, 3.0]
        for idx in range(6):
            jname = f"yam_joint{idx + 1}"
            jnt = spec.joint(jname)
            dmp = 0.6 if idx < 3 else 0.25
            armt = 0.02 if idx < 3 else 0.008
            jnt.damping = [dmp, dmp, dmp]
            jnt.armature = armt
            act = spec.add_actuator(
                name=f"act_joint{idx + 1}",
                target=jname,
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
            )
            act.set_to_position(kp=arm_kp[idx], kv=arm_kv[idx])
            act.forcelimited = True
            act.forcerange = [-35.0, 35.0] if idx < 3 else [-15.0, 15.0]
            act.ctrllimited = True
            act.ctrlrange = list(jnt.range)

        for fn in ["yam_joint7", "yam_joint8"]:
            jnt = spec.joint(fn)
            jnt.damping = [0.5, 0.5, 0.5]
            jnt.armature = 0.01
        act_g = spec.add_actuator(
            name="act_gripper",
            target="yam_joint7",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        act_g.set_to_position(kp=320.0, kv=24.0)
        act_g.forcelimited = True
        act_g.forcerange = [-30.0, 30.0]
        act_g.ctrllimited = True
        act_g.ctrlrange = list(spec.joint("yam_joint7").range)

    # --- Conveyor Belt Structure (static frame + moving belt body) ---
    cx = cfg.conveyor_x
    hy = cfg.conveyor_half_len_y
    hx = cfg.conveyor_half_width_x
    top_z = cfg.conveyor_top_z
    belt_half_t = 0.006
    rail_w = 0.014
    rail_h = 0.022

    conv_frame = spec.worldbody.add_body(name="conveyor_frame", pos=[cx, 0.0, 0.0])
    # Aluminum side rails along Y (visual + collision)
    for side_name, sx in [("left", -(hx + rail_w * 0.5)), ("right", hx + rail_w * 0.5)]:
        conv_frame.add_geom(
            name=f"conv_rail_{side_name}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[sx, 0.0, top_z - belt_half_t - 0.006],
            size=[rail_w * 0.5, hy + 0.015, rail_h * 0.5],
            material="mat_aluminum",
        )
    # Support bed underneath belt (keeps belt supported visually)
    conv_frame.add_geom(
        name="conv_bed",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, top_z - 0.022],
        size=[hx, hy, 0.010],
        material="mat_steel",
    )
    # End rollers
    for end_name, ey in [("front", -hy), ("back", hy)]:
        conv_frame.add_geom(
            name=f"conv_roller_{end_name}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, ey, top_z - 0.014],
            euler=[0.0, 1.5707963, 0.0],
            size=[0.014, hx + rail_w],
            material="mat_steel",
        )
    # L-bracket legs bolted to tabletop (matches Photo 1 right & Photo 2)
    for leg_y in [-hy + 0.14, hy - 0.14]:
        for side_x in [-(hx + rail_w + 0.004), hx + rail_w + 0.004]:
            conv_frame.add_geom(
                name=f"conv_leg_{leg_y:+.2f}_{side_x:+.2f}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[side_x, leg_y, (top_z - 0.006) * 0.5],
                size=[0.004, 0.016, (top_z - 0.006) * 0.5],
                material="mat_aluminum",
            )
            conv_frame.add_geom(
                name=f"conv_foot_{leg_y:+.2f}_{side_x:+.2f}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[side_x + (0.012 if side_x > 0 else -0.012), leg_y, 0.002],
                size=[0.016, 0.020, 0.002],
                material="mat_aluminum",
            )

    # Moving belt surface body (treadmill slide joint along Y, reset qpos=0 every step while keeping qvel=belt_speed_y)
    belt_body = spec.worldbody.add_body(
        name="conveyor_belt",
        pos=[cx, 0.0, top_z - belt_half_t],
    )
    belt_body.add_joint(
        name="conveyor_belt_slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, 1.0, 0.0],
        damping=[0.0, 0.0, 0.0],
    )
    belt_body.add_geom(
        name="conveyor_belt_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="belt_vis_mesh",
        pos=[0.0, 0.0, 0.0],
        material="mat_belt",
        group=2,
        contype=0,
        conaffinity=0,
        mass=0.0,
        density=0.0,
    )
    belt_body.add_geom(
        name="conveyor_belt_surface",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0],
        size=[hx - 0.001, hy, belt_half_t],
        group=3,
        rgba=[0.18, 0.55, 0.45, 0.45],
        mass=2.0,
        condim=4,
        friction=[1.1, 0.03, 0.005],
        solref=[0.005, 1.0],
    )
    belt_act = spec.add_actuator(
        name="act_conveyor_belt",
        target="conveyor_belt_slide",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    belt_act.set_to_velocity(kv=200.0)

    # Exclude collision between conveyor_frame and conveyor_belt
    spec.add_exclude(bodyname1="conveyor_frame", bodyname2="conveyor_belt")

    # --- Sorting Boxes (multi-item zones OR legacy 2-box cookie sorting) ---
    if cfg.sorting_zones:
        zone_mesh_cache: dict[tuple[float, float, float, float], str] = {}
        for z in cfg.sorting_zones:
            key = (round(z.size_xy[0], 4), round(z.size_xy[1], 4), round(z.wall_h, 4), round(z.wall_t, 4))
            if key not in zone_mesh_cache:
                mname = f"cardboard_tray_vis_{key[0]:.3f}_{key[1]:.3f}"
                if key[:2] == (round(cfg.box_size_xy[0], 4), round(cfg.box_size_xy[1], 4)):
                    zone_mesh_cache[key] = "cardboard_tray_vis_mesh"
                else:
                    z_obj = generate_cardboard_box_visual_obj(
                        mesh_dir / f"{mname}.obj",
                        sx=z.size_xy[0],
                        sy=z.size_xy[1],
                        h=z.wall_h,
                        t=z.wall_t,
                    )
                    spec.add_mesh(name=mname, file=str(z_obj))
                    zone_mesh_cache[key] = mname
            r_f, g_f, b_f = [c / 255.0 for c in z.accent_rgb]
            zone_mat_name = f"mat_zone_{z.name}"
            spec.add_material(
                name=zone_mat_name,
                rgba=[r_f, g_f, b_f, 1.0],
                specular=0.14,
                shininess=0.22,
                reflectance=0.04,
                roughness=0.78,
            )
            _add_cardboard_box(
                spec,
                z.name,
                z.center_xy[0],
                z.center_xy[1],
                z.size_xy[0],
                z.size_xy[1],
                z.wall_h,
                z.wall_t,
                zone_mat_name,
                vis_mesh_name=zone_mesh_cache[key],
            )
            # Subtle rim strip on -X wall facing robot/camera
            z_body = spec.body(z.name)
            z_body.add_geom(
                name=f"{z.name}_badge",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[-(z.size_xy[0] * 0.5 - 0.008), 0.0, z.wall_h + 0.0015],
                size=[0.008, z.size_xy[1] * 0.40, 0.0015],
                rgba=[0.92, 0.92, 0.90, 1.0],
                group=2,
                contype=0,
                conaffinity=0,
                mass=0.0,
                density=0.0,
            )
    else:
        _add_cardboard_box(
            spec,
            "box_orange",
            cfg.box_orange_center[0],
            cfg.box_orange_center[1],
            cfg.box_size_xy[0],
            cfg.box_size_xy[1],
            cfg.box_wall_h,
            cfg.box_wall_t,
            "mat_cardboard",
        )
        _add_cardboard_box(
            spec,
            "box_brown",
            cfg.box_brown_center[0],
            cfg.box_brown_center[1],
            cfg.box_size_xy[0],
            cfg.box_size_xy[1],
            cfg.box_wall_h,
            cfg.box_wall_t,
            "mat_cardboard",
        )

    # --- Items / Cookies on the Belt ---
    if cfg.items:
        for it in cfg.items:
            item_spec = mujoco.MjSpec.from_file(str(it.model_xml))
            item_spec.worldbody.first_body().add_freejoint(name="freejoint")
            spawn_z = cfg.conveyor_top_z + float(it.size_xyz_m[2]) * 0.5 + 0.001
            quat = item_orientation_quat_wxyz(it.init_yaw_rad, it.front_up)
            frame = spec.worldbody.add_frame(
                pos=[it.init_x, it.init_y, spawn_z],
                quat=quat,
            )
            spec.attach(item_spec, frame=frame, prefix=f"{it.name}__")
    else:
        for ck in cfg.cookies:
            mat = "mat_cookie_orange" if ck.kind == "orange" else "mat_cookie_brown"
            spawn_z = cfg.conveyor_top_z + cfg.cookie_h * 0.5 + 0.001
            cbody = spec.worldbody.add_body(
                name=ck.name,
                pos=[ck.init_x, ck.init_y, spawn_z],
                euler=[0.0, 0.0, ck.init_yaw_rad],
            )
            cbody.add_freejoint(name=f"{ck.name}_freejoint")
            # Visual mesh (high-res 48x32 crimped/wrinkled pillow pack, visual-only)
            cbody.add_geom(
                name=f"{ck.name}_vis",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="cookie_pack_vis_mesh",
                material=mat,
                group=2,
                contype=0,
                conaffinity=0,
                mass=0.0,
                density=0.0,
            )
            # Collision mesh (high-friction soft foil wrapper)
            cbody.add_geom(
                name=f"{ck.name}_col",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="cookie_pack_mesh",
                group=3,
                mass=cfg.cookie_mass,
                condim=4,
                friction=[1.3, 0.03, 0.005],
                solref=[0.004, 1.0],
                solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
                rgba=[0.2, 0.8, 0.4, 0.45],
            )

    # --- Overview and Side Cameras matching Image 2 ---
    # Place camera in front-left (-X, -Y) looking diagonally across arm, boxes, and belt toward (+X, +Y)
    cam_pos = np.array([-0.20, -0.52, 0.42])
    cam_target = np.array([0.23, 0.03, 0.12])
    z_axis = cam_pos - cam_target  # MuJoCo camera looks along -Z
    z_axis /= np.linalg.norm(z_axis)
    up = np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(up, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    spec.worldbody.add_camera(
        name="main_camera",
        pos=cam_pos.tolist(),
        xyaxes=np.concatenate([x_axis, y_axis]).tolist(),
        fovy=40.0,
    )

    # Overhead inspection camera for perception / verification (covers full belt y in [-0.52, +0.58])
    spec.worldbody.add_camera(
        name="overhead_camera",
        pos=[0.34, 0.04, 1.08],
        xyaxes=[0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
        fovy=60.0,
    )

    # Closer hero crop camera matching the reference photo framing (boxes + conveyor + lower arm)
    h_pos = np.array([-0.14, -0.34, 0.36])
    h_tgt = np.array([0.23, 0.04, 0.08])
    hz = h_pos - h_tgt
    hz /= np.linalg.norm(hz)
    hx_ax = np.cross(up, hz)
    hx_ax /= np.linalg.norm(hx_ax)
    hy_ax = np.cross(hz, hx_ax)
    spec.worldbody.add_camera(
        name="hero_camera",
        pos=h_pos.tolist(),
        xyaxes=np.concatenate([hx_ax, hy_ax]).tolist(),
        fovy=40.0,
    )

    return spec, cfg
