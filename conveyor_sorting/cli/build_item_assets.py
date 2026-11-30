"""Converts SimReady USD packages and procedural cookie packs into normalized MuJoCo MJCF item assets.

Each generated item package under ``assets/items/<item_id>/`` is self-contained:
- ``model.xml``: Pure MJCF asset (no floor/lights/freejoint), canonical ``+Z`` front / ``-Z`` back,
  ``+X`` long horizontal axis, ``+Y`` narrow graspable width, origin at AABB center ``(0, 0, 0)``.
- ``meshes/``: Disjoint ``body_vis.obj`` (and optional ``cap_vis.obj``/``end_vis.obj``) + ``label_vis.obj``
  (front ``+Z`` face only), plus symmetric both-sides-stable collision meshes where applicable.
- ``textures/``: Clean blank body PBR maps (basecolor, normal, roughness) + crisp front-only Label PNG.

Run from the project root when source assets change:
    uv run --offline --with usd-core --with numpy --with trimesh --with pillow --with opencv-python-headless -m conveyor_sorting.cli.build_item_assets
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import zipfile
import zlib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom
import trimesh

from conveyor_sorting.paths import ASSETS_DIR, PROJECT_ROOT

SIMREADY_DIR = PROJECT_ROOT / "third_party" / "assets_simready"
ITEMS_DIR = ASSETS_DIR / "items"
REAL_ASSETS_DIR = ASSETS_DIR / "real"


@dataclass(frozen=True)
class ItemBuildSpec:
    item_id: str
    zip_name: str | None
    scale: float
    mass_kg: float
    rotation_kind: str  # "bar" | "a01" | "j01" | "h01" | "l01" | "pillow"
    label_id: str
    label_title: str
    label_sub: str
    category: str
    accent_rgb: tuple[int, int, int]
    base_rgb: tuple[int, int, int]
    secondary_rgb: tuple[int, int, int] | None = None
    specular: float = 0.35
    shininess: float = 0.35
    roughness: float = 0.55
    metallic: float = 0.05
    circular_label: bool = False
    square_produce_label: bool = False
    preserve_alb: bool = False


ITEM_SPECS: tuple[ItemBuildSpec, ...] = (
    ItemBuildSpec(
        item_id="protein_bar",
        zip_name="food_prepared_bar_h01.zip",
        scale=0.78,
        mass_kg=0.042,
        rotation_kind="bar",
        label_id="LBL-BAR-01",
        label_title="BAR-01",
        label_sub="PROTEIN",
        category="snack_bar",
        accent_rgb=(54, 78, 128),
        base_rgb=(190, 194, 224),
        specular=0.45,
        shininess=0.40,
        roughness=0.45,
        metallic=0.10,
    ),
    ItemBuildSpec(
        item_id="choco_tin",
        zip_name="food_processed_boxedFood_a01.zip",
        scale=0.80,
        mass_kg=0.120,
        rotation_kind="a01",
        label_id="LBL-BOX-01",
        label_title="BOX-01",
        label_sub="CHOCO TIN",
        category="boxed_food",
        accent_rgb=(186, 26, 42),
        base_rgb=(228, 32, 52),
        secondary_rgb=(228, 32, 52),
        specular=0.55,
        shininess=0.50,
        roughness=0.35,
        metallic=0.25,
    ),
    ItemBuildSpec(
        item_id="brownie_box",
        zip_name="food_processed_boxedFood_j01.zip",
        scale=0.45,
        mass_kg=0.065,
        rotation_kind="j01",
        label_id="LBL-BOX-02",
        label_title="BOX-02",
        label_sub="BROWNIE",
        category="boxed_food",
        accent_rgb=(196, 98, 28),
        base_rgb=(238, 140, 50),
        specular=0.18,
        shininess=0.22,
        roughness=0.72,
        metallic=0.00,
    ),
    ItemBuildSpec(
        item_id="pork_can",
        zip_name="food_processed_cannedFood_h01(3).zip",
        scale=0.95,
        mass_kg=0.075,
        rotation_kind="h01",
        label_id="LBL-CAN-01",
        label_title="CAN-01",
        label_sub="PORK",
        category="canned_food",
        accent_rgb=(24, 52, 118),
        base_rgb=(26, 56, 124),
        secondary_rgb=(238, 224, 52),
        specular=0.55,
        shininess=0.50,
        roughness=0.35,
        metallic=0.35,
    ),
    ItemBuildSpec(
        item_id="tomato_can",
        zip_name="food_processed_cannedFood_l01.zip",
        scale=0.78,
        mass_kg=0.085,
        rotation_kind="l01",
        label_id="LBL-CAN-02",
        label_title="CAN-02",
        label_sub="TOMATO",
        category="canned_food",
        accent_rgb=(172, 34, 40),
        base_rgb=(174, 46, 52),
        secondary_rgb=(228, 222, 200),
        specular=0.65,
        shininess=0.60,
        roughness=0.30,
        metallic=0.60,
        circular_label=True,
    ),
    ItemBuildSpec(
        item_id="cookie_orange",
        zip_name=None,
        scale=1.00,
        mass_kg=0.055,
        rotation_kind="pillow",
        label_id="LBL-CK-01",
        label_title="CK-01",
        label_sub="ORANGE",
        category="cookie_pack",
        accent_rgb=(220, 88, 48),
        base_rgb=(228, 100, 62),
        specular=0.50,
        shininess=0.42,
        roughness=0.38,
        metallic=0.20,
    ),
    ItemBuildSpec(
        item_id="cookie_brown",
        zip_name=None,
        scale=1.00,
        mass_kg=0.055,
        rotation_kind="pillow",
        label_id="LBL-CK-02",
        label_title="CK-02",
        label_sub="CHOCO",
        category="cookie_pack",
        accent_rgb=(78, 56, 44),
        base_rgb=(78, 60, 50),
        specular=0.48,
        shininess=0.40,
        roughness=0.42,
        metallic=0.15,
    ),
    # --- 5 New Irregular SimReady Assets ---
    ItemBuildSpec(
        item_id="boxed_drink",
        zip_name="food_beverage_boxedDrink_g01.zip",
        scale=0.72,
        mass_kg=0.095,
        rotation_kind="drink_flat",
        label_id="LBL-DRK-01",
        label_title="DRK-01",
        label_sub="JUICE BOX",
        category="beverage_carton",
        accent_rgb=(26, 62, 138),
        base_rgb=(36, 48, 128),
        secondary_rgb=(235, 235, 238),
        specular=0.28,
        shininess=0.30,
        roughness=0.48,
        metallic=0.05,
    ),
    ItemBuildSpec(
        item_id="banana",
        zip_name="food_produce_banana_o01.zip",
        scale=0.72,
        mass_kg=0.075,
        rotation_kind="produce_y90",
        label_id="LBL-FRT-01",
        label_title="FRT-01",
        label_sub="BANANA",
        category="fresh_fruit",
        accent_rgb=(176, 132, 24),
        base_rgb=(224, 185, 72),
        specular=0.22,
        shininess=0.22,
        roughness=0.62,
        metallic=0.0,
        square_produce_label=True,
        preserve_alb=True,
    ),
    ItemBuildSpec(
        item_id="mango",
        zip_name="food_produce_mango_k01.zip",
        scale=0.72,
        mass_kg=0.110,
        rotation_kind="produce_y90",
        label_id="LBL-FRT-02",
        label_title="FRT-02",
        label_sub="MANGO",
        category="fresh_fruit",
        accent_rgb=(76, 118, 42),
        base_rgb=(120, 139, 60),
        specular=0.28,
        shininess=0.28,
        roughness=0.52,
        metallic=0.0,
        square_produce_label=True,
        preserve_alb=True,
    ),
    ItemBuildSpec(
        item_id="onion",
        zip_name="food_produce_onion_c01.zip",
        scale=0.72,
        mass_kg=0.085,
        rotation_kind="produce_y90",
        label_id="LBL-VEG-01",
        label_title="VEG-01",
        label_sub="ONION",
        category="fresh_produce",
        accent_rgb=(136, 52, 82),
        base_rgb=(147, 92, 99),
        specular=0.24,
        shininess=0.24,
        roughness=0.58,
        metallic=0.0,
        square_produce_label=True,
        preserve_alb=True,
    ),
    ItemBuildSpec(
        item_id="potato",
        zip_name="food_produce_potato_m01.zip",
        scale=0.76,
        mass_kg=0.095,
        rotation_kind="produce_y90",
        label_id="LBL-VEG-02",
        label_title="VEG-02",
        label_sub="POTATO",
        category="fresh_produce",
        accent_rgb=(128, 80, 54),
        base_rgb=(147, 99, 77),
        specular=0.15,
        shininess=0.15,
        roughness=0.75,
        metallic=0.0,
        square_produce_label=True,
        preserve_alb=True,
    ),
)


def _apply_canonical_rotation(verts: np.ndarray, kind: str) -> np.ndarray:
    """Applies right-handed rotation so +Z is front, -Z is back, X is long axis, Y is grasp width."""
    v = np.asarray(verts, dtype=np.float64)
    if kind == "bar":
        # USD: X=thickness(0.0165), Y=length(0.1613), Z=width(0.0622) -> +X_usd is front (+Z_can)
        return np.column_stack([v[:, 1], v[:, 2], v[:, 0]])
    if kind == "a01":
        # USD: X=width(0.0777), Y=length(0.1278), Z=height(0.0488) -> rotate +90 deg Z
        return np.column_stack([-v[:, 1], v[:, 0], v[:, 2]])
    if kind == "j01":
        # USD: X=thickness(0.0601), Y=width(0.1507), Z=length(0.1801) -> +X_usd is front (+Z_can)
        return np.column_stack([-v[:, 2], v[:, 1], v[:, 0]])
    if kind == "h01":
        # USD: X=width(0.0538), Y=length(0.0943), Z=height(0.0499) -> rotate +90 deg Z
        return np.column_stack([-v[:, 1], v[:, 0], v[:, 2]])
    if kind == "l01":
        # USD: circular cylinder already upright along +Z
        return v.copy()
    if kind == "drink_flat":
        # USD: X=thickness(0.0390), Y=width(0.0514), Z=length(0.1688) -> lay flat with +Z_usd->+X, +X_usd (JUICMEX front)->+Z_can
        return np.column_stack([v[:, 2], -v[:, 1], v[:, 0]])
    if kind == "produce_y90":
        # USD: Z is thin resting axis, Y is long axis -> rotate +90 deg Z so X=long, Y=narrow
        return np.column_stack([-v[:, 1], v[:, 0], v[:, 2]])
    raise ValueError(f"Unknown rotation kind: {kind}")


def _write_obj_with_uvs(out_path: Path, verts: np.ndarray, uvs: np.ndarray, faces: np.ndarray, comment: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(f"# {comment}\n")
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        for a, b, c in faces:
            f.write(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n")
    os.replace(tmp_path, out_path)


def _write_obj_simple(out_path: Path, verts: np.ndarray, faces: np.ndarray, comment: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(f"# {comment}\n")
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for a, b, c in faces:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")
    os.replace(tmp_path, out_path)


def _write_obj_face_uvs(
    out_path: Path,
    verts: np.ndarray,
    faces: np.ndarray,
    uv_coords: np.ndarray,
    face_uv_idx: np.ndarray,
    comment: str,
) -> None:
    """Writes an OBJ preserving arbitrary face-varying UV coordinates."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(f"# {comment}\n")
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uv_coords:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        for (va, vb, vc), (ua, ub, uc) in zip(faces, face_uv_idx):
            f.write(f"f {va + 1}/{ua + 1} {vb + 1}/{ub + 1} {vc + 1}/{uc + 1}\n")
    os.replace(tmp_path, out_path)


def label_to_aruco_id(label_id: str) -> int:
    """Deterministic asset-free mapping from Label string to OpenCV DICT_4X4_1000 ID."""
    return int(zlib.crc32(label_id.encode("utf-8")) % 1000)


def _mesh_subset_with_planar_uv(
    verts: np.ndarray,
    faces: np.ndarray,
    face_mask: np.ndarray,
    uv_bounds_xy: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts a subset of faces with compacted vertices and clean planar XY UVs in [0, 1]."""
    sub_faces = faces[face_mask]
    uniq, inv = np.unique(sub_faces.reshape(-1), return_inverse=True)
    sub_verts = verts[uniq]
    new_faces = inv.reshape(-1, 3)

    if uv_bounds_xy is None:
        xmin, ymin = sub_verts[:, 0].min(), sub_verts[:, 1].min()
        xmax, ymax = sub_verts[:, 0].max(), sub_verts[:, 1].max()
    else:
        xmin, xmax, ymin, ymax = uv_bounds_xy
    dx = max(xmax - xmin, 1e-6)
    dy = max(ymax - ymin, 1e-6)
    u = np.clip((sub_verts[:, 0] - xmin) / dx, 0.0, 1.0)
    # Note: OBJ vt v=0 is bottom of PNG, v=1 is top of PNG (OpenGL convention in MuJoCo)
    v = np.clip((sub_verts[:, 1] - ymin) / dy, 0.0, 1.0)
    uvs = np.column_stack([u, v])
    return sub_verts, uvs, new_faces


def _mesh_subset_with_triplanar_uv(
    verts: np.ndarray,
    faces: np.ndarray,
    face_mask: np.ndarray,
    scale_m: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts a subset of faces with smooth wrapped UVs in [0.05, 0.95] for clean tile-free base maps."""
    sub_faces = faces[face_mask]
    uniq, inv = np.unique(sub_faces.reshape(-1), return_inverse=True)
    sub_verts = verts[uniq]
    new_faces = inv.reshape(-1, 3)
    # Smooth normalized projection avoiding texture border clipping
    u = np.mod((sub_verts[:, 0] + sub_verts[:, 2] * 0.5) / scale_m + 0.5, 1.0)
    v = np.mod((sub_verts[:, 1] + sub_verts[:, 2] * 0.5) / scale_m + 0.5, 1.0)
    return sub_verts, np.column_stack([u, v]), new_faces


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ):
        if Path(cand).exists():
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


def _make_blank_texture(
    out_path: Path,
    rgb: tuple[int, int, int],
    noise_sigma: float = 2.5,
    stripe_crimp: bool = False,
    seed: int = 11,
) -> None:
    """Creates a clean blank basecolor texture with zero text/labels/barcodes."""
    W, H = 512, 512
    rng = np.random.default_rng(seed)
    arr = np.full((H, W, 3), rgb, dtype=np.float32)
    arr += rng.normal(0.0, noise_sigma, size=(H, W, 1))
    if stripe_crimp:
        vs = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        arr += (np.sin(vs * 40.0 * np.pi) * 2.5)[:, :, None]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_u8).save(out_path, optimize=True)


def _make_front_label_texture(out_path: Path, item: ItemBuildSpec, aspect_xy: float) -> None:
    """Creates a front-only sticker embedding a real DICT_4X4_1000 ArUco visual code + text banner."""
    H = 512
    if item.square_produce_label or item.circular_label:
        W = 512
    else:
        W = int(np.clip(round(H * aspect_xy), 512, 2560))
    img = Image.new("RGB", (W, H), item.secondary_rgb or item.base_rgb)
    draw = ImageDraw.Draw(img)

    rng = np.random.default_rng(101 + (zlib.crc32(item.item_id.encode("utf-8")) % 1000))
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    aruco_id = label_to_aruco_id(item.label_id)

    font_big = _load_font(56 if not item.circular_label else 46)
    font_sub = _load_font(38 if not item.circular_label else 32)

    if item.circular_label:
        cx, cy, rad = W // 2, H // 2, 206
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(248, 247, 244), outline=(35, 35, 35), width=8)
        draw.rectangle([cx - 125, cy - 142, cx + 125, cy - 88], fill=item.accent_rgb)
        draw.text((cx, cy - 115), item.label_id, fill=(255, 255, 255), font=font_sub, anchor="mm")
        tag_sz = 204
        tag = cv2.aruco.generateImageMarker(aruco_dict, aruco_id, tag_sz)
        tag_rgb = Image.fromarray(cv2.cvtColor(tag, cv2.COLOR_GRAY2RGB))
        img.paste(tag_rgb, (cx - tag_sz // 2, cy - 68))
    elif item.square_produce_label:
        # Pure-white square produce sticker with wide 74 px quiet zone on all 4 edges (zero dark borders/banners)
        draw.rectangle([0, 0, W, H], fill=(252, 252, 250))
        tag_sz = 364
        tag = cv2.aruco.generateImageMarker(aruco_dict, aruco_id, tag_sz)
        tag_rgb = Image.fromarray(cv2.cvtColor(tag, cv2.COLOR_GRAY2RGB))
        img.paste(tag_rgb, ((W - tag_sz) // 2, (H - tag_sz) // 2))
    elif W >= 700:
        # Elongated carton (e.g. boxed_drink, pork_can): left color bar + guaranteed 4-sided white quiet zone
        pad_x = int(0.045 * W)
        pad_y = int(0.06 * H)
        x0, y0, x1, y1 = pad_x, pad_y, W - pad_x, H - pad_y
        draw.rounded_rectangle([x0, y0, x1, y1], radius=18, fill=(252, 252, 250), outline=(30, 30, 32), width=4)

        side_w = int(0.18 * (x1 - x0))
        draw.rounded_rectangle([x0 + 8, y0 + 8, x0 + side_w, y1 - 8], radius=10, fill=item.accent_rgb)

        avail_h = (y1 - y0) - 72
        avail_w = (x1 - (x0 + side_w)) - 72
        tag_sz = int(min(avail_h * 0.94, avail_w * 0.88, 368))
        tag = cv2.aruco.generateImageMarker(aruco_dict, aruco_id, tag_sz)
        tag_rgb = Image.fromarray(cv2.cvtColor(tag, cv2.COLOR_GRAY2RGB))
        tx = x0 + side_w + (x1 - (x0 + side_w) - tag_sz) // 2
        ty = (y0 + y1 - tag_sz) // 2
        img.paste(tag_rgb, (tx, ty))
    else:
        pad_x = int(0.05 * W)
        pad_y = int(0.06 * H)
        x0, y0, x1, y1 = pad_x, pad_y, W - pad_x, H - pad_y
        draw.rounded_rectangle([x0, y0, x1, y1], radius=20, fill=(252, 252, 250), outline=(30, 30, 32), width=6)

        ban_h = int(0.18 * (y1 - y0))
        draw.rounded_rectangle([x0 + 8, y0 + 8, x1 - 8, y0 + ban_h], radius=10, fill=item.accent_rgb)
        draw.text(((x0 + x1) // 2, y0 + 8 + (ban_h - 8) // 2), item.label_id, fill=(255, 255, 255), font=font_sub, anchor="mm")

        avail_h = y1 - (y0 + ban_h) - 20
        avail_w = (x1 - x0) - 32
        tag_sz = int(min(avail_h * 0.85, avail_w * 0.70, 310))
        tag = cv2.aruco.generateImageMarker(aruco_dict, aruco_id, tag_sz)
        tag_rgb = Image.fromarray(cv2.cvtColor(tag, cv2.COLOR_GRAY2RGB))
        tx = (x0 + x1 - tag_sz) // 2
        ty = y0 + ban_h + (y1 - (y0 + ban_h) - tag_sz) // 2
        img.paste(tag_rgb, (tx, ty))

    arr = np.asarray(img, dtype=np.float32) + rng.normal(0.0, 1.0, size=(H, W, 1))
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_u8).save(out_path, optimize=True)


def _extract_pbr_maps(
    zip_sub: Path,
    tex_dir: Path,
    prefix: str,
    preserve_alb: bool = False,
) -> tuple[str | None, str | None, str | None]:
    """Extracts normal, roughness (ORM G-channel), and optionally original albedo texture."""
    nor_src = [p for p in zip_sub.rglob("Textures/*_nor.png") if ".thumbs" not in str(p)]
    orm_src = [p for p in zip_sub.rglob("Textures/*_orm.png") if ".thumbs" not in str(p)]
    alb_src = [p for p in zip_sub.rglob("Textures/*_alb.png") if ".thumbs" not in str(p)]

    nor_name = None
    if nor_src:
        nor_im = Image.open(nor_src[0]).convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        nor_name = f"{prefix}_normal.png"
        nor_im.save(tex_dir / nor_name, optimize=True)

    rough_name = None
    if orm_src:
        orm_arr = np.asarray(Image.open(orm_src[0]).convert("RGB"))
        rough_im = Image.fromarray(orm_arr[:, :, 1]).resize((512, 512), Image.Resampling.BILINEAR)
        rough_name = f"{prefix}_roughness.png"
        rough_im.save(tex_dir / rough_name, optimize=True)

    alb_name = None
    if preserve_alb and alb_src:
        alb_im = Image.open(alb_src[0]).convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        alb_name = f"{prefix}_alb.png"
        alb_im.save(tex_dir / alb_name, optimize=True)

    return nor_name, rough_name, alb_name


def _generate_symmetric_pillow_mesh(
    length_x: float,
    width_y: float,
    height_z: float,
    nx: int = 48,
    ny: int = 32,
    wrinkle_amp: float = 0.0006,
    with_detail: bool = True,
    flat_cap_ratio: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Generates a symmetric pillow-pack mesh whose +Z and -Z faces are equally flat and stable."""
    lx, wy, hz = length_x * 0.5, width_y * 0.5, height_z * 0.5
    n_ring = 2 * ny
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    us = np.linspace(0.0, 1.0, nx + 1)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)

    for u in us:
        x = (u - 0.5) * length_x
        ax = abs(2.0 * u - 1.0)
        z_scale = max(0.14, (1.0 - ax**3.2) ** 0.65)
        y_scale = max(0.88, 1.0 - 0.12 * (ax**4.0))
        crimp_zone = max(0.0, (ax - 0.82) / 0.18)

        for th in thetas:
            ct, st = float(np.cos(th)), float(np.sin(th))
            y = wy * y_scale * np.sign(ct) * (abs(ct) ** 0.55)
            # Symmetric flattened profile on BOTH +Z and -Z so either side rests stably!
            z_mag = hz * z_scale * (abs(st) ** 0.36)
            z = np.sign(st) * z_mag
            # Flatten central resting plateau on both sides
            if abs(y) < wy * flat_cap_ratio and ax < 0.72 and abs(st) > 0.35:
                z = np.sign(st) * min(abs(z), hz * 0.96)
                if abs(z) > hz * 0.88:
                    z = np.sign(st) * hz * 0.96
            if with_detail:
                wrinkle = wrinkle_amp * np.sin(14.0 * u + 2.5 * ct) * np.sin(8.0 * ct + 4.0 * u) * (1.0 - 0.7 * crimp_zone)
                crimp_z = 0.0005 * crimp_zone * np.sin(40.0 * (y / wy))
                z += wrinkle * (0.25 if abs(z) > hz * 0.90 else 1.0) + crimp_z
            verts.append((x, y, z))

    for ix in range(nx):
        r0, r1 = ix * n_ring, (ix + 1) * n_ring
        for it in range(n_ring):
            itn = (it + 1) % n_ring
            v00, v01, v10, v11 = r0 + it, r0 + itn, r1 + it, r1 + itn
            faces.append((v00, v01, v11))
            faces.append((v00, v11, v10))

    c_left = len(verts)
    verts.append((-lx, 0.0, 0.0))
    for it in range(n_ring):
        faces.append((c_left, (it + 1) % n_ring, it))

    c_right = len(verts)
    verts.append((lx, 0.0, 0.0))
    rlast = nx * n_ring
    for it in range(n_ring):
        faces.append((c_right, rlast + it, rlast + ((it + 1) % n_ring)))

    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64)


def _write_item_model_xml(
    item_dir: Path,
    item: ItemBuildSpec,
    size_xyz: np.ndarray,
    visual_parts: list[tuple[str, str, str]],
    collision_geoms: list[dict],
) -> None:
    """Writes a compliant standalone MJCF model.xml for the item."""
    lines = [
        f'<mujoco model="{item.item_id}">',
        '  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>',
        '  <default>',
        '    <default class="visual">',
        '      <geom group="2" contype="0" conaffinity="0" density="0" mass="0"/>',
        '    </default>',
        '    <default class="collision">',
        '      <geom group="3" contype="1" conaffinity="1" condim="6" friction="1.2 0.03 0.012" solref="0.004 1.0" solimp="0.95 0.99 0.001 0.5 2.0"/>',
        '    </default>',
        '  </default>',
        '  <asset>',
    ]
    # Add textures and materials
    seen_mats = set()
    for mesh_name, obj_file, mat_name in visual_parts:
        lines.append(f'    <mesh name="{mesh_name}" file="{obj_file}"/>')
        if mat_name not in seen_mats:
            seen_mats.add(mat_name)

    for col in collision_geoms:
        if col["type"] == "mesh":
            lines.append(f'    <mesh name="{col["meshname"]}" file="{col["file"]}" maxhullvert="64"/>')

    # Textures present in textures/
    tex_dir = item_dir / "textures"
    for png in sorted(tex_dir.glob("*.png")):
        tname = f"tex_{item.item_id}_{png.stem}"
        cspace = "sRGB" if "basecolor" in png.stem or "label" in png.stem else "linear"
        lines.append(f'    <texture name="{tname}" type="2d" file="{png.name}" colorspace="{cspace}"/>')

    # Materials
    nor_tex = f"tex_{item.item_id}_normal" if (tex_dir / "normal.png").exists() else None
    rgh_tex = f"tex_{item.item_id}_roughness" if (tex_dir / "roughness.png").exists() else None

    for mat_name in sorted(seen_mats):
        if mat_name == "mat_label":
            tex_ref = f"tex_{item.item_id}_label_basecolor"
            lines.append(
                f'    <material name="{mat_name}" specular="0.06" shininess="0.08" roughness="0.86">'
            )
            lines.append(f'      <layer texture="{tex_ref}" role="rgb"/>')
            lines.append('    </material>')
        elif mat_name == "mat_secondary":
            tex_ref = f"tex_{item.item_id}_secondary_basecolor"
            lines.append(
                f'    <material name="{mat_name}" specular="{item.specular:.2f}" shininess="{item.shininess:.2f}" roughness="{item.roughness:.2f}" metallic="{item.metallic:.2f}">'
            )
            lines.append(f'      <layer texture="{tex_ref}" role="rgb"/>')
            if nor_tex:
                lines.append(f'      <layer texture="{nor_tex}" role="normal"/>')
            if rgh_tex:
                lines.append(f'      <layer texture="{rgh_tex}" role="roughness"/>')
            lines.append('    </material>')
        else:
            tex_ref = f"tex_{item.item_id}_body_basecolor"
            lines.append(
                f'    <material name="{mat_name}" specular="{item.specular:.2f}" shininess="{item.shininess:.2f}" roughness="{item.roughness:.2f}" metallic="{item.metallic:.2f}">'
            )
            lines.append(f'      <layer texture="{tex_ref}" role="rgb"/>')
            if nor_tex:
                lines.append(f'      <layer texture="{nor_tex}" role="normal"/>')
            if rgh_tex:
                lines.append(f'      <layer texture="{rgh_tex}" role="roughness"/>')
            lines.append('    </material>')

    lines.extend([
        '  </asset>',
        '  <worldbody>',
        f'    <body name="{item.item_id}" pos="0 0 0" quat="1 0 0 0">',
    ])
    for mesh_name, _, mat_name in visual_parts:
        lines.append(f'      <geom name="{mesh_name}_geom" class="visual" type="mesh" mesh="{mesh_name}" material="{mat_name}"/>')

    for idx, col in enumerate(collision_geoms):
        if col["type"] == "box":
            sx, sy, sz = col["size"]
            lines.append(
                f'      <geom name="{item.item_id}_col_{idx}" class="collision" type="box" '
                f'size="{sx:.6f} {sy:.6f} {sz:.6f}" mass="{col["mass"]:.6f}" rgba="0.25 0.78 0.45 0.45"/>'
            )
        elif col["type"] == "cylinder":
            r, hh = col["size"]
            lines.append(
                f'      <geom name="{item.item_id}_col_{idx}" class="collision" type="cylinder" '
                f'size="{r:.6f} {hh:.6f}" mass="{col["mass"]:.6f}" rgba="0.25 0.78 0.45 0.45"/>'
            )
        else:
            lines.append(
                f'      <geom name="{item.item_id}_col_{idx}" class="collision" type="mesh" '
                f'mesh="{col["meshname"]}" mass="{col["mass"]:.6f}" rgba="0.25 0.78 0.45 0.45"/>'
            )

    # Front (+Z) semantic site for inspection/verification
    hz = float(size_xyz[2]) * 0.5
    lines.append(
        f'      <site name="{item.item_id}_front_label_site" type="box" '
        f'pos="0 0 {hz:.6f}" size="{size_xyz[0]*0.32:.6f} {size_xyz[1]*0.32:.6f} 0.001" '
        f'group="4" rgba="0.1 0.85 0.9 0.35"/>'
    )
    lines.extend([
        '    </body>',
        '  </worldbody>',
        '</mujoco>',
        '',
    ])
    (item_dir / "model.xml").write_text("\n".join(lines), encoding="utf-8")


def _load_usd_part_meshes(zip_path: Path) -> list[tuple[str, trimesh.Trimesh, np.ndarray | None, np.ndarray | None]]:
    with tempfile.TemporaryDirectory() as tmp:
        sub = Path(tmp)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(sub)
        root_usd = list(sub.glob("*/simready_usd/sm_*.usd"))[0]
        stage = Usd.Stage.Open(str(root_usd))
        parts: list[tuple[str, trimesh.Trimesh, np.ndarray | None, np.ndarray | None]] = []
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                xform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                pts = np.array([list(xform.Transform(p)) for p in mesh.GetPointsAttr().Get()], dtype=np.float64)
                fvc = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
                fvi = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)

                pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
                uv_coords = None
                uv_tri_idx = None
                has_st = bool(pv and pv.Get() is not None)
                interp = pv.GetInterpolation() if has_st else None
                if has_st:
                    uv_coords = np.array(pv.Get(), dtype=np.float64)
                    st_idx = np.array(pv.GetIndices(), dtype=np.int64) if pv.IsIndexed() else None

                tris = []
                uv_tris = []
                off = 0
                for c in fvc:
                    ids = fvi[off:off + c]
                    if has_st and interp == UsdGeom.Tokens.faceVarying:
                        uids = st_idx[off:off + c] if st_idx is not None else np.arange(off, off + c, dtype=np.int64)
                    else:
                        uids = ids
                    for k in range(1, c - 1):
                        tris.append([ids[0], ids[k], ids[k + 1]])
                        if has_st:
                            uv_tris.append([uids[0], uids[k], uids[k + 1]])
                    off += c
                if has_st and uv_tris:
                    uv_tri_idx = np.array(uv_tris, dtype=np.int64)
                parts.append((prim.GetName(), trimesh.Trimesh(vertices=pts, faces=np.array(tris), process=False), uv_coords, uv_tri_idx))
        return parts


def build_simready_item(item: ItemBuildSpec, *, style: str = "natural") -> dict:
    assert item.zip_name is not None
    zip_path = SIMREADY_DIR / item.zip_name
    item_dir = ITEMS_DIR / item.item_id
    mesh_dir = item_dir / "meshes"
    tex_dir = item_dir / "textures"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)

    raw_parts = _load_usd_part_meshes(zip_path)
    # Apply canonical rotation + scale, then center combined AABB at (0, 0, 0)
    rot_verts = [_apply_canonical_rotation(m.vertices, item.rotation_kind) * item.scale for _, m, _, _ in raw_parts]
    all_v = np.vstack(rot_verts)
    ctr = 0.5 * (all_v.min(axis=0) + all_v.max(axis=0))
    size_xyz = all_v.max(axis=0) - all_v.min(axis=0)

    parts = []
    for (pname, m, uv_c, uv_f), rv in zip(raw_parts, rot_verts):
        tm = trimesh.Trimesh(vertices=rv - ctr, faces=m.faces.copy(), process=False)
        parts.append((pname, tm, uv_c, uv_f))

    use_natural_alb = (style == "natural") or item.preserve_alb

    # Remove stale visual parts/textures when switching styles
    if style == "natural":
        for stale in (
            mesh_dir / "label_vis.obj",
            mesh_dir / "end_vis.obj",
            tex_dir / "label_basecolor.png",
            tex_dir / "secondary_basecolor.png",
        ):
            if stale.exists():
                stale.unlink()

    # Extract PBR normal, roughness & optional authentic albedo maps
    with tempfile.TemporaryDirectory() as tmp:
        sub = Path(tmp)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(sub)
        nor_name, rough_name, alb_name = _extract_pbr_maps(sub, tex_dir, "pbr", preserve_alb=use_natural_alb)
        if nor_name:
            os.replace(tex_dir / nor_name, tex_dir / "normal.png")
        if rough_name:
            os.replace(tex_dir / rough_name, tex_dir / "roughness.png")
        if alb_name:
            os.replace(tex_dir / alb_name, tex_dir / "body_basecolor.png")

    if not use_natural_alb or not (tex_dir / "body_basecolor.png").exists():
        _make_blank_texture(tex_dir / "body_basecolor.png", item.base_rgb, noise_sigma=2.2, seed=42)
    if style == "aruco":
        if item.secondary_rgb is not None:
            _make_blank_texture(tex_dir / "secondary_basecolor.png", item.secondary_rgb, noise_sigma=2.0, seed=77)
        _make_front_label_texture(tex_dir / "label_basecolor.png", item, aspect_xy=float(size_xyz[0] / size_xyz[1]))

    visual_parts: list[tuple[str, str, str]] = []
    collision_geoms: list[dict] = []

    hz = float(size_xyz[2]) * 0.5
    hx = float(size_xyz[0]) * 0.5
    hy = float(size_xyz[1]) * 0.5

    if style == "natural":
        # Full sticker-free natural appearance using authentic SimReady USD UVs & albedo maps
        for idx, (pname, tm, uv_coords, uv_tri_idx) in enumerate(parts):
            vname = "body_vis" if idx == 0 else f"part_{idx}_vis"
            vfile = f"{vname}.obj"
            if uv_coords is not None and uv_tri_idx is not None:
                _write_obj_face_uvs(
                    mesh_dir / vfile,
                    tm.vertices,
                    tm.faces,
                    uv_coords,
                    uv_tri_idx,
                    f"{item.item_id} {pname} natural skin",
                )
            else:
                bv, buv, bf = _mesh_subset_with_triplanar_uv(
                    tm.vertices, tm.faces, np.ones(len(tm.faces), dtype=bool), scale_m=0.10
                )
                _write_obj_with_uvs(mesh_dir / vfile, bv, buv, bf, f"{item.item_id} {pname} natural")
            visual_parts.append((vname, vfile, "mat_body"))

        # Preserve exact collision geometry per item_id (zero dynamics drift)
        if item.item_id == "protein_bar":
            col_v, col_f = _generate_symmetric_pillow_mesh(
                length_x=float(size_xyz[0]),
                width_y=float(size_xyz[1]),
                height_z=float(size_xyz[2]),
                nx=24,
                ny=16,
                wrinkle_amp=0.0,
                with_detail=False,
                flat_cap_ratio=0.65,
            )
            _write_obj_simple(mesh_dir / "col.obj", col_v, col_f, f"{item.item_id} symmetric collision")
            collision_geoms.append({"type": "mesh", "meshname": "col_mesh", "file": "col.obj", "mass": item.mass_kg})
        elif item.item_id in ("choco_tin", "pork_can", "boxed_drink"):
            body_tm = [tm for pn, tm, _, _ in parts if "body" in pn][0]
            cap_tm = [tm for pn, tm, _, _ in parts if "cap" in pn][0]
            _write_obj_simple(mesh_dir / "col_body.obj", body_tm.vertices, body_tm.faces, f"{item.item_id} body col")
            _write_obj_simple(mesh_dir / "col_cap.obj", cap_tm.vertices, cap_tm.faces, f"{item.item_id} cap col")
            collision_geoms.append({"type": "mesh", "meshname": "col_body_mesh", "file": "col_body.obj", "mass": item.mass_kg * 0.78})
            collision_geoms.append({"type": "mesh", "meshname": "col_cap_mesh", "file": "col_cap.obj", "mass": item.mass_kg * 0.22})
        elif item.item_id == "brownie_box":
            collision_geoms.append({"type": "box", "size": [hx, hy, hz], "mass": item.mass_kg})
        elif item.item_id == "tomato_can":
            r = 0.5 * float(0.5 * (size_xyz[0] + size_xyz[1]))
            collision_geoms.append({"type": "cylinder", "size": [r, hz], "mass": item.mass_kg})
        elif item.item_id == "banana":
            _, tm, _, _ = parts[0]
            cx = tm.triangles_center[:, 0]
            edges_x = np.linspace(-hx - 1e-4, hx + 1e-4, 4)
            col_verts = tm.vertices.copy()
            col_verts[:, 2] = np.clip(col_verts[:, 2], -0.92 * hz, 0.92 * hz)
            for s_idx in range(3):
                smask = (cx >= edges_x[s_idx]) & (cx <= edges_x[s_idx + 1])
                sfaces = tm.faces[smask]
                uniq, inv = np.unique(sfaces.reshape(-1), return_inverse=True)
                _write_obj_simple(mesh_dir / f"col_{s_idx}.obj", col_verts[uniq], inv.reshape(-1, 3), f"banana slice {s_idx}")
                collision_geoms.append({
                    "type": "mesh",
                    "meshname": f"col_mesh_{s_idx}",
                    "file": f"col_{s_idx}.obj",
                    "mass": item.mass_kg / 3.0,
                })
        else:
            _, tm, _, _ = parts[0]
            col_verts = tm.vertices.copy()
            col_verts[:, 2] = np.clip(col_verts[:, 2], -0.90 * hz, 0.90 * hz)
            _write_obj_simple(mesh_dir / "col.obj", col_verts, tm.faces, f"{item.item_id} irregular produce col")
            collision_geoms.append({"type": "mesh", "meshname": "col_mesh", "file": "col.obj", "mass": item.mass_kg})

        _write_item_model_xml(item_dir, item, size_xyz, visual_parts, collision_geoms)
        return {
            "item_id": item.item_id,
            "size_xyz": [round(float(x), 5) for x in size_xyz],
            "mass_kg": item.mass_kg,
        }

    if item.item_id == "protein_bar":
        _, tm, _, _ = parts[0]
        nz = tm.face_normals[:, 2]
        cz = tm.triangles_center[:, 2]
        cx = tm.triangles_center[:, 0]
        label_mask = (nz > 0.55) & (cz > 0.05 * hz) & (np.abs(cx) < 0.80 * hx)
        body_mask = ~label_mask

        bv, buv, bf = _mesh_subset_with_triplanar_uv(tm.vertices, tm.faces, body_mask, scale_m=0.10)
        lv, luv, lf = _mesh_subset_with_planar_uv(
            tm.vertices, tm.faces, label_mask,
            uv_bounds_xy=(-0.80 * hx, 0.80 * hx, -0.92 * hy, 0.92 * hy),
        )
        _write_obj_with_uvs(mesh_dir / "body_vis.obj", bv, buv, bf, f"{item.item_id} blank body")
        _write_obj_with_uvs(mesh_dir / "label_vis.obj", lv, luv, lf, f"{item.item_id} front label")
        visual_parts.extend([
            ("body_vis", "body_vis.obj", "mat_body"),
            ("label_vis", "label_vis.obj", "mat_label"),
        ])

        col_v, col_f = _generate_symmetric_pillow_mesh(
            length_x=float(size_xyz[0]),
            width_y=float(size_xyz[1]),
            height_z=float(size_xyz[2]),
            nx=24,
            ny=16,
            wrinkle_amp=0.0,
            with_detail=False,
            flat_cap_ratio=0.65,
        )
        _write_obj_simple(mesh_dir / "col.obj", col_v, col_f, f"{item.item_id} symmetric collision")
        collision_geoms.append({"type": "mesh", "meshname": "col_mesh", "file": "col.obj", "mass": item.mass_kg})

    elif item.item_id in ("choco_tin", "pork_can", "boxed_drink"):
        body_tm = [tm for pn, tm, _, _ in parts if "body" in pn][0]
        cap_tm = [tm for pn, tm, _, _ in parts if "cap" in pn][0]

        if item.item_id == "boxed_drink":
            # Full clean blank body + crisp flat top-face thin 0.3 mm slab sticker
            b_zmax = float(body_tm.vertices[:, 2].max())
            bv, buv, bf = _mesh_subset_with_triplanar_uv(body_tm.vertices, body_tm.faces, np.ones(len(body_tm.faces), dtype=bool), scale_m=0.10)
            cv, cuv, cf = _mesh_subset_with_triplanar_uv(cap_tm.vertices, cap_tm.faces, np.ones(len(cap_tm.faces), dtype=bool), scale_m=0.10)
            lx0, lx1 = -0.38 * hx, 0.28 * hx
            ly0, ly1 = -0.78 * hy, 0.78 * hy
            lz_top = b_zmax + 0.0004
            lz_bot = b_zmax + 0.0001
            lv = np.array([
                [lx0, ly0, lz_top], [lx1, ly0, lz_top], [lx1, ly1, lz_top], [lx0, ly1, lz_top],
                [lx0, ly0, lz_bot], [lx1, ly0, lz_bot], [lx1, ly1, lz_bot], [lx0, ly1, lz_bot],
            ], dtype=np.float64)
            luv = np.array([
                [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
                [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
            ], dtype=np.float64)
            lf = np.array([
                [0, 1, 2], [0, 2, 3],
                [4, 6, 5], [4, 7, 6],
                [0, 4, 5], [0, 5, 1],
                [1, 5, 6], [1, 6, 2],
                [2, 6, 7], [2, 7, 3],
                [3, 7, 4], [3, 4, 0],
            ], dtype=np.int64)
            lbl_aspect = (lx1 - lx0) / max(ly1 - ly0, 1e-6)
            _make_front_label_texture(tex_dir / "label_basecolor.png", item, aspect_xy=lbl_aspect)
        else:
            cap_nz = cap_tm.face_normals[:, 2]
            cap_cz = cap_tm.triangles_center[:, 2]
            cap_zmax = float(cap_tm.vertices[:, 2].max())
            label_mask = (cap_nz > 0.85) & (cap_cz > cap_zmax - 0.0018)
            cap_rest_mask = ~label_mask
            bv, buv, bf = _mesh_subset_with_triplanar_uv(body_tm.vertices, body_tm.faces, np.ones(len(body_tm.faces), dtype=bool), scale_m=0.10)
            cv, cuv, cf = _mesh_subset_with_triplanar_uv(cap_tm.vertices, cap_tm.faces, cap_rest_mask, scale_m=0.10)
            lv, luv, lf = _mesh_subset_with_planar_uv(
                cap_tm.vertices, cap_tm.faces, label_mask,
                uv_bounds_xy=(-0.92 * hx, 0.92 * hx, -0.92 * hy, 0.92 * hy),
            )

        _write_obj_with_uvs(mesh_dir / "body_vis.obj", bv, buv, bf, f"{item.item_id} blank body")
        _write_obj_with_uvs(mesh_dir / "cap_vis.obj", cv, cuv, cf, f"{item.item_id} blank cap")
        _write_obj_with_uvs(mesh_dir / "label_vis.obj", lv, luv, lf, f"{item.item_id} front label")
        visual_parts.extend([
            ("body_vis", "body_vis.obj", "mat_body"),
            ("cap_vis", "cap_vis.obj", "mat_secondary"),
            ("label_vis", "label_vis.obj", "mat_label"),
        ])

        _write_obj_simple(mesh_dir / "col_body.obj", body_tm.vertices, body_tm.faces, f"{item.item_id} body col")
        _write_obj_simple(mesh_dir / "col_cap.obj", cap_tm.vertices, cap_tm.faces, f"{item.item_id} cap col")
        collision_geoms.append({"type": "mesh", "meshname": "col_body_mesh", "file": "col_body.obj", "mass": item.mass_kg * 0.78})
        collision_geoms.append({"type": "mesh", "meshname": "col_cap_mesh", "file": "col_cap.obj", "mass": item.mass_kg * 0.22})

    elif item.item_id == "brownie_box":
        _, tm, _, _ = parts[0]
        nz = tm.face_normals[:, 2]
        cz = tm.triangles_center[:, 2]
        zmax = float(tm.vertices[:, 2].max())
        label_mask = (nz > 0.85) & (cz > zmax - 0.0025)
        body_mask = ~label_mask

        bv, buv, bf = _mesh_subset_with_triplanar_uv(tm.vertices, tm.faces, body_mask, scale_m=0.10)
        lv, luv, lf = _mesh_subset_with_planar_uv(
            tm.vertices, tm.faces, label_mask,
            uv_bounds_xy=(-0.94 * hx, 0.94 * hx, -0.94 * hy, 0.94 * hy),
        )
        _write_obj_with_uvs(mesh_dir / "body_vis.obj", bv, buv, bf, f"{item.item_id} blank body")
        _write_obj_with_uvs(mesh_dir / "label_vis.obj", lv, luv, lf, f"{item.item_id} front label")
        visual_parts.extend([
            ("body_vis", "body_vis.obj", "mat_body"),
            ("label_vis", "label_vis.obj", "mat_label"),
        ])
        collision_geoms.append({"type": "box", "size": [hx, hy, hz], "mass": item.mass_kg})

    elif item.item_id == "tomato_can":
        _, tm, _, _ = parts[0]
        nz = tm.face_normals[:, 2]
        cz = tm.triangles_center[:, 2]
        label_mask = (nz > 0.75) & (cz > hz - 0.006)
        end_mask = (~label_mask) & ((cz > hz - 0.006) | (cz < -hz + 0.006) | (np.abs(nz) > 0.55))
        body_mask = (~label_mask) & (~end_mask)

        bv, buv, bf = _mesh_subset_with_triplanar_uv(tm.vertices, tm.faces, body_mask, scale_m=0.10)
        ev, euv, ef = _mesh_subset_with_triplanar_uv(tm.vertices, tm.faces, end_mask, scale_m=0.10)
        lv, luv, lf = _mesh_subset_with_planar_uv(
            tm.vertices, tm.faces, label_mask,
            uv_bounds_xy=(-0.95 * hx, 0.95 * hx, -0.95 * hy, 0.95 * hy),
        )
        _write_obj_with_uvs(mesh_dir / "body_vis.obj", bv, buv, bf, f"{item.item_id} blank cylinder body")
        _write_obj_with_uvs(mesh_dir / "end_vis.obj", ev, euv, ef, f"{item.item_id} blank metal ends")
        _write_obj_with_uvs(mesh_dir / "label_vis.obj", lv, luv, lf, f"{item.item_id} front top label")
        visual_parts.extend([
            ("body_vis", "body_vis.obj", "mat_body"),
            ("end_vis", "end_vis.obj", "mat_secondary"),
            ("label_vis", "label_vis.obj", "mat_label"),
        ])
        r = 0.5 * float(0.5 * (size_xyz[0] + size_xyz[1]))
        collision_geoms.append({"type": "cylinder", "size": [r, hz], "mass": item.mass_kg})

    else:
        # Irregular produce (banana, mango, onion, potato): preserve FULL authentic USD skin + clean draped sticker patch
        _, tm, uv_coords, uv_tri_idx = parts[0]
        if item.item_id == "banana":
            mid_v = tm.vertices[np.abs(tm.vertices[:, 0]) < 0.015]
            x_lbl_c = 0.0
            y_lbl_c = float(np.median(mid_v[:, 1]))
            half_lbl = 0.0135
        elif item.item_id == "onion":
            x_lbl_c = 0.011
            y_lbl_c = 0.0
            half_lbl = 0.0135
        else:
            x_lbl_c = 0.0
            y_lbl_c = 0.0
            half_lbl = 0.0155

        all_mask = np.ones(len(tm.faces), dtype=bool)
        if uv_coords is not None and uv_tri_idx is not None:
            _write_obj_face_uvs(
                mesh_dir / "body_vis.obj",
                tm.vertices,
                tm.faces[all_mask],
                uv_coords,
                uv_tri_idx[all_mask],
                f"{item.item_id} natural skin",
            )
        else:
            bv, buv, bf = _mesh_subset_with_triplanar_uv(tm.vertices, tm.faces, all_mask, scale_m=0.10)
            _write_obj_with_uvs(mesh_dir / "body_vis.obj", bv, buv, bf, f"{item.item_id} blank body")

        # Build a clean 9x9 rectangular sticker patch smoothly draped 0.9 mm above top triangles in footprint
        nz = tm.face_normals[:, 2]
        top_faces = tm.faces[nz > 0.05]
        tris_xy = tm.vertices[top_faces]  # (T, 3, 3)
        n_grid = 9
        xs = np.linspace(x_lbl_c - half_lbl, x_lbl_c + half_lbl, n_grid)
        ys = np.linspace(y_lbl_c - half_lbl, y_lbl_c + half_lbl, n_grid)
        lv_list: list[list[float]] = []
        luv_list: list[list[float]] = []
        # Precompute 2D barycentric helper for vertical ray z(x, y) on upper skin
        v0 = tris_xy[:, 0, :]
        v1 = tris_xy[:, 1, :]
        v2 = tris_xy[:, 2, :]
        denom = (v1[:, 1] - v2[:, 1]) * (v0[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (v0[:, 1] - v2[:, 1])
        valid_tri = np.abs(denom) > 1e-12
        for iy, yq in enumerate(ys):
            for ix, xq in enumerate(xs):
                w0 = ((v1[:, 1] - v2[:, 1]) * (xq - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (yq - v2[:, 1])) / np.where(valid_tri, denom, 1.0)
                w1 = ((v2[:, 1] - v0[:, 1]) * (xq - v2[:, 0]) + (v0[:, 0] - v2[:, 0]) * (yq - v2[:, 1])) / np.where(valid_tri, denom, 1.0)
                w2 = 1.0 - w0 - w1
                hit = valid_tri & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if np.any(hit):
                    z_hits = w0[hit] * v0[hit, 2] + w1[hit] * v1[hit, 2] + w2[hit] * v2[hit, 2]
                    zq = float(np.max(z_hits)) + 0.0011
                else:
                    # Nearest top vertex fallback
                    top_v = tm.vertices[tm.vertices[:, 2] > 0.0]
                    d2 = (top_v[:, 0] - xq) ** 2 + (top_v[:, 1] - yq) ** 2
                    zq = float(top_v[int(np.argmin(d2)), 2]) + 0.0011
                lv_list.append([float(xq), float(yq), zq])
                luv_list.append([ix / (n_grid - 1), iy / (n_grid - 1)])

        lf_list: list[list[int]] = []
        for iy in range(n_grid - 1):
            for ix in range(n_grid - 1):
                a = iy * n_grid + ix
                b = a + 1
                c = a + n_grid
                d = c + 1
                lf_list.append([a, b, d])
                lf_list.append([a, d, c])
        lv = np.asarray(lv_list, dtype=np.float64)
        luv = np.asarray(luv_list, dtype=np.float64)
        lf = np.asarray(lf_list, dtype=np.int64)
        _write_obj_with_uvs(mesh_dir / "label_vis.obj", lv, luv, lf, f"{item.item_id} front sticker")
        visual_parts.extend([
            ("body_vis", "body_vis.obj", "mat_body"),
            ("label_vis", "label_vis.obj", "mat_label"),
        ])

        # Dual-side stable collision model preserving irregular 3D shape
        if item.item_id == "banana":
            cx = tm.triangles_center[:, 0]
            edges_x = np.linspace(-hx - 1e-4, hx + 1e-4, 4)
            col_verts = tm.vertices.copy()
            col_verts[:, 2] = np.clip(col_verts[:, 2], -0.92 * hz, 0.92 * hz)
            for s_idx in range(3):
                smask = (cx >= edges_x[s_idx]) & (cx <= edges_x[s_idx + 1])
                sfaces = tm.faces[smask]
                uniq, inv = np.unique(sfaces.reshape(-1), return_inverse=True)
                _write_obj_simple(mesh_dir / f"col_{s_idx}.obj", col_verts[uniq], inv.reshape(-1, 3), f"banana slice {s_idx}")
                collision_geoms.append({
                    "type": "mesh",
                    "meshname": f"col_mesh_{s_idx}",
                    "file": f"col_{s_idx}.obj",
                    "mass": item.mass_kg / 3.0,
                })
        else:
            col_verts = tm.vertices.copy()
            col_verts[:, 2] = np.clip(col_verts[:, 2], -0.90 * hz, 0.90 * hz)
            _write_obj_simple(mesh_dir / "col.obj", col_verts, tm.faces, f"{item.item_id} irregular produce col")
            collision_geoms.append({"type": "mesh", "meshname": "col_mesh", "file": "col.obj", "mass": item.mass_kg})

    _write_item_model_xml(item_dir, item, size_xyz, visual_parts, collision_geoms)
    return {
        "item_id": item.item_id,
        "size_xyz": [round(float(x), 5) for x in size_xyz],
        "mass_kg": item.mass_kg,
    }


def build_cookie_item(item: ItemBuildSpec, *, style: str = "natural") -> dict:
    item_dir = ITEMS_DIR / item.item_id
    mesh_dir = item_dir / "meshes"
    tex_dir = item_dir / "textures"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)

    size_xyz = np.array([0.086, 0.066, 0.028], dtype=np.float64)
    hx, hy, hz = size_xyz * 0.5

    vis_v, vis_f = _generate_symmetric_pillow_mesh(
        length_x=float(size_xyz[0]),
        width_y=float(size_xyz[1]),
        height_z=float(size_xyz[2]),
        nx=48,
        ny=32,
        wrinkle_amp=0.0007,
        with_detail=True,
        flat_cap_ratio=0.55,
    )
    tm = trimesh.Trimesh(vertices=vis_v, faces=vis_f, process=False)
    nz = tm.face_normals[:, 2]
    cz = tm.triangles_center[:, 2]
    cx = tm.triangles_center[:, 0]
    if style == "natural":
        # Wrap full top face with sticker-free cookie foil artwork + underside foil
        label_mask = (nz > 0.35) & (cz > 0.0)
        uv_bounds = (-hx, hx, -hy, hy)
    else:
        label_mask = (nz > 0.55) & (cz > 0.15 * hz) & (np.abs(cx) < 0.78 * hx)
        uv_bounds = (-0.78 * hx, 0.78 * hx, -0.92 * hy, 0.92 * hy)
    body_mask = ~label_mask

    bv, buv, bf = _mesh_subset_with_triplanar_uv(tm.vertices, tm.faces, body_mask, scale_m=0.09)
    lv, luv, lf = _mesh_subset_with_planar_uv(
        tm.vertices, tm.faces, label_mask,
        uv_bounds_xy=uv_bounds,
    )
    _write_obj_with_uvs(mesh_dir / "body_vis.obj", bv, buv, bf, f"{item.item_id} blank wrapper")
    _write_obj_with_uvs(mesh_dir / "label_vis.obj", lv, luv, lf, f"{item.item_id} front label")

    col_v, col_f = _generate_symmetric_pillow_mesh(
        length_x=float(size_xyz[0]),
        width_y=float(size_xyz[1]),
        height_z=float(size_xyz[2]),
        nx=24,
        ny=16,
        wrinkle_amp=0.0,
        with_detail=False,
        flat_cap_ratio=0.60,
    )
    _write_obj_simple(mesh_dir / "col.obj", col_v, col_f, f"{item.item_id} symmetric collision")

    # Copy foil normal & roughness if present
    for fn, dst in [("foil_normal.png", "normal.png"), ("foil_roughness.png", "roughness.png")]:
        src = REAL_ASSETS_DIR / "wrapper" / fn
        if src.exists():
            Image.open(src).resize((512, 512), Image.Resampling.BILINEAR).save(tex_dir / dst, optimize=True)

    _make_blank_texture(tex_dir / "body_basecolor.png", item.base_rgb, noise_sigma=2.5, stripe_crimp=True, seed=19)
    if style == "natural":
        wrap_name = "wrapper_orange_basecolor.png" if "orange" in item.item_id else "wrapper_brown_basecolor.png"
        wrap_src = REAL_ASSETS_DIR / "wrapper" / wrap_name
        if wrap_src.exists():
            Image.open(wrap_src).convert("RGB").resize((1024, 512), Image.Resampling.BILINEAR).save(
                tex_dir / "label_basecolor.png", optimize=True
            )
        else:
            _make_blank_texture(tex_dir / "label_basecolor.png", item.base_rgb, noise_sigma=2.5, stripe_crimp=True, seed=23)
    else:
        _make_front_label_texture(tex_dir / "label_basecolor.png", item, aspect_xy=float(size_xyz[0] / size_xyz[1]))

    visual_parts = [
        ("body_vis", "body_vis.obj", "mat_body"),
        ("label_vis", "label_vis.obj", "mat_label"),
    ]
    collision_geoms = [{"type": "mesh", "meshname": "col_mesh", "file": "col.obj", "mass": item.mass_kg}]
    _write_item_model_xml(item_dir, item, size_xyz, visual_parts, collision_geoms)
    return {
        "item_id": item.item_id,
        "size_xyz": [round(float(x), 5) for x in size_xyz],
        "mass_kg": item.mass_kg,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build MuJoCo item assets.")
    parser.add_argument(
        "--style",
        choices=("natural", "aruco"),
        default="natural",
        help="natural: sticker-free SimReady/wrapper textures; aruco: synthetic QR stickers",
    )
    args = parser.parse_args()
    ITEMS_DIR.mkdir(parents=True, exist_ok=True)
    for item in ITEM_SPECS:
        if item.zip_name is not None:
            info = build_simready_item(item, style=args.style)
        else:
            info = build_cookie_item(item, style=args.style)
        print(f"[OK:{args.style}] {info['item_id']:15s} size={info['size_xyz']} mass={info['mass_kg']} kg -> assets/items/{item.item_id}/model.xml")


if __name__ == "__main__":
    main()
