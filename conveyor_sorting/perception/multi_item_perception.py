"""Asset-free, sticker-free SAM 3 perception for multi-item conveyor sorting.

Strictly unprivileged:
- Never reads item model XMLs, meshes, textures, or ``items.*.size_xyz_m``.
- Uses Jetson Thor SAM 3 Promptable Concept Segmentation (PCS) via
  ``SAM3RemoteClient`` instead of QR/ArUco stickers or background-color slicing.
- Maps winning SAM 3 binary instance masks to 3D world pose and principal grasp
  orientation using ``@[plugin:robotics]`` ``ray_plane_contour_pose``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from conveyor_sorting.perception.graspgen_client import (
    GraspGenRemoteClient,
    LiteGripGraspCandidate,
    backproject_masked_points,
    convert_graspgen_to_litegrip,
)
from conveyor_sorting.perception.rgb import camera_intrinsics, camera_world_pose_opencv
from conveyor_sorting.robotics_plugin import add_skill_scripts
from conveyor_sorting.perception.sam3_client import DEFAULT_SAM3_SERVER_URL, SAM3Detection, SAM3RemoteClient

add_skill_scripts("rgb-object-localization", "rgb_localization.py")
from rgb_localization import ray_plane_contour_pose  # noqa: E402

UNKNOWN_CONCEPT = "__unknown__"
BACK_CONCEPT = "__back__"

_DEFAULT_STAGE1_PROMPTS: tuple[str, ...] = (
    "food package",
    "box",
    "can",
    "fruit",
    "vegetable",
    "snack bar",
    "pouch",
    "small dark object",
)

_DEFAULT_UNKNOWN_PROMPTS: tuple[str, ...] = (
    "food package",
    "box",
    "can",
    "pouch",
)


def _humanize_label_id(label_id: str) -> str:
    tokens = [t.lower() for t in label_id.replace("_", "-").split("-") if t and t.upper() != "LBL"]
    return " ".join(tokens) if tokens else label_id


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(a | b))
    return float(inter / max(1, union))


@dataclass
class DetectedItem:
    x_m: float
    y_m: float
    z_m: float
    yaw_rad: float
    area_px: float
    u_px: float
    v_px: float
    span_x_m: float
    span_y_m: float
    span_major_m: float
    span_minor_m: float
    aspect_ratio: float
    is_tall_cylinder: bool
    label_present: bool
    label_id: str | None
    label_score: float
    failure_reason: str
    patch_rgb: np.ndarray
    mask_bool: np.ndarray | None = None
    grasp_candidates: tuple[LiteGripGraspCandidate, ...] = ()
    grasp_source: str = "contour"
    graspgen_wall_ms: float = 0.0


class SAM3ConceptMatcher:
    """Two-stage open-vocabulary SAM 3 matcher backed by Jetson Thor inference server.

    - Stage 1 (Belt Segmentation): localizes all physical foreground objects on the
      conveyor using generic ``stage1_prompts`` across aspect-preserving belt crops.
    - Stage 2 (Zoomed Crop Front-vs-Back Classification): crops a tight 1:1 square
      around each localized object and queries strictly front-face ``visual_prompts``
      head-to-head against positive-evidence ``back_prompts`` so upside-down packages
      return ``label_present=False`` (triggering a 180-deg flip) while front-up
      packages sort directly.

    Only reads semantic label names, categories, and visual prompt strings from
    ``cfg_data`` — never accesses asset files or object dimensions.
    Maintains ``self.templates`` dynamically so tests removing a ``label_id``
    from ``matcher.templates`` remove that concept from SAM 3 queries cleanly.
    """

    def __init__(
        self,
        cfg_data: Mapping[str, Any],
        *,
        server_url: str | None = None,
        client: SAM3RemoteClient | None = None,
        score_threshold: float = 0.28,
        unknown_threshold: float = 0.20,
        stage1_threshold: float = 0.18,
        stage2_query_threshold: float = 0.12,
    ) -> None:
        l2c = cfg_data.get("label_to_category", {})
        if not l2c:
            raise ValueError("cfg_data must provide non-empty 'label_to_category'")

        vis_prompts = cfg_data.get("visual_prompts", {})
        self.templates: list[dict[str, Any]] = []
        for lbl_id, category in sorted(l2c.items()):
            raw_plist = vis_prompts.get(lbl_id)
            if raw_plist:
                prompts = [str(p).strip() for p in raw_plist if str(p).strip()]
            else:
                prompts = [_humanize_label_id(str(lbl_id)), str(category).replace("_", " ")]
            self.templates.append(
                {
                    "label_id": str(lbl_id),
                    "category": str(category),
                    "prompts": prompts,
                }
            )

        raw_unk = cfg_data.get("unknown_prompts")
        self.unknown_prompts: list[str] = (
            [str(p).strip() for p in raw_unk if str(p).strip()]
            if raw_unk
            else list(_DEFAULT_UNKNOWN_PROMPTS)
        )
        raw_s1 = cfg_data.get("stage1_prompts")
        self.stage1_prompts: list[str] = (
            [str(p).strip() for p in raw_s1 if str(p).strip()]
            if raw_s1
            else list(_DEFAULT_STAGE1_PROMPTS)
        )
        raw_back = cfg_data.get("back_prompts")
        self.back_prompts: list[str] = (
            [str(p).strip() for p in raw_back if str(p).strip()] if raw_back else []
        )
        self.score_threshold = float(score_threshold)
        self.unknown_threshold = float(unknown_threshold)
        self.stage1_threshold = float(stage1_threshold)
        self.stage2_query_threshold = float(stage2_query_threshold)
        self.client = (
            client
            if client is not None
            else SAM3RemoteClient(
                server_url or DEFAULT_SAM3_SERVER_URL,
                encode_fmt="png",
            )
        )

    def active_concept_prompts(
        self,
        include_unknown: bool = True,
        include_back: bool = False,
    ) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for tmpl in self.templates:
            lbl = str(tmpl["label_id"])
            plist = [str(p).strip() for p in tmpl.get("prompts", []) if str(p).strip()]
            if plist:
                out[lbl] = plist
        if include_unknown and self.unknown_prompts:
            out[UNKNOWN_CONCEPT] = list(self.unknown_prompts)
        if include_back and self.back_prompts:
            out[BACK_CONCEPT] = list(self.back_prompts)
        return out

    def segment_belt_objects(
        self,
        rgb: np.ndarray,
        *,
        crop_xyxy: Sequence[int] | None = None,
        min_area_px: int = 240,
    ) -> list[SAM3Detection]:
        """Stage 1: segments all foreground candidate objects on the belt."""
        if not self.stage1_prompts:
            return []
        resp = self.client.segment(
            rgb,
            prompts=self.stage1_prompts,
            score_threshold=self.stage1_threshold,
            deduplicate_iou=0.0,
            min_area_px=int(min_area_px),
            max_area_frac=0.65,
            crop_xyxy=crop_xyxy,
            return_masks=True,
        )
        return list(resp.detections)

    def classify_item_crop(
        self,
        rgb: np.ndarray,
        obj_mask: np.ndarray,
        *,
        min_area_px: int = 200,
    ) -> tuple[bool, str | None, float, str]:
        """Stage 2: classifies front-vs-back orientation and label on a 1:1 zoomed item crop.

        Returns ``(label_present, label_id, score, failure_reason)``.
        """
        c_prompts = self.active_concept_prompts(include_unknown=False, include_back=True)
        has_front_concepts = any(k != BACK_CONCEPT for k in c_prompts)
        if not has_front_concepts:
            return False, None, 0.0, "label_unrecognized"

        h, w = rgb.shape[:2]
        ys, xs = np.where(obj_mask)
        if xs.size == 0:
            return False, None, 0.0, "label_unrecognized"

        bx0, bx1 = int(xs.min()), int(xs.max())
        by0, by1 = int(ys.min()), int(ys.max())
        obj_box = (float(bx0), float(by0), float(bx1 + 1), float(by1 + 1))

        bw = bx1 - bx0 + 1
        bh = by1 - by0 + 1
        side = min(max(w, h), max(120, int(round(max(bw, bh) * 1.55))))
        cx = (bx0 + bx1) // 2
        cy = (by0 + by1) // 2
        x0 = max(0, cx - side // 2)
        y0 = max(0, cy - side // 2)
        x1 = min(w, x0 + side)
        y1 = min(h, y0 + side)
        if x1 - x0 < side:
            x0 = max(0, x1 - side)
        if y1 - y0 < side:
            y0 = max(0, y1 - side)

        crop_rgb = rgb[y0:y1, x0:x1]
        resp = self.client.segment(
            crop_rgb,
            concept_prompts=c_prompts,
            score_threshold=self.stage2_query_threshold,
            deduplicate_iou=0.0,
            min_area_px=int(min_area_px),
            max_area_frac=0.92,
            crop_xyxy=None,
            return_masks=False,
        )

        best_front: SAM3Detection | None = None
        best_back: SAM3Detection | None = None
        for det in resp.detections:
            dx0, dy0, dx1, dy1 = det.box_xyxy
            det_box_full = (dx0 + x0, dy0 + y0, dx1 + x0, dy1 + y0)
            # Reject neighboring objects peeking into the edge of the zoomed crop
            if (
                det_box_full[2] > det_box_full[0]
                and det_box_full[3] > det_box_full[1]
                and _box_intersection_over_min(det_box_full, obj_box) < 0.35
            ):
                continue
            if det.concept == BACK_CONCEPT:
                if best_back is None or det.score > best_back.score:
                    best_back = det
            else:
                if best_front is None or det.score > best_front.score:
                    best_front = det

        f_sc = float(best_front.score) if best_front is not None else 0.0
        b_sc = float(best_back.score) if best_back is not None else 0.0
        if best_front is not None and f_sc >= self.score_threshold and f_sc > b_sc:
            return True, str(best_front.concept), f_sc, "ok"
        if best_back is not None and b_sc >= self.score_threshold:
            return False, None, b_sc, "back_side_up"
        return False, None, max(f_sc, b_sc), "label_unrecognized"

    def segment_belt(
        self,
        rgb: np.ndarray,
        *,
        crop_xyxy: Sequence[int] | None = None,
        min_area_px: int = 120,
    ) -> list[SAM3Detection]:
        """Legacy single-stage helper retained for external callers."""
        c_prompts = self.active_concept_prompts(include_unknown=True)
        if not c_prompts:
            return []
        thresh = min(self.score_threshold, self.unknown_threshold)
        resp = self.client.segment(
            rgb,
            concept_prompts=c_prompts,
            score_threshold=thresh,
            deduplicate_iou=0.0,
            min_area_px=int(min_area_px),
            max_area_frac=0.65,
            crop_xyxy=crop_xyxy,
            return_masks=True,
        )
        return list(resp.detections)


# Backwards-compatible alias expected by controller & verification scripts
LabelTemplateMatcher = SAM3ConceptMatcher


def _ray_pixel_to_plane(
    u: float,
    v: float,
    k_mat: np.ndarray,
    t_world_cam: np.ndarray,
    z_plane: float,
) -> tuple[float, float]:
    ray_c = np.array(
        [(u - k_mat[0, 2]) / k_mat[0, 0], (v - k_mat[1, 2]) / k_mat[1, 1], 1.0],
        dtype=np.float64,
    )
    ray_w = t_world_cam[:3, :3] @ ray_c
    p_wc = t_world_cam[:3, 3]
    denom = float(ray_w[2])
    s = (z_plane - float(p_wc[2])) / (denom if abs(denom) > 1e-6 else -1.0)
    return float(p_wc[0] + s * ray_w[0]), float(p_wc[1] + s * ray_w[1])


def _pad_crop_aspect(
    x0: int, y0: int, x1: int, y1: int, w: int, h: int, target_ratio: float = 1.48
) -> list[int]:
    cw = max(16, x1 - x0)
    ch = max(16, y1 - y0)
    if cw / ch > target_ratio:
        desired_h = min(h, int(round(cw / target_ratio)))
        ym = (y0 + y1) // 2
        y0 = max(0, ym - desired_h // 2)
        y1 = min(h, y0 + desired_h)
        if y1 - y0 < desired_h:
            y0 = max(0, y1 - desired_h)
    elif ch / cw > target_ratio:
        desired_w = min(w, int(round(ch * target_ratio)))
        xm = (x0 + x1) // 2
        x0 = max(0, xm - desired_w // 2)
        x1 = min(w, x0 + desired_w)
        if x1 - x0 < desired_w:
            x0 = max(0, x1 - desired_w)
    return [int(x0), int(y0), int(x1), int(y1)]


def _compute_belt_roi_and_crops(
    w: int,
    h: int,
    k_mat: np.ndarray,
    t_world_cam: np.ndarray,
    belt_x_range: tuple[float, float],
    belt_y_range: tuple[float, float],
    belt_top_z: float,
) -> tuple[np.ndarray, list[list[int]]]:
    """Computes binary conveyor surface mask and 1 or 2 aspect-preserving crop windows."""
    us = np.arange(w, dtype=np.float64)
    vs = np.arange(h, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    rays_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    r_wc = t_world_cam[:3, :3]
    p_wc = t_world_cam[:3, 3]
    rays_w = rays_c @ r_wc.T
    denom = rays_w[..., 2]
    valid = np.abs(denom) > 1e-4

    # Union plane intersections at belt_z and +4 cm so slightly tall objects stay inside ROI
    belt_roi = np.zeros((h, w), dtype=bool)
    for z_pl in (belt_top_z, belt_top_z + 0.040):
        s = np.where(valid, (z_pl - p_wc[2]) / np.where(valid, denom, 1.0), -1.0)
        xw = p_wc[0] + s * rays_w[..., 0]
        yw = p_wc[1] + s * rays_w[..., 1]
        belt_roi |= (
            (s > 0.0)
            & (xw >= belt_x_range[0])
            & (xw <= belt_x_range[1])
            & (yw >= belt_y_range[0])
            & (yw <= belt_y_range[1])
        )

    ys, xs = np.where(belt_roi)
    if xs.size < 100:
        return belt_roi, []

    x0 = max(0, int(xs.min()) - 40)
    x1 = min(w, int(xs.max()) + 40)
    y0 = max(0, int(ys.min()) - 40)
    y1 = min(h, int(ys.max()) + 40)

    # Split wide belts (> 64% of frame width) into two overlapping ~1.48:1 crops so small
    # items keep crisp ViT patch resolution while covering the full conveyor length.
    if (x1 - x0) > int(0.64 * w):
        x_mid = (x0 + x1) // 2
        overlap = max(80, int(0.11 * (x1 - x0)))
        left_x1 = min(w, x_mid + overlap)
        right_x0 = max(0, x_mid - overlap)
        return belt_roi, [
            _pad_crop_aspect(x0, y0, left_x1, y1, w, h),
            _pad_crop_aspect(right_x0, y0, x1, y1, w, h),
        ]

    return belt_roi, [_pad_crop_aspect(x0, y0, x1, y1, w, h)]


def _extract_oriented_patch(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    u_center: float,
    v_center: float,
    yaw_rad: float,
    span_major_px: float,
    span_minor_px: float,
) -> np.ndarray:
    pad = 12
    w_box = max(64, int(round(span_major_px + pad)))
    h_box = max(64, int(round(span_minor_px + pad)))
    angle_deg = -float(np.rad2deg(yaw_rad))
    m_rot = cv2.getRotationMatrix2D((u_center, v_center), angle_deg, 1.0)
    m_rot[0, 2] += 0.5 * w_box - u_center
    m_rot[1, 2] += 0.5 * h_box - v_center
    return cv2.warpAffine(rgb, m_rot, (w_box, h_box), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _box_intersection_over_min(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / min(aa, ab))


def _filter_and_deduplicate_stage1(
    raw_dets: Sequence[SAM3Detection],
    belt_roi: np.ndarray,
    robot_mask: np.ndarray | None,
    *,
    min_area_px: float,
    stage1_threshold: float,
) -> list[tuple[SAM3Detection, np.ndarray]]:
    """Filters out non-belt/robot masks and deduplicates overlapping Stage 1 detections."""
    candidates: list[tuple[SAM3Detection, np.ndarray]] = []
    for det in raw_dets:
        if det.mask is None or det.score < stage1_threshold:
            continue
        m = det.mask & belt_roi
        if robot_mask is not None:
            m = m & (~robot_mask)
        area = int(np.count_nonzero(m))
        if area < int(min_area_px):
            continue
        # Ensure bulk of SAM 3 mask lies on the belt (rejects bin boxes)
        raw_area = max(1, int(np.count_nonzero(det.mask)))
        if area < 0.45 * raw_area:
            continue
        candidates.append((det, m))

    # Prefer full outer package masks over smaller sub-part detections across overlapping tiles
    candidates.sort(
        key=lambda pair: (
            pair[0].score * (0.70 + 0.30 * min(1.0, float(np.count_nonzero(pair[1])) / 2500.0))
        ),
        reverse=True,
    )
    kept: list[tuple[SAM3Detection, np.ndarray]] = []
    for det, m in candidates:
        if any(
            _mask_iou(m, prev_m) >= 0.30
            or _box_intersection_over_min(det.box_xyxy, prev_d.box_xyxy) >= 0.60
            for prev_d, prev_m in kept
        ):
            continue
        kept.append((det, m))
    return kept


def detect_items_on_belt(
    rgb: np.ndarray,
    k_mat: np.ndarray,
    t_world_cam: np.ndarray,
    belt_x_range: tuple[float, float],
    belt_y_range: tuple[float, float],
    belt_top_z: float,
    matcher: LabelTemplateMatcher,
    robot_mask: np.ndarray | None = None,
    min_area_px: float = 600.0,
    classify: bool = True,
    max_classify: int | None = None,
    classify_near_xy: tuple[float, float] | None = None,
    skip_classify_fn: Callable[[float, float], bool] | None = None,
    depth_m: np.ndarray | None = None,
    graspgen_client: GraspGenRemoteClient | None = None,
    graspgen_max_tilt_deg: float = 35.0,
    graspgen_min_confidence: float = 0.20,
) -> list[DetectedItem]:
    """Detects and classifies objects on the belt via two-stage Thor SAM 3 without QR/asset cheating."""
    h, w = rgb.shape[:2]
    belt_roi, crops = _compute_belt_roi_and_crops(
        w, h, k_mat, t_world_cam, belt_x_range, belt_y_range, belt_top_z
    )
    if not np.any(belt_roi):
        return []

    # Stage 1: Segment all physical objects on the conveyor belt
    raw_dets: list[SAM3Detection] = []
    min_req = max(180, int(0.4 * min_area_px))
    for crop_xyxy in (crops or [None]):
        raw_dets.extend(
            matcher.segment_belt_objects(
                rgb,
                crop_xyxy=crop_xyxy,
                min_area_px=min_req,
            )
        )
    resolved = _filter_and_deduplicate_stage1(
        raw_dets,
        belt_roi,
        robot_mask,
        min_area_px=min_area_px,
        stage1_threshold=matcher.stage1_threshold,
    )

    stage1_items: list[tuple[dict[str, Any], np.ndarray, SAM3Detection]] = []
    for _det, mask_bool in resolved:
        mask_u8 = (mask_bool.astype(np.uint8)) * 255
        area_px = float(np.count_nonzero(mask_u8))
        pose = ray_plane_contour_pose(
            mask_u8,
            k_mat,
            t_world_cam,
            z_plane_m=belt_top_z + 0.014,
            min_area_px=min_area_px,
        )
        if pose is None:
            continue

        ys, xs = np.where(mask_bool)
        u_c = float(xs.mean())
        v_c = float(ys.mean())

        rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        rw, rh = float(rect[1][0]), float(rect[1][1])
        span_major_px = max(rw, rh)
        span_minor_px = max(1.0, min(rw, rh))

        x_m = float(pose["x_m"])
        y_m = float(pose["y_m"])
        yaw_rad = float(pose["yaw_rad"])
        span_major = float(pose["length_m"])
        span_minor = float(pose["width_m"])
        aspect = float(pose["aspect"])
        anisotropy = float(pose["anisotropy"])

        # Shift grasp point inside mask for curved/concave produce (e.g., banana)
        if anisotropy > 2.2:
            dt = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
            v_dt, u_dt = np.unravel_index(int(np.argmax(dt)), dt.shape)
            if float(dt[v_dt, u_dt]) > 3.0 and mask_u8[int(round(v_c)), int(round(u_c))] == 0:
                u_c, v_c = float(u_dt), float(v_dt)
                x_m, y_m = _ray_pixel_to_plane(u_c, v_c, k_mat, t_world_cam, belt_top_z + 0.014)

        is_tall = (span_major <= 0.072) and (aspect <= 1.25)
        if is_tall:
            pose_tall = ray_plane_contour_pose(
                mask_u8,
                k_mat,
                t_world_cam,
                z_plane_m=belt_top_z + 0.044,
                min_area_px=min_area_px,
            )
            if pose_tall is not None:
                x_m = float(pose_tall["x_m"])
                y_m = float(pose_tall["y_m"])
                span_major = float(pose_tall["length_m"])
                span_minor = float(pose_tall["width_m"])

        c, s = abs(float(np.cos(yaw_rad))), abs(float(np.sin(yaw_rad)))
        span_x = span_major * c + span_minor * s
        span_y = span_major * s + span_minor * c

        patch_rgb = _extract_oriented_patch(
            rgb, mask_u8, u_c, v_c, yaw_rad, span_major_px, span_minor_px
        )
        stage1_items.append(
            (
                {
                    "x_m": x_m,
                    "y_m": y_m,
                    "yaw_rad": yaw_rad,
                    "area_px": area_px,
                    "u_px": u_c,
                    "v_px": v_c,
                    "span_x_m": span_x,
                    "span_y_m": span_y,
                    "span_major_m": span_major,
                    "span_minor_m": span_minor,
                    "aspect_ratio": aspect,
                    "is_tall_cylinder": bool(is_tall),
                    "patch_rgb": patch_rgb,
                },
                mask_bool,
                _det,
            )
        )

    # Sort along conveyor downstream order (lowest y_m first) before selecting Stage 2 targets
    stage1_items.sort(key=lambda entry: entry[0]["y_m"])

    # Determine which Stage 1 items require Stage 2 classification (all, lead-K, or nearest to target)
    classify_indices: set[int] = set()
    if classify and stage1_items:
        eligible = [
            i
            for i, (info, _, _) in enumerate(stage1_items)
            if skip_classify_fn is None or not skip_classify_fn(info["x_m"], info["y_m"])
        ]
        if classify_near_xy is not None and eligible:
            tx, ty = float(classify_near_xy[0]), float(classify_near_xy[1])
            nearest_i = min(
                eligible,
                key=lambda i: float(np.hypot(stage1_items[i][0]["x_m"] - tx, stage1_items[i][0]["y_m"] - ty)),
            )
            classify_indices.add(nearest_i)
        elif max_classify is not None:
            classify_indices.update(eligible[: max(0, int(max_classify))])
        else:
            classify_indices.update(eligible)

    detections: list[DetectedItem] = []
    for idx_item, (info, mask_bool, _det) in enumerate(stage1_items):
        if idx_item in classify_indices:
            label_present, label_id, label_score, failure_reason = matcher.classify_item_crop(
                rgb,
                mask_bool,
                min_area_px=max(160, int(0.30 * min_area_px)),
            )
        else:
            label_present, label_id, label_score, failure_reason = (
                False,
                None,
                float(_det.score),
                "stage1_only",
            )

        grasp_cands: tuple[LiteGripGraspCandidate, ...] = ()
        grasp_src = "contour"
        grasp_ms = 0.0
        if (
            graspgen_client is not None
            and depth_m is not None
            and idx_item in classify_indices
        ):
            try:
                pts_cam = backproject_masked_points(
                    depth_m, mask_bool, k_mat, max_points=2048
                )
                if len(pts_cam) >= 24:
                    # Keep object surface points strictly above the belt plane so belt silhouette
                    # pixels never bias GraspGen toward grabbing the flat conveyor surface.
                    pts_world = (pts_cam @ t_world_cam[:3, :3].T) + t_world_cam[:3, 3]
                    obj_mask_w = pts_world[:, 2] >= float(belt_top_z) + 0.002
                    obj_only = pts_cam[obj_mask_w]
                    obj_world = pts_world[obj_mask_w]
                    if len(obj_only) < 32:
                        obj_mask_w = pts_world[:, 2] >= float(belt_top_z) - 0.001
                        obj_only = pts_cam[obj_mask_w]
                        obj_world = pts_world[obj_mask_w]
                    if len(obj_only) >= 24:
                        gg_resp = graspgen_client.predict_from_points(
                            obj_only,
                            num_grasps=200,
                            topk_num_grasps=200,
                            grasp_threshold=float(graspgen_min_confidence),
                            filter_collisions=False,
                        )
                        grasp_ms = float(gg_resp.timing_ms.get("client_wall_ms", 0.0))
                        obj_top_z = float(np.percentile(obj_world[:, 2], 95))
                        min_pad_z = float(belt_top_z) + (
                            0.040 if info["is_tall_cylinder"] else 0.0175
                        )
                        max_pad_z = max(min_pad_z + 0.006, obj_top_z + 0.004)
                        adapted = convert_graspgen_to_litegrip(
                            gg_resp.grasps_cam,
                            gg_resp.confidences,
                            t_world_cam,
                            convention="conveyor_gtcp",
                            support_z_m=float(belt_top_z),
                            min_tip_clearance_m=0.0015,
                            max_tilt_deg=float(graspgen_max_tilt_deg),
                            min_confidence=float(graspgen_min_confidence),
                            expected_center_xy=(float(info["x_m"]), float(info["y_m"])),
                            max_xy_offset_m=min(0.036, max(0.022, 0.40 * float(info["span_major_m"]))),
                            object_points_ref=obj_world,
                            max_jaw_width_m=0.076,
                            clamp_pad_z_min_m=min_pad_z,
                            clamp_pad_z_max_m=max_pad_z,
                            max_candidates=12,
                        )
                        if adapted:
                            grasp_cands = tuple(adapted)
                            grasp_src = "graspgen"
                        else:
                            grasp_src = "contour_fallback"
            except Exception as exc:  # noqa: BLE001
                grasp_src = f"contour_fallback({exc.__class__.__name__})"

        detections.append(
            DetectedItem(
                x_m=info["x_m"],
                y_m=info["y_m"],
                z_m=float(belt_top_z + 0.014),
                yaw_rad=info["yaw_rad"],
                area_px=info["area_px"],
                u_px=info["u_px"],
                v_px=info["v_px"],
                span_x_m=info["span_x_m"],
                span_y_m=info["span_y_m"],
                span_major_m=info["span_major_m"],
                span_minor_m=info["span_minor_m"],
                aspect_ratio=info["aspect_ratio"],
                is_tall_cylinder=info["is_tall_cylinder"],
                label_present=bool(label_present),
                label_id=label_id,
                label_score=float(label_score),
                failure_reason=str(failure_reason),
                patch_rgb=info["patch_rgb"],
                mask_bool=mask_bool,
                grasp_candidates=grasp_cands,
                grasp_source=grasp_src,
                graspgen_wall_ms=grasp_ms,
            )
        )

    return detections
