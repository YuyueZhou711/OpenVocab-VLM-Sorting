"""Unit tests for asset-free Thor SAM 3 perception and cup localization."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from litearm_sim2real.config_cal import load_calibration_bundle
from litearm_sim2real.cup_perception import localize_cup_rgbd
from conveyor_sorting.perception.multi_item_perception import (
    BACK_CONCEPT,
    SAM3ConceptMatcher,
    detect_items_on_belt,
)
from conveyor_sorting.perception.sam3_client import SAM3Detection, SAM3Response


class _MockSAM3Client:
    """In-memory fake SAM 3 client supporting both Stage 1 full-frame masks and Stage 2 crops."""

    def __init__(
        self,
        stage1_specs: list[tuple[str, float, np.ndarray]],
        stage2_specs: list[tuple[str, str, float, tuple[float, float, float, float]]] | None = None,
    ) -> None:
        # stage1_specs: (prompt, score, full_image_bool_mask)
        # stage2_specs: (concept, prompt, score, full_image_box_xyxy)
        self.stage1_specs = stage1_specs
        self.stage2_specs = stage2_specs or []
        self.last_stage1_crop_xyxy: list[int] | None = None
        self.last_stage2_concept_prompts: dict[str, list[str]] = {}

    def segment(
        self,
        rgb: np.ndarray,
        *,
        prompts: Sequence[str] = (),
        concept_prompts: Mapping[str, Sequence[str]] | None = None,
        score_threshold: float = 0.30,
        deduplicate_iou: float = 0.45,
        min_area_px: int = 100,
        max_area_frac: float = 0.75,
        crop_xyxy: Sequence[int] | None = None,
        return_masks: bool = True,
    ) -> SAM3Response:
        del deduplicate_iou, min_area_px, max_area_frac
        h, w = int(rgb.shape[0]), int(rgb.shape[1])

        # Stage 1 / single-stage mask query (return_masks=True)
        if return_masks:
            if crop_xyxy is not None:
                self.last_stage1_crop_xyxy = list(crop_xyxy)
            active_prompts = set(prompts) | set((concept_prompts or {}).keys())
            dets = []
            for prompt, score, m in self.stage1_specs:
                if prompt not in active_prompts or score < score_threshold:
                    continue
                ys, xs = np.where(m)
                dets.append(
                    SAM3Detection(
                        concept=prompt,
                        prompt=prompt,
                        score=score,
                        box_xyxy=(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
                        area_px=int(np.count_nonzero(m)),
                        mask=m,
                    )
                )
            return SAM3Response(width=w, height=h, detections=tuple(dets), timing_ms={"total": 1.0})

        # Stage 2 zoomed-crop query (return_masks=False): decode crop offset embedded in synthetic rgb
        self.last_stage2_concept_prompts = {k: list(v) for k, v in (concept_prompts or {}).items()}
        active_concepts = set(self.last_stage2_concept_prompts.keys())
        # Synthetic test image encodes (x0, y0) in top-left pixel channels [0,1] (x0 = R*4 + B_hi) via helper
        x0 = int(rgb[0, 0, 0]) * 4
        y0 = int(rgb[0, 0, 1]) * 4
        x1 = x0 + w
        y1 = y0 + h

        dets = []
        for concept, prompt, score, (bx0, by0, bx1, by1) in self.stage2_specs:
            if concept not in active_concepts or score < score_threshold:
                continue
            ix0, iy0 = max(bx0, float(x0)), max(by0, float(y0))
            ix1, iy1 = min(bx1, float(x1)), min(by1, float(y1))
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            dets.append(
                SAM3Detection(
                    concept=concept,
                    prompt=prompt,
                    score=score,
                    box_xyxy=(ix0 - x0, iy0 - y0, ix1 - x0, iy1 - y0),
                    area_px=int((ix1 - ix0) * (iy1 - iy0)),
                    mask=None,
                )
            )
        return SAM3Response(width=w, height=h, detections=tuple(dets), timing_ms={"total": 1.0})


def _make_coord_encoded_rgb(h: int, w: int) -> np.ndarray:
    """Encodes pixel (x//4, y//4) into R, G channels so crop-origin can be recovered in mock tests."""
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    xs = (np.arange(w) // 4).astype(np.uint8)
    ys = (np.arange(h) // 4).astype(np.uint8)
    rgb[:, :, 0] = xs[None, :]
    rgb[:, :, 1] = ys[:, None]
    return rgb


def test_sam3_two_stage_front_back_and_template_filterable() -> None:
    """Verifies two-stage asset-free SAM 3 front-vs-back classification, neighbor rejection, and template removal."""
    minimal_cfg = {
        "label_to_category": {
            "LBL-FRT-01": "fresh_fruit",
            "LBL-BAR-01": "packaged_snacks",
            "LBL-CK-01": "packaged_cookies",
        },
        "visual_prompts": {
            "LBL-FRT-01": ["yellow banana"],
            "LBL-BAR-01": ["white bar wrapper with dark blue text"],
            "LBL-CK-01": ["orange pouch with white label and round cookie"],
        },
        "stage1_prompts": ["food package", "fruit"],
        "back_prompts": ["white back of candy bar with small barcode and fold seam"],
    }
    w, h = 640, 480
    k_mat = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera straight down from (0.36, 0.0, 0.80) looking at -Z
    t_wc = np.eye(4, dtype=np.float64)
    t_wc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_wc[:3, 3] = [0.36, 0.0, 0.80]

    # Object 1: front-up banana at (320, 240) -> world (0.36, 0.0)
    m_banana = np.zeros((h, w), dtype=bool)
    m_banana[220:260, 280:360] = True
    # Object 2: back-up protein bar at (320, 144) -> weak front score 0.36 beaten by back_prompts 0.68
    m_bar_back = np.zeros((h, w), dtype=bool)
    m_bar_back[128:160, 276:364] = True
    # Object 3: plain back-up cookie pouch at (320, 320) -> close enough to banana that banana peeks into its crop!
    m_ck_back = np.zeros((h, w), dtype=bool)
    m_ck_back[304:344, 292:348] = True

    mock = _MockSAM3Client(
        stage1_specs=[
            ("fruit", 0.92, m_banana),
            ("food package", 0.85, m_bar_back),
            ("food package", 0.81, m_ck_back),
        ],
        stage2_specs=[
            # Banana front match (also peeks into m_ck_back's 1.55x crop, must be rejected there!)
            ("LBL-FRT-01", "yellow banana", 0.94, (280.0, 220.0, 360.0, 260.0)),
            # Protein bar back: back prompt decisively beats weak front leakage
            ("LBL-BAR-01", "white bar wrapper with dark blue text", 0.36, (276.0, 128.0, 364.0, 160.0)),
            (BACK_CONCEPT, "white back of candy bar with small barcode and fold seam", 0.68, (276.0, 128.0, 364.0, 160.0)),
            # Plain cookie back: no match on its own box
        ],
    )
    matcher = SAM3ConceptMatcher(minimal_cfg, client=mock)
    rgb = _make_coord_encoded_rgb(h, w)
    dets = detect_items_on_belt(
        rgb,
        k_mat,
        t_wc,
        belt_x_range=(0.28, 0.44),
        belt_y_range=(-0.30, 0.30),
        belt_top_z=0.068,
        matcher=matcher,
    )
    assert len(dets) == 3
    by_reason = {d.failure_reason: d for d in dets}
    assert set(by_reason.keys()) == {"ok", "back_side_up", "label_unrecognized"}
    ok_det = by_reason["ok"]
    assert ok_det.label_present and ok_det.label_id == "LBL-FRT-01"
    assert abs(ok_det.x_m - 0.36) < 0.015 and abs(ok_det.y_m - 0.0) < 0.015
    assert not by_reason["back_side_up"].label_present and by_reason["back_side_up"].label_id is None
    assert not by_reason["label_unrecognized"].label_present and by_reason["label_unrecognized"].label_id is None
    assert mock.last_stage1_crop_xyxy is not None

    # Removing a template must disable querying that concept dynamically in Stage 2 (Route 3A test pattern)
    matcher.templates = [t for t in matcher.templates if t["label_id"] != "LBL-FRT-01"]
    dets2 = detect_items_on_belt(
        rgb,
        k_mat,
        t_wc,
        belt_x_range=(0.28, 0.44),
        belt_y_range=(-0.30, 0.30),
        belt_top_z=0.068,
        matcher=matcher,
    )
    assert all(not d.label_present for d in dets2)
    assert "LBL-FRT-01" not in mock.last_stage2_concept_prompts


def test_cup_perception_with_sam3_mask_ignores_bystander_clutter() -> None:
    """Checks SAM3-gated cup RGB-D localization rejects nearby objects of wrong concept."""
    cal = load_calibration_bundle(apply_xy_correction=True)
    h, w = 720, 1280
    dep = np.zeros((h, w), dtype=np.float32)

    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z_tbl = cal.table_z_m
    cam_ideal = cal.camera.without_scale_drift()
    rays_c = np.stack(
        [
            (u_grid - cam_ideal.k_mat[0, 2]) / cam_ideal.k_mat[0, 0],
            (v_grid - cam_ideal.k_mat[1, 2]) / cam_ideal.k_mat[1, 1],
            np.ones_like(u_grid),
        ],
        axis=-1,
    )
    r_wc_i = cam_ideal.r_base_cam
    p_wc_i = cam_ideal.p_base_cam
    rays_w_i = rays_c @ r_wc_i.T
    dep[:] = ((z_tbl - p_wc_i[2]) / rays_w_i[..., 2]).astype(np.float32)

    u_cup, v_cup = cam_ideal.base_to_pixel(np.array([-0.04, 0.28, z_tbl + 0.085]))
    cup_mask = np.hypot(u_grid - u_cup, v_grid - v_cup) <= 42.0
    dep[cup_mask] = (((z_tbl + 0.090) - p_wc_i[2]) / rays_w_i[cup_mask, 2]).astype(np.float32)

    # Large distractor at (0.14, 0.28) that depth-only clustering could pick, NOT masked by SAM 3
    u_dist, v_dist = cam_ideal.base_to_pixel(np.array([0.14, 0.28, z_tbl + 0.085]))
    dist_mask = np.hypot(u_grid - u_dist, v_grid - v_dist) <= 55.0
    dep[dist_mask] = (((z_tbl + 0.090) - p_wc_i[2]) / rays_w_i[dist_mask, 2]).astype(np.float32)

    mock = _MockSAM3Client([("white paper cup", 0.94, cup_mask)])
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    det = localize_cup_rgbd(
        rgb,
        dep,
        cam_ideal,
        sam3_client=mock,
        prompts=("white paper cup",),
        nominal_table_z_m=z_tbl,
    )
    assert det is not None
    assert abs(float(det.center_base[0]) - (-0.04)) < 0.008
    assert abs(float(det.center_base[1]) - 0.28) < 0.008
    assert det.confidence >= 0.90
