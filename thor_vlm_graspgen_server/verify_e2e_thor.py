#!/usr/bin/env python3
"""End-to-end verification of the Thor 4-service perception stack:
  1. D405 RGB-D Camera    (:8766)
  2. SAM 3 Segmentation   (:8765)
  3. Qwen3.5-9B VLM       (:8767)
  4. NVlabs/GraspGen 6DoF (:8768)

Captures a live RGB-D frame from Thor D405, segments tabletop objects with SAM 3,
identifies each object with Qwen3.5-9B, predicts 6-DoF grasps with GraspGen,
and saves an annotated overlay + JSON report under outputs/thor_vlm_graspgen_verify/.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import time
from typing import Any
import urllib.request

import cv2
import numpy as np


def _http_get_json(url: str, timeout: float = 15.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _decode_b64_img(b64_str: str, flags: int) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    img = cv2.imdecode(buf, flags)
    if img is None:
        raise RuntimeError("Failed to decode image from base64")
    return img


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_jpg_b64(bgr: np.ndarray, quality: int = 92) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _project_point(p_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> tuple[int, int] | None:
    if p_cam[2] <= 1e-4:
        return None
    u = int(round(fx * p_cam[0] / p_cam[2] + cx))
    v = int(round(fy * p_cam[1] / p_cam[2] + cy))
    return (u, v)


def _draw_grasp_pose(
    vis: np.ndarray,
    pose_4x4: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    is_best: bool = False,
) -> None:
    """Draw GraspGen Franka Panda gripper wireframe (approach=+Z, closing=+-X)."""
    w = 0.04  # half-width 4cm (80mm jaw)
    d = 0.1034  # Panda gripper depth from root to fingertips
    pts_local = np.array(
        [
            [0.0, 0.0, 0.0],     # 0: wrist/root
            [0.0, 0.0, d * 0.5], # 1: palm center
            [-w, 0.0, d * 0.5],  # 2: left base
            [w, 0.0, d * 0.5],   # 3: right base
            [-w, 0.0, d],        # 4: left tip
            [w, 0.0, d],         # 5: right tip
            [0.0, 0.0, d],       # 6: TCP center
        ],
        dtype=np.float32,
    )
    R = pose_4x4[:3, :3]
    t = pose_4x4[:3, 3]
    pts_cam = (pts_local @ R.T) + t[None, :]
    uv = [_project_point(p, fx, fy, cx, cy) for p in pts_cam]
    if any(p is None for p in uv):
        return
    color = (0, 255, 0) if is_best else (0, 200, 255)
    thick = 3 if is_best else 1
    edges = [(0, 1), (2, 3), (2, 4), (3, 5)]
    for i, j in edges:
        cv2.line(vis, uv[i], uv[j], color, thick, cv2.LINE_AA)
    cv2.circle(vis, uv[6], 4 if is_best else 2, (0, 0, 255) if is_best else color, -1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thor-host", default="192.168.55.1")
    parser.add_argument("--sam3-port", type=int, default=8765)
    parser.add_argument("--cam-port", type=int, default=8766)
    parser.add_argument("--qwen-port", type=int, default=8767)
    parser.add_argument("--grasp-port", type=int, default=8768)
    parser.add_argument("--max-objects", type=int, default=3)
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=["pen", "bottle", "cup", "small container", "object"],
    )
    parser.add_argument("--out-dir", default="outputs/thor_vlm_graspgen_verify")
    parser.add_argument("--collision-threshold", type=float, default=0.002)
    parser.add_argument("--use-scene-context", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"http://{args.thor_host}"

    # Stage 0: Health checks
    print("=== Stage 0: Thor Service Health Checks ===")
    health = {}
    for name, port in [
        ("sam3", args.sam3_port),
        ("camera", args.cam_port),
        ("qwen35_vl", args.qwen_port),
        ("graspgen", args.grasp_port),
    ]:
        h = _http_get_json(f"{base}:{port}/health", timeout=15.0)
        health[name] = h
        print(f"  [OK] {name:10s} (:{port}) -> {h.get('status')} | {json.dumps(h, ensure_ascii=False)[:140]}")

    # Stage 1: Capture RGB-D from D405
    print("\n=== Stage 1: Capture Live RGB-D Frame from D405 (:8766) ===")
    t0 = time.perf_counter()
    cam_info = _http_get_json(f"{base}:{args.cam_port}/camera/info")
    frame = _http_get_json(f"{base}:{args.cam_port}/camera/frame?include_depth=1")
    t_cam = (time.perf_counter() - t0) * 1000.0
    rgb_bgr = _decode_b64_img(frame["rgb_jpeg_b64"], cv2.IMREAD_COLOR)
    K = cam_info["K"]
    fx, fy, cx, cy = float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])
    depth_scale = float(frame["depth_scale"])
    print(f"  Captured {frame['width']}x{frame['height']} depth_scale={depth_scale} in {t_cam:.1f} ms")

    # Stage 2: SAM 3 Segmentation
    print("\n=== Stage 2: SAM 3 Instance Segmentation (:8765) ===")
    t1 = time.perf_counter()
    sam_res = _http_post_json(
        f"{base}:{args.sam3_port}/segment",
        {
            "image_b64": frame["rgb_jpeg_b64"],
            "prompts": args.prompts,
            "score_threshold": 0.30,
            "return_masks": True,
        },
        timeout=60.0,
    )
    t_sam = (time.perf_counter() - t1) * 1000.0
    dets = sam_res.get("detections", [])
    print(f"  SAM 3 found {len(dets)} detections in {t_sam:.1f} ms")

    # Sort detections by score descending, filter reasonable object sizes
    dets = [d for d in dets if d.get("mask_png_b64") and 150 <= d.get("area_px", 0) <= 250000]
    dets.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
    selected = dets[: args.max_objects]

    vis = rgb_bgr.copy()
    h_img, w_img = rgb_bgr.shape[:2]
    results_summary: list[dict[str, Any]] = []

    if not selected:
        print("  [WARN] No SAM 3 masks found in live view; running synthetic GraspGen + Qwen3.5 full-frame check instead.")
        vlm_res = _http_post_json(
            f"{base}:{args.qwen_port}/classify",
            {
                "crop_b64": frame["rgb_jpeg_b64"],
                "instruction": "List the visible objects on this tabletop in valid JSON: {\"objects\": [\"...\"]}.",
            },
        )
        print(f"  Qwen3.5-9B scene check ({vlm_res['timing']['total_ms']} ms): {vlm_res['content']}")

        rng = np.random.default_rng(7)
        synth_pts = (rng.normal(size=(512, 3)) * np.array([0.025, 0.025, 0.06]) + np.array([0.0, 0.0, 0.65])).tolist()
        gg_res = _http_post_json(
            f"{base}:{args.grasp_port}/predict_grasps",
            {"object_points": synth_pts, "num_grasps": 100, "topk_num_grasps": 5, "grasp_threshold": 0.3},
        )
        print(
            f"  GraspGen synthetic check ({gg_res['timing']['total_ms']} ms): "
            f"{gg_res['num_returned_grasps']} grasps, top conf={gg_res['confidences'][:3]}"
        )
        results_summary.append({"mode": "fallback_empty_table", "vlm": vlm_res, "graspgen": gg_res})
    else:
        for idx, det in enumerate(selected):
            box = det.get("box_xyxy") or det.get("bbox_xyxy")
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            pad = 24
            cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
            cx2, cy2 = min(w_img, x2 + pad), min(h_img, y2 + pad)
            crop_bgr = rgb_bgr[cy1:cy2, cx1:cx2]
            crop_b64 = _encode_jpg_b64(crop_bgr, quality=92)

            # Stage 3: Qwen3.5-9B semantic classification (crop-only by default for focus & speed)
            print(f"\n=== Object #{idx + 1} (SAM3 prompt='{det.get('prompt')}', score={det.get('score'):.2f}) ===")
            classify_payload: dict[str, Any] = {
                "crop_b64": crop_b64,
                "candidate_categories": ["pen", "marker", "bottle", "cup", "small container", "cutter", "box", "other"],
            }
            if args.use_scene_context:
                classify_payload["scene_b64"] = frame["rgb_jpeg_b64"]
            vlm_res = _http_post_json(
                f"{base}:{args.qwen_port}/classify",
                classify_payload,
                timeout=120.0,
            )
            print(f"  [Qwen3.5-9B] ({vlm_res['timing']['total_ms']} ms) -> {vlm_res['content']}")

            # Stage 4: GraspGen 6-DoF grasp prediction from depth + SAM3 mask
            gg_res = _http_post_json(
                f"{base}:{args.grasp_port}/predict_grasps",
                {
                    "depth_png_b64": frame["depth_png_b64"],
                    "mask_png_b64": det["mask_png_b64"],
                    "intrinsics": {
                        "fx": fx,
                        "fy": fy,
                        "cx": cx,
                        "cy": cy,
                        "depth_scale": depth_scale,
                    },
                    "num_grasps": 150,
                    "topk_num_grasps": 5,
                    "grasp_threshold": 0.3,
                    "filter_collisions": True,
                    "collision_threshold": args.collision_threshold,
                },
                timeout=60.0,
            )
            top_confs = [round(c, 3) for c in gg_res.get("confidences", [])[:3]]
            print(
                f"  [GraspGen]   ({gg_res['timing']['total_ms']} ms, pts={gg_res['num_object_points']}) -> "
                f"{gg_res['num_returned_grasps']}/{gg_res['num_raw_grasps']} collision-free grasps, top conf={top_confs}"
            )

            # Draw visualization overlay
            mask_u8 = _decode_b64_img(det["mask_png_b64"], cv2.IMREAD_GRAYSCALE)
            if mask_u8.shape[:2] != (h_img, w_img):
                mask_u8 = cv2.resize(mask_u8, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
            color_mask = np.zeros_like(vis)
            color_mask[mask_u8 > 0] = (255, 160, 0)
            vis = cv2.addWeighted(vis, 1.0, color_mask, 0.35, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 200, 0), 2)

            label_txt = det.get("prompt", "obj")
            if isinstance(vlm_res.get("parsed"), dict):
                p = vlm_res["parsed"]
                label_txt = f"#{idx+1} {p.get('object_name', p.get('category', label_txt))}"
            if top_confs:
                label_txt += f" | g={top_confs[0]:.2f}"
            cv2.putText(
                vis,
                label_txt[:48],
                (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            for g_i, pose_list in enumerate(gg_res.get("grasps", [])[:3]):
                _draw_grasp_pose(vis, np.asarray(pose_list, dtype=np.float32), fx, fy, cx, cy, is_best=(g_i == 0))

            results_summary.append(
                {
                    "index": idx + 1,
                    "sam3": {
                        "prompt": det.get("prompt"),
                        "score": det.get("score"),
                        "box_xyxy": box,
                        "area_px": det.get("area_px"),
                    },
                    "vlm": vlm_res,
                    "graspgen": {
                        "num_object_points": gg_res.get("num_object_points"),
                        "num_raw_grasps": gg_res.get("num_raw_grasps"),
                        "num_returned_grasps": gg_res.get("num_returned_grasps"),
                        "top_confidences": top_confs,
                        "object_center_cam": gg_res.get("object_center_cam"),
                        "timing": gg_res.get("timing"),
                    },
                }
            )

    vis_path = out_dir / "e2e_overlay.png"
    cv2.imwrite(str(vis_path), vis)
    report_path = out_dir / "e2e_report.json"
    report_path.write_text(
        json.dumps({"health": health, "objects": results_summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== Saved overlay to {vis_path} and report to {report_path} ===")


if __name__ == "__main__":
    main()
