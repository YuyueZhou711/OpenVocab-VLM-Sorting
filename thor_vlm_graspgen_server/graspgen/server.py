"""NVlabs/GraspGen 6-DoF Grasp Generation FastAPI service for Jetson Thor.

Loads ``GraspGenSampler`` (default: ``franka_panda`` 80 mm parallel-jaw gripper,
matching LiteGrip's 80 mm stroke) on Jetson Thor GPU and exposes:
  - ``GET  /health``
  - ``POST /predict_grasps``

Supports two input modes:
  1. Direct 3D object point cloud (``object_points`` shape ``(N, 3)`` in meters,
     camera frame) + optional ``scene_points`` for GPU collision filtering.
  2. Aligned depth image (``depth_png_b64``, uint16 PNG in mm) + binary object
     mask (``mask_png_b64``, uint8 PNG) + camera ``intrinsics`` (``fx, fy, cx, cy``),
     automatically back-projecting the masked object point cloud (and optionally
     the surrounding scene point cloud for collision filtering).
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import os
import threading
import time
from typing import Any

import cv2
from fastapi import FastAPI, HTTPException
import numpy as np
from pydantic import BaseModel, Field
import torch
import trimesh
import uvicorn

from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
from grasp_gen.robot import get_gripper_info
from grasp_gen.utils.point_cloud_utils import filter_colliding_grasps_fast


GRASPGEN_CONFIG = os.environ.get(
    "GRASPGEN_CONFIG",
    "/models/GraspGenModels/checkpoints/graspgen_franka_panda.yml",
)


def _decode_png_b64(b64_str: str, flags: int) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, flags)
    if img is None:
        raise ValueError("Failed to decode PNG from base64")
    return img


def _backproject_depth_mask(
    depth_u16: np.ndarray,
    mask_u8: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float = 0.001,
    min_depth_m: float = 0.08,
    max_depth_m: float = 2.0,
    max_object_points: int = 2048,
    build_scene_pc: bool = False,
    scene_margin_px: int = 120,
    max_scene_points: int = 8192,
) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = depth_u16.shape[:2]
    if mask_u8.shape[:2] != (h, w):
        mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)

    depth_m = depth_u16.astype(np.float32) * float(depth_scale)
    valid_d = (depth_m > min_depth_m) & (depth_m < max_depth_m)
    obj_mask = (mask_u8 > 0) & valid_d

    ys, xs = np.nonzero(obj_mask)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32), None

    z = depth_m[ys, xs]
    x = (xs.astype(np.float32) - float(cx)) * z / float(fx)
    y = (ys.astype(np.float32) - float(cy)) * z / float(fy)
    obj_pc = np.stack([x, y, z], axis=-1).astype(np.float32)

    rng = np.random.default_rng(42)
    if len(obj_pc) > max_object_points:
        sel = rng.choice(len(obj_pc), size=max_object_points, replace=False)
        obj_pc = obj_pc[sel]

    scene_pc: np.ndarray | None = None
    if build_scene_pc:
        y0 = max(0, int(ys.min()) - scene_margin_px)
        y1 = min(h, int(ys.max()) + scene_margin_px + 1)
        x0 = max(0, int(xs.min()) - scene_margin_px)
        x1 = min(w, int(xs.max()) + scene_margin_px + 1)
        roi_valid = np.zeros((h, w), dtype=bool)
        roi_valid[y0:y1, x0:x1] = True
        # Dilate object mask slightly so target object points aren't treated as scene obstacles.
        kernel = np.ones((7, 7), dtype=np.uint8)
        dilated = cv2.dilate((mask_u8 > 0).astype(np.uint8), kernel, iterations=1) > 0
        bg_mask = roi_valid & valid_d & (~dilated)
        bys, bxs = np.nonzero(bg_mask)
        if len(bxs) > 0:
            if len(bxs) > max_scene_points:
                sel = rng.choice(len(bxs), size=max_scene_points, replace=False)
                bys = bys[sel]
                bxs = bxs[sel]
            bz = depth_m[bys, bxs]
            bx = (bxs.astype(np.float32) - float(cx)) * bz / float(fx)
            by = (bys.astype(np.float32) - float(cy)) * bz / float(fy)
            scene_pc = np.stack([bx, by, bz], axis=-1).astype(np.float32)

    return obj_pc, scene_pc


class GraspGenEngine:
    def __init__(self, config_path: str) -> None:
        self.config_path = config_path
        self.cfg: Any = None
        self.sampler: GraspGenSampler | None = None
        self.gripper_name: str = ""
        self.gripper_surface_points: np.ndarray | None = None
        self.load_time_s: float = 0.0
        self._lock = threading.Lock()

    def load(self) -> None:
        t0 = time.perf_counter()
        self.cfg = load_grasp_cfg(self.config_path)
        self.gripper_name = str(self.cfg.data.gripper_name)
        self.sampler = GraspGenSampler(self.cfg)

        # Pre-sample gripper collision surface points once for fast GPU collision checks.
        try:
            ginfo = get_gripper_info(self.gripper_name)
            if ginfo.collision_mesh is not None:
                pts, _ = trimesh.sample.sample_surface(ginfo.collision_mesh, 1500)
                self.gripper_surface_points = np.asarray(pts, dtype=np.float32)
        except Exception as exc:  # noqa: BLE001
            print(f"[graspgen] Warning: failed to load collision mesh for {self.gripper_name}: {exc}", flush=True)

        # Warmup inference on a small synthetic sphere point cloud.
        rng = np.random.default_rng(0)
        dummy = (rng.normal(size=(512, 3)).astype(np.float32) * 0.03) + np.array([0.0, 0.0, 0.6], dtype=np.float32)
        with self._lock:
            GraspGenSampler.run_inference(
                dummy,
                self.sampler,
                grasp_threshold=-1.0,
                num_grasps=32,
                topk_num_grasps=8,
                min_grasps=8,
                max_tries=1,
                remove_outliers=False,
            )

        self.load_time_s = time.perf_counter() - t0
        print(
            f"[graspgen] Loaded {self.gripper_name} ({self.config_path}) "
            f"and warmed up in {self.load_time_s:.2f}s",
            flush=True,
        )

    def predict(
        self,
        object_pc: np.ndarray,
        *,
        scene_pc: np.ndarray | None = None,
        num_grasps: int = 200,
        topk_num_grasps: int = 20,
        grasp_threshold: float = 0.5,
        min_grasps: int = 20,
        max_tries: int = 3,
        remove_outliers: bool = True,
        filter_collisions: bool = False,
        collision_threshold: float = 0.015,
    ) -> dict[str, Any]:
        if self.sampler is None:
            raise RuntimeError("GraspGenSampler not loaded")
        if object_pc.ndim != 2 or object_pc.shape[1] != 3 or len(object_pc) < 16:
            raise ValueError(f"object_pc must have shape (N>=16, 3), got {object_pc.shape}")

        t0 = time.perf_counter()
        pc = np.asarray(object_pc, dtype=np.float32)
        with self._lock:
            grasps_t, conf_t = GraspGenSampler.run_inference(
                pc,
                self.sampler,
                grasp_threshold=float(grasp_threshold),
                num_grasps=int(num_grasps),
                topk_num_grasps=-1,  # filter collisions first, then apply topk
                min_grasps=int(min_grasps),
                max_tries=int(max_tries),
                remove_outliers=bool(remove_outliers),
            )
            t_infer = time.perf_counter()

            if len(grasps_t) == 0:
                grasps_np = np.zeros((0, 4, 4), dtype=np.float32)
                conf_np = np.zeros((0,), dtype=np.float32)
            else:
                grasps_np = grasps_t.detach().cpu().numpy().astype(np.float32)
                conf_np = conf_t.detach().cpu().numpy().astype(np.float32)

            num_raw = int(len(grasps_np))
            collision_free_mask: np.ndarray | None = None
            if (
                filter_collisions
                and num_raw > 0
                and scene_pc is not None
                and len(scene_pc) > 0
                and self.gripper_surface_points is not None
            ):
                collision_free_mask = filter_colliding_grasps_fast(
                    np.asarray(scene_pc, dtype=np.float32),
                    grasps_np,
                    collision_threshold=float(collision_threshold),
                    gripper_surface_points=self.gripper_surface_points,
                    device="cuda",
                )
                grasps_np = grasps_np[collision_free_mask]
                conf_np = conf_np[collision_free_mask]

        t_coll = time.perf_counter()

        # Sort descending by confidence and cap at topk_num_grasps.
        if len(conf_np) > 0:
            order = np.argsort(-conf_np)
            if topk_num_grasps > 0:
                order = order[: int(topk_num_grasps)]
            grasps_np = grasps_np[order]
            conf_np = conf_np[order]

        return {
            "gripper_name": self.gripper_name,
            "num_object_points": int(len(pc)),
            "num_scene_points": int(len(scene_pc)) if scene_pc is not None else 0,
            "num_raw_grasps": num_raw,
            "num_returned_grasps": int(len(grasps_np)),
            "collision_filtered": bool(collision_free_mask is not None),
            "object_center_cam": [float(v) for v in pc.mean(axis=0)],
            "grasps": grasps_np.tolist(),
            "confidences": [float(v) for v in conf_np],
            "timing": {
                "infer_ms": round((t_infer - t0) * 1000.0, 2),
                "collision_ms": round((t_coll - t_infer) * 1000.0, 2),
                "total_ms": round((t_coll - t0) * 1000.0, 2),
            },
        }


engine = GraspGenEngine(GRASPGEN_CONFIG)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load()
    yield


app = FastAPI(title="Thor NVlabs/GraspGen 6-DoF Service", lifespan=lifespan)


class IntrinsicsModel(BaseModel):
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float = 0.001


class PredictGraspsRequest(BaseModel):
    # Mode 1: direct 3D point cloud in meters (camera frame)
    object_points: list[list[float]] | None = None
    scene_points: list[list[float]] | None = None
    # Mode 2: aligned uint16 depth PNG + binary uint8 mask PNG + intrinsics
    depth_png_b64: str | None = None
    mask_png_b64: str | None = None
    intrinsics: IntrinsicsModel | None = None
    min_depth_m: float = 0.08
    max_depth_m: float = 2.0
    max_object_points: int = Field(default=2048, ge=64, le=16384)
    # Inference & filtering options
    num_grasps: int = Field(default=200, ge=16, le=1000)
    topk_num_grasps: int = Field(default=20, ge=1, le=200)
    grasp_threshold: float = Field(default=0.5, ge=-1.0, le=1.0)
    min_grasps: int = Field(default=20, ge=1, le=200)
    max_tries: int = Field(default=3, ge=1, le=10)
    remove_outliers: bool = True
    filter_collisions: bool = False
    collision_threshold: float = Field(default=0.015, ge=0.001, le=0.1)


@app.get("/health")
def health() -> dict[str, Any]:
    mem_alloc_mb = (
        round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "status": "ok" if engine.sampler is not None else "loading",
        "gripper_name": engine.gripper_name,
        "config_path": GRASPGEN_CONFIG,
        "has_collision_mesh": engine.gripper_surface_points is not None,
        "load_time_s": round(engine.load_time_s, 2),
        "cuda_allocated_mb": mem_alloc_mb,
    }


@app.post("/predict_grasps")
def predict_grasps(req: PredictGraspsRequest) -> dict[str, Any]:
    t_dec = time.perf_counter()
    scene_pc: np.ndarray | None = None

    if req.object_points is not None:
        obj_pc = np.asarray(req.object_points, dtype=np.float32)
        if req.scene_points is not None:
            scene_pc = np.asarray(req.scene_points, dtype=np.float32)
    elif req.depth_png_b64 and req.mask_png_b64 and req.intrinsics:
        try:
            depth_u16 = _decode_png_b64(req.depth_png_b64, cv2.IMREAD_UNCHANGED)
            mask_u8 = _decode_png_b64(req.mask_png_b64, cv2.IMREAD_GRAYSCALE)
            obj_pc, scene_pc = _backproject_depth_mask(
                depth_u16,
                mask_u8,
                fx=req.intrinsics.fx,
                fy=req.intrinsics.fy,
                cx=req.intrinsics.cx,
                cy=req.intrinsics.cy,
                depth_scale=req.intrinsics.depth_scale,
                min_depth_m=req.min_depth_m,
                max_depth_m=req.max_depth_m,
                max_object_points=req.max_object_points,
                build_scene_pc=req.filter_collisions,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode depth/mask: {exc}") from exc
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either object_points or (depth_png_b64, mask_png_b64, intrinsics)",
        )

    decode_ms = round((time.perf_counter() - t_dec) * 1000.0, 2)
    try:
        res = engine.predict(
            obj_pc,
            scene_pc=scene_pc,
            num_grasps=req.num_grasps,
            topk_num_grasps=req.topk_num_grasps,
            grasp_threshold=req.grasp_threshold,
            min_grasps=req.min_grasps,
            max_tries=req.max_tries,
            remove_outliers=req.remove_outliers,
            filter_collisions=req.filter_collisions,
            collision_threshold=req.collision_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"GraspGen inference error: {exc}") from exc

    res["timing"]["decode_ms"] = decode_ms
    return res


if __name__ == "__main__":
    host = os.environ.get("GRASPGEN_HOST", "0.0.0.0")
    port = int(os.environ.get("GRASPGEN_PORT", "8768"))
    uvicorn.run(app, host=host, port=port, log_level="info")
