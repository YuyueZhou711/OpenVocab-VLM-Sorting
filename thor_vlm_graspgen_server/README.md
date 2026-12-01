# Jetson Thor VLM (Qwen3.5-9B) + GraspGen 6-DoF Deployment

Standalone Docker microservices deployed on **Jetson Thor (`nextform@192.168.55.1`)** alongside the existing SAM 3 (`:8765`), RealSense D405 (`:8766`), and `openpi-thor` (`:8000`, untouched) services.

## Service Port Map

| Port | Service | Runtime | Model / Hardware |
|------|---------|---------|------------------|
| `:8000` | `openpi-thor` | Docker (existing, untouched) | pi0.5 |
| `:8765` | SAM 3 Segmentation | Host `pyrualean` (existing) | `sam3.pt` (`SAM3_ENABLE_CAMERA=0`) |
| `:8766` | RealSense D405 RGB-D | Host `pyrualean` (existing, CPU-only) | D405 `1280x720@30fps` |
| `:8767` | **Qwen3.5-9B VLM** | Docker `thor-qwen35-vl:latest` | `Qwen/Qwen3.5-9B` BF16 (`transformers` + FastAPI) |
| `:8768` | **GraspGen 6-DoF** | Docker `thor-graspgen:latest` | `NVlabs/GraspGen` (`franka_panda` 80 mm) |

## Quick Commands

### Start / Stop on Thor
```bash
ssh nextform@192.168.55.1 "bash ~/vlm_graspgen_server/start_all.sh"
ssh nextform@192.168.55.1 "bash ~/vlm_graspgen_server/stop_all.sh"
```

### Health Checks (from workstation)
```bash
curl -sS http://192.168.55.1:8765/health
curl -sS http://192.168.55.1:8766/health
curl -sS http://192.168.55.1:8767/health
curl -sS http://192.168.55.1:8768/health
```

### End-to-End Live Verification (D405 -> SAM 3 -> Qwen3.5-9B -> GraspGen)
```bash
.venv/bin/python thor_vlm_graspgen_server/verify_e2e_thor.py
```

## API Reference

### Qwen3.5-9B (`:8767`)
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` — OpenAI-compatible multimodal chat endpoint (`enable_thinking` defaults to `false` for low latency).
- `POST /classify` — Accepts `crop_b64` + optional `scene_b64` + `candidate_categories`, returns parsed JSON object identity.

### GraspGen (`:8768`)
- `GET /health`
- `POST /predict_grasps` — Accepts either:
  - Direct camera-frame 3D point cloud `object_points` (`(N, 3)` meters) + optional `scene_points`, OR
  - Aligned `depth_png_b64` (uint16 PNG in mm) + `mask_png_b64` (uint8 PNG) + `intrinsics` (`fx, fy, cx, cy, depth_scale`).
  - Returns Top-K `4x4` grasp poses in camera frame, confidence scores, and optional GPU-accelerated collision filtering (`filter_collisions: true`).
