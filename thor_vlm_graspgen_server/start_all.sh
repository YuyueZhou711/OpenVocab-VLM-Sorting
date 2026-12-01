#!/usr/bin/env bash
set -euo pipefail

# Start Qwen3.5-9B (:8767) and GraspGen (:8768) Docker services on Jetson Thor.
# Does NOT touch :8000 (openpi-thor), :8765 (SAM3), or :8766 (D405 camera).

MODELS_DIR="${HOME}/models"
QWEN_PORT="${QWEN_PORT:-8767}"
GRASPGEN_PORT="${GRASPGEN_PORT:-8768}"
QWEN_CONTAINER="thor-qwen35-vl"
GRASPGEN_CONTAINER="thor-graspgen"

start_qwen() {
    if ! docker image inspect thor-qwen35-vl:latest >/dev/null 2>&1; then
        echo "[start_all] thor-qwen35-vl:latest image not found; skipping Qwen3.5-9B"
        return 1
    fi
    docker rm -f "${QWEN_CONTAINER}" >/dev/null 2>&1 || true
    docker run -d \
        --name "${QWEN_CONTAINER}" \
        --runtime nvidia \
        --gpus all \
        --ipc=host \
        --ulimit memlock=-1 \
        --ulimit stack=67108864 \
        --restart unless-stopped \
        -p "0.0.0.0:${QWEN_PORT}:8767" \
        -v "${MODELS_DIR}/Qwen3.5-9B:/models/Qwen3.5-9B:ro" \
        -e QWEN_MODEL_PATH="/models/Qwen3.5-9B" \
        -e QWEN_MODEL_NAME="Qwen/Qwen3.5-9B" \
        -e QWEN_DEFAULT_ENABLE_THINKING="0" \
        -e QWEN_MAX_IMAGE_PIXELS="1048576" \
        thor-qwen35-vl:latest
    echo "[start_all] Started ${QWEN_CONTAINER} on :${QWEN_PORT}"
}

start_graspgen() {
    if ! docker image inspect thor-graspgen:latest >/dev/null 2>&1; then
        echo "[start_all] thor-graspgen:latest image not found; skipping GraspGen"
        return 1
    fi
    docker rm -f "${GRASPGEN_CONTAINER}" >/dev/null 2>&1 || true
    docker run -d \
        --name "${GRASPGEN_CONTAINER}" \
        --runtime nvidia \
        --gpus all \
        --ipc=host \
        --ulimit memlock=-1 \
        --ulimit stack=67108864 \
        --restart unless-stopped \
        -p "0.0.0.0:${GRASPGEN_PORT}:8768" \
        -v "${MODELS_DIR}/GraspGenModels:/models/GraspGenModels:ro" \
        -e GRASPGEN_CONFIG="/models/GraspGenModels/checkpoints/graspgen_franka_panda.yml" \
        thor-graspgen:latest
    echo "[start_all] Started ${GRASPGEN_CONTAINER} on :${GRASPGEN_PORT}"
}

TARGET="${1:-all}"
case "${TARGET}" in
    qwen)
        start_qwen
        ;;
    graspgen)
        start_graspgen
        ;;
    all)
        start_qwen
        start_graspgen
        ;;
    *)
        echo "Usage: $0 [all|qwen|graspgen]"
        exit 2
        ;;
esac

docker ps --filter "name=thor-" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
