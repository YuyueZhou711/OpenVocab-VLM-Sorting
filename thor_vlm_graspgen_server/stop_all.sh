#!/usr/bin/env bash
set -euo pipefail

# Stop Qwen3.5-9B (:8767) and GraspGen (:8768) containers without touching :8000/:8765/:8766.
docker rm -f thor-qwen35-vl thor-graspgen 2>/dev/null || true
echo "[stop_all] Stopped thor-qwen35-vl and thor-graspgen."
