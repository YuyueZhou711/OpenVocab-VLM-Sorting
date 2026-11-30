#!/usr/bin/env bash
set -euo pipefail

source "${HOME}/robodojo_env.sh"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SAM3_HOST="${SAM3_HOST:-0.0.0.0}"
export SAM3_PORT="${SAM3_PORT:-8765}"
export SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-/home/nextform/PyRUA/PyRUA-Lean/integrations/xpolicylab/PyRUA_Lean/checkpoints/sam3.pt}"

exec /home/nextform/venvs/pyrualean/bin/python "${SCRIPT_DIR}/server.py"
