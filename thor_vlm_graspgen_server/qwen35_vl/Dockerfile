FROM nvcr.io/nvidia/pytorch:26.05-py3

ARG HTTP_PROXY=""
ARG HTTPS_PROXY=""
ENV http_proxy=${HTTP_PROXY} \
    https_proxy=${HTTPS_PROXY} \
    HTTP_PROXY=${HTTP_PROXY} \
    HTTPS_PROXY=${HTTPS_PROXY} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Lock NGC PyTorch / torchvision so pip never replaces the sm_110 CUDA 13.2 build.
RUN python3 -c "import importlib.metadata as m; \
pkgs = ['torch', 'torchvision', 'numpy']; \
lines = [f'{p}=={m.version(p)}' for p in pkgs]; \
open('/tmp/ngc-constraints.txt', 'w').write('\n'.join(lines) + '\n'); \
print('\n'.join(lines))"

# Install latest transformers (with qwen3_5 support), accelerate, qwen-vl-utils, and FastAPI stack.
RUN pip install -c /tmp/ngc-constraints.txt \
    "transformers>=4.57.0" \
    "accelerate>=1.0.0" \
    "qwen-vl-utils>=0.0.10" \
    "huggingface_hub>=0.28.0" \
    "safetensors>=0.4.5" \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.32.0" \
    "pydantic>=2.7.0" \
    "pillow>=10.0.0" \
    "sentencepiece" \
    "einops" \
 && python3 -c "import torch, transformers; \
    assert 'nv' in torch.__version__, f'Unexpected torch: {torch.__version__}'; \
    print('Verified torch:', torch.__version__, 'transformers:', transformers.__version__); \
    from transformers import AutoProcessor, AutoModelForImageTextToText; \
    print('AutoModelForImageTextToText OK')"

WORKDIR /app
COPY server.py /app/server.py

ENV QWEN_MODEL_PATH="/models/Qwen3.5-9B" \
    QWEN_HOST="0.0.0.0" \
    QWEN_PORT="8767" \
    QWEN_DEFAULT_ENABLE_THINKING="0" \
    QWEN_MAX_IMAGE_PIXELS="1048576"

EXPOSE 8767

CMD ["python3", "/app/server.py"]
