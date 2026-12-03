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

# Lock NGC PyTorch / torchvision / numpy so pip never replaces the sm_110 CUDA 13.2 build.
RUN python3 -c "import importlib.metadata as m; \
pkgs = ['torch', 'torchvision', 'numpy']; \
lines = [f'{p}=={m.version(p)}' for p in pkgs]; \
open('/tmp/ngc-constraints.txt', 'w').write('\n'.join(lines) + '\n'); \
print('\n'.join(lines))"

# Install inference dependencies for NVlabs/GraspGen + FastAPI HTTP server.
RUN pip install -c /tmp/ngc-constraints.txt \
    "omegaconf>=2.3.0" \
    "hydra-core>=1.3.2" \
    "trimesh>=4.4.0" \
    "yourdfpy>=0.0.56" \
    "diffusers>=0.25.0" \
    "timm>=1.0.15" \
    "tensordict>=0.5.0" \
    "addict>=2.4.0" \
    "einops>=0.7.0" \
    "h5py>=3.10.0" \
    "scikit-learn>=1.4.0" \
    "pyyaml>=6.0" \
    "tqdm>=4.66.0" \
    "opencv-python-headless>=4.9.0" \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.32.0" \
    "pydantic>=2.7.0" \
    "pillow>=10.0.0" \
    "pyzmq>=26.0.0" \
    "msgpack>=1.0.8" \
    "msgpack-numpy>=0.4.8" \
    "huggingface_hub>=0.25.0" \
    "webdataset>=0.2.86"

# Copy NVlabs/GraspGen source and compile pointnet2_ops natively for Jetson Thor (sm_110).
WORKDIR /opt/GraspGen
COPY GraspGen /opt/GraspGen

RUN export CC=/usr/bin/gcc \
    && export CXX=/usr/bin/g++ \
    && export CUDAHOSTCXX=/usr/bin/g++ \
    && export TORCH_CUDA_ARCH_LIST="11.0" \
    && cd /opt/GraspGen/pointnet2_ops \
    && pip install --no-build-isolation --no-deps .

# Install GraspGen package itself without touching pinned x86/old torch deps.
RUN pip install --no-build-isolation --no-deps -e /opt/GraspGen

# Install pure-PyTorch CUDA shims for spconv (SubMConv3d) & torch_scatter (segment_csr)
# into site-packages so PTv3 runs natively on aarch64 + CUDA 13.2 + sm_110.
COPY thor_shims /opt/thor_shims
RUN python3 -c "import site, shutil, os; \
sp = site.getsitepackages()[0]; \
shutil.copytree('/opt/thor_shims/spconv', os.path.join(sp, 'spconv'), dirs_exist_ok=True); \
shutil.copytree('/opt/thor_shims/torch_scatter', os.path.join(sp, 'torch_scatter'), dirs_exist_ok=True); \
print('Installed thor_shims into', sp)"

# Additional lightweight dataset/vis utilities imported at module top-level by grasp_gen.
RUN pip install -c /tmp/ngc-constraints.txt --ignore-installed PyYAML imageio meshcat

# Verify core imports & native pointnet2_ops extension load cleanly.
RUN python3 -c "import torch, spconv.pytorch as spconv, torch_scatter, pointnet2_ops._ext; \
from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg; \
from grasp_gen.utils.point_cloud_utils import filter_colliding_grasps_fast; \
assert 'nv' in torch.__version__, f'Unexpected torch: {torch.__version__}'; \
print('Verified GraspGen + pointnet2_ops + shims on torch', torch.__version__)"

WORKDIR /app
COPY server.py /app/server.py

ENV GRASPGEN_CONFIG="/models/GraspGenModels/checkpoints/graspgen_franka_panda.yml" \
    GRASPGEN_HOST="0.0.0.0" \
    GRASPGEN_PORT="8768"

EXPOSE 8768

CMD ["python3", "/app/server.py"]
