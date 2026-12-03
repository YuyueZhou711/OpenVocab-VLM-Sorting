"""Pure-PyTorch CUDA drop-in for spconv.pytorch (SparseConvTensor + SubMConv3d).

Exact weight-layout & mathematical parity with spconv 2.x NDHWC SubMConv3d
for aarch64 / CUDA 13 / Blackwell sm_110 (Jetson Thor) where upstream spconv
provides no aarch64 wheels.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from . import modules
from .modules import SparseModule


def _to_3tuple(v: int | tuple[int, int, int] | list[int]) -> tuple[int, int, int]:
    if isinstance(v, int):
        return (v, v, v)
    t = tuple(int(x) for x in v)
    assert len(t) == 3, f"Expected 3-tuple, got {v}"
    return t  # type: ignore[return-value]


class SparseConvTensor:
    def __init__(
        self,
        features: torch.Tensor,
        indices: torch.Tensor,
        spatial_shape: list[int] | tuple[int, ...],
        batch_size: int,
        indice_dict: dict[str, Any] | None = None,
    ) -> None:
        self.features = features
        self.indices = indices
        self.spatial_shape = [int(x) for x in spatial_shape]
        self.batch_size = int(batch_size)
        self.indice_dict: dict[str, Any] = {} if indice_dict is None else indice_dict

    def replace_feature(self, feature: torch.Tensor) -> "SparseConvTensor":
        return SparseConvTensor(
            features=feature,
            indices=self.indices,
            spatial_shape=self.spatial_shape,
            batch_size=self.batch_size,
            indice_dict=self.indice_dict,
        )


def _pack_coords_int64(indices: torch.Tensor) -> torch.Tensor:
    """Pack int32 (N, 4) [b, z, y, x] into unique int64 keys (supports coords up to +/- 16383)."""
    idx = indices.to(torch.int64)
    # Offset spatial coords by 16384 so negative neighbor probes remain non-negative.
    b = idx[:, 0]
    z = idx[:, 1] + 16384
    y = idx[:, 2] + 16384
    x = idx[:, 3] + 16384
    return (b << 45) | (z << 30) | (y << 15) | x


def _build_subm_rulebook(
    indices: torch.Tensor,
    kernel_size: tuple[int, int, int],
    dilation: tuple[int, int, int] = (1, 1, 1),
) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
    """Precompute active (k_flat, out_idx, in_idx) pairs for SubMConv3d on GPU.

    Matches spconv 2.x cross-correlation convention:
    weight shape is (out_channels, kD, kH, kW, in_channels) where
    k_flat = d * (kH * kW) + h * kW + w, and output voxel p reads input voxel
    p + ((d - kD//2)*dilD, (h - kH//2)*dilH, (w - kW//2)*dilW).
    """
    n = indices.shape[0]
    device = indices.device
    if n == 0:
        return []

    keys = _pack_coords_int64(indices)
    sorted_keys, sort_order = torch.sort(keys)

    kd, kh, kw = kernel_size
    dd, dh, dw = dilation
    cd, ch, cw = kd // 2, kh // 2, kw // 2
    center_k = cd * (kh * kw) + ch * kw + cw

    # Generate all kernel offsets (K, 3) on device.
    offsets: list[tuple[int, int, int, int]] = []
    for d in range(kd):
        for h in range(kh):
            for w in range(kw):
                k_flat = d * (kh * kw) + h * kw + w
                offsets.append((k_flat, (d - cd) * dd, (h - ch) * dh, (w - cw) * dw))

    # Vectorized probe across all non-center offsets in one searchsorted batch.
    all_idx = torch.arange(n, device=device, dtype=torch.long)
    rulebook: list[tuple[int, torch.Tensor, torch.Tensor]] = [(center_k, all_idx, all_idx)]

    non_center = [o for o in offsets if o[0] != center_k]
    if not non_center:
        return rulebook

    off_tensor = torch.tensor(
        [[0, dz, dy, dx] for (_, dz, dy, dx) in non_center],
        device=device,
        dtype=torch.int64,
    )  # (K-1, 4)

    # Neighbor keys: (K-1, N)
    base_idx = indices.to(torch.int64)  # (N, 4)
    nbr_coords = base_idx.unsqueeze(0) + off_tensor.unsqueeze(1)  # (K-1, N, 4)
    nbr_keys = _pack_coords_int64(nbr_coords.reshape(-1, 4)).view(len(non_center), n)

    pos = torch.searchsorted(sorted_keys, nbr_keys)
    pos_clamped = pos.clamp(max=n - 1)
    matched = sorted_keys[pos_clamped] == nbr_keys
    in_indices_all = sort_order[pos_clamped]

    for i, (k_flat, _dz, _dy, _dx) in enumerate(non_center):
        m = matched[i]
        if bool(m.any().item()):
            out_i = torch.nonzero(m, as_tuple=False).squeeze(1)
            in_i = in_indices_all[i, out_i]
            rulebook.append((k_flat, out_i, in_i))

    return rulebook


class SubMConv3d(SparseModule):
    """Exact spconv 2.x SubMConv3d weight layout: (out_channels, kD, kH, kW, in_channels)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        dilation: int | tuple[int, int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        indice_key: str | None = None,
        **_kwargs: Any,
    ) -> None:
        super().__init__()
        if groups != 1:
            raise NotImplementedError(f"SubMConv3d shim currently supports groups=1, got {groups}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _to_3tuple(kernel_size)
        self.stride = _to_3tuple(stride)
        self.padding = _to_3tuple(padding)
        self.dilation = _to_3tuple(dilation)
        self.indice_key = indice_key

        kd, kh, kw = self.kernel_size
        self.weight = nn.Parameter(
            torch.empty(self.out_channels, kd, kh, kw, self.in_channels)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        n = self.in_channels * self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2]
        stdv = 1.0 / math.sqrt(n)
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        features = x.features
        indices = x.indices
        n = features.shape[0]
        if n == 0:
            out_feat = features.new_zeros((0, self.out_channels))
            return x.replace_feature(out_feat)

        cache_key = None
        if self.indice_key is not None:
            cache_key = (self.indice_key, self.kernel_size, self.dilation, int(indices.data_ptr()), n)
            rulebook = x.indice_dict.get(cache_key)
        else:
            rulebook = None

        if rulebook is None:
            rulebook = _build_subm_rulebook(indices, self.kernel_size, self.dilation)
            if cache_key is not None:
                x.indice_dict[cache_key] = rulebook

        # Reshape weights: (out_c, K, in_c) -> (K, in_c, out_c)
        k_vol = self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2]
        w_flat = self.weight.reshape(self.out_channels, k_vol, self.in_channels).permute(1, 2, 0).contiguous()

        # Center offset (identity mapping) initializes output directly.
        center_k, _, _ = rulebook[0]
        out_feat = torch.matmul(features, w_flat[center_k])
        if self.bias is not None:
            out_feat = out_feat + self.bias

        for k_flat, out_i, in_i in rulebook[1:]:
            contrib = torch.matmul(features[in_i], w_flat[k_flat])
            out_feat.index_add_(0, out_i, contrib)

        return x.replace_feature(out_feat)


__all__ = ["SparseConvTensor", "SparseModule", "SubMConv3d", "modules"]
