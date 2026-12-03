"""Pure-PyTorch CUDA drop-in for torch_scatter.segment_csr used by PTv3."""

from __future__ import annotations

import torch


def segment_csr(
    src: torch.Tensor,
    indptr: torch.Tensor,
    out: torch.Tensor | None = None,
    reduce: str = "sum",
) -> torch.Tensor:
    """Segmented CSR reduction matching torch_scatter.segment_csr semantics."""
    num_segments = int(indptr.shape[0]) - 1
    out_shape = (num_segments,) + tuple(src.shape[1:])
    if out is None:
        out = src.new_zeros(out_shape)

    if num_segments == 0 or src.shape[0] == 0:
        return out

    counts = (indptr[1:] - indptr[:-1]).to(torch.long)
    seg_ids = torch.repeat_interleave(
        torch.arange(num_segments, device=src.device, dtype=torch.long),
        counts,
    )
    if seg_ids.numel() == 0:
        return out

    # Broadcast segment ids to match src shape.
    view_shape = (seg_ids.shape[0],) + (1,) * (src.ndim - 1)
    idx = seg_ids.view(view_shape).expand_as(src)

    reduce_map = {
        "sum": "sum",
        "add": "sum",
        "mean": "mean",
        "max": "amax",
        "amax": "amax",
        "min": "amin",
        "amin": "amin",
    }
    if reduce not in reduce_map:
        raise ValueError(f"Unsupported reduce='{reduce}' in segment_csr shim")

    out.scatter_reduce_(0, idx, src, reduce=reduce_map[reduce], include_self=False)
    return out


__all__ = ["segment_csr"]
