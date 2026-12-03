from __future__ import annotations

import torch.nn as nn


class SparseModule(nn.Module):
    """Base marker class matching spconv.pytorch.modules.SparseModule."""


def is_spconv_module(module: nn.Module) -> bool:
    return isinstance(module, SparseModule)
