# src/__init__.py
import torch as _torch

_orig_load = _torch.load


def _safe_load(*a, **k):
    """兼容老库: 默认 weights_only=False（权重文件来自可信来源）"""
    k.setdefault("weights_only", False)
    return _orig_load(*a, **k)


_torch.load = _safe_load