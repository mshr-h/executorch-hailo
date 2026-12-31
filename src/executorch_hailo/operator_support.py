# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Static Edge operator and boundary checks shared by planning and lowering."""

import operator

import torch
from executorch.exir.dim_order_utils import is_contiguous_dim_order
from torch.fx.passes.operator_support import OperatorSupportBase


def _boundary(value, dtype):
    if not isinstance(value, torch.Tensor) or value.dtype != dtype or value.device.type != "cpu":
        raise ValueError(f"Expected CPU {dtype} tensors")
    if any(type(d) is not int or d <= 0 for d in value.shape):
        raise ValueError("Expected static positive tensor dimensions")
    if not value.is_contiguous() or not is_contiguous_dim_order(value):
        raise ValueError(
            "Expected contiguous tensors in logical dimension order at Hailo boundaries"
        )
    return tuple(value.shape)


def _shape(value):
    shape = _boundary(value, torch.float32)
    if len(shape) not in (2, 4) or shape[0] != 1:
        raise ValueError("Expected static NC or NCHW with batch 1")
    return shape


def _target(node):
    return getattr(node.target, "_op", node.target)


_SUPPORTED = frozenset(
    {
        "aten.convolution.default",
        "aten._native_batch_norm_legit_no_training.default",
        "aten.relu.default",
        "aten.max_pool2d_with_indices.default",
        "aten.add.Tensor",
        "aten.mean.dim",
        "aten.view_copy.default",
        "aten.permute_copy.default",
        "aten.addmm.default",
        "aten.hardtanh.default",
        "aten.sigmoid.default",
        "aten.mul.Tensor",
        "aten.slice_copy.Tensor",
        "aten.cat.default",
        "aten.upsample_nearest2d.vec",
    }
)


class HailoOperatorSupport(OperatorSupportBase):
    """Return an exclusion reason for unsupported Edge operations, or None."""

    def reason(self, node):
        if node.op != "call_function":
            return "not a call"
        if node.target is operator.getitem:
            base, index = node.args
            if (
                not isinstance(base, torch.fx.Node)
                or not isinstance(base.meta.get("val"), (list, tuple))
                or index != 0
            ):
                return "unsupported tuple projection"
            if reason := self.reason(base):
                return reason
        elif str(_target(node)) not in _SUPPORTED:
            return "operator outside the Hailo allowlist"
        val = node.meta.get("val")
        if isinstance(val, (list, tuple)):
            if not val or any(
                u.target is not operator.getitem or u.args[1] != 0 for u in node.users
            ):
                return "requires a single tensor result"
            val = val[0]
        if (
            not isinstance(val, torch.Tensor)
            or val.dtype != torch.float32
            or val.device.type != "cpu"
        ):
            return "expected CPU float32"
        if any(type(d) is not int or d < 1 for d in val.shape):
            return "dynamic or empty tensor"
        if str(_target(node)) == "aten.convolution.default" and (node.args[6] or val.ndim != 4):
            return "expected non-transposed 2D convolution"
        return None

    def is_node_supported(self, submodules, node):
        return self.reason(node) is None
