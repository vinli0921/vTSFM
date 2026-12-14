# Copyright 2026 vTSFM contributors
# SPDX-License-Identifier: Apache-2.0
#
# Recurrence derived from Google TimesFM's Torch update_running_stats
# (Copyright 2025 Google LLC, Apache-2.0). See THIRD_PARTY_NOTICES.md.
"""Compute experimental FP32 patch statistics on the A100 (issue #111).

The W3 test uses up to four series with 64 patches each. The long-context
W5 test uses 16 series with 224 patches each. Packing both signs doubles
the row count. One warp per row processes the patches in the native FP32
order. Supply the native prefill inputs and masks. Check parity on the
pinned GPU and software versions.
"""

import torch
import triton
import triton.language as tl
from timesfm.torch.util import DecodeCache, revin

from .patch_statistics_config import EAGER_PATCH_GEOMETRIES


# (Physical rows after sign packing, patches per row, values per patch).
PACKED_PATCH_SHAPES = tuple((rows, width // 32, 32) for rows, width in EAGER_PATCH_GEOMETRIES)


@triton.jit
def _running_statistics(inputs, masks, means, stds, final_counts, PATCHES: tl.constexpr, STORE_COUNTS: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    count = tl.full((), 0, tl.float32)
    mean = tl.full((), 0, tl.float32)
    std = tl.full((), 0, tl.float32)
    for patch in range(PATCHES):
        offset = (row * PATCHES + patch) * 32 + lane
        values = tl.load(inputs + offset)
        valid = (tl.load(masks + offset) == 0).to(tl.float32)
        # Match the descending shuffle order of the pinned CUDA sum for 32 samples.
        # Round to FP32 between reductions.
        patch_count = tl.sum(valid, 0)
        patch_safe_count = tl.where(patch_count == 0, 1.0, patch_count)
        patch_mean = tl.div_rn(tl.sum(values * valid, 0), patch_safe_count)
        patch_mean = tl.where(patch_count == 0, 0.0, patch_mean)
        centered = values - patch_mean
        patch_var = tl.div_rn(tl.sum((centered * centered) * valid, 0), patch_safe_count)
        patch_std = tl.sqrt_rn(tl.where(patch_count == 0, 0.0, patch_var))

        next_count = count + patch_count
        safe_count = tl.where(next_count == 0, 1.0, next_count)
        next_mean = tl.div_rn(count * mean + patch_count * patch_mean, safe_count)
        next_mean = tl.where(next_count == 0, 0.0, next_mean)
        previous_delta = mean - next_mean
        patch_delta = patch_mean - next_mean
        term1 = count * (std * std)
        term2 = patch_count * (patch_std * patch_std)
        term3 = count * (previous_delta * previous_delta)
        term4 = patch_count * (patch_delta * patch_delta)
        next_var = tl.div_rn(((term1 + term2) + term3) + term4, safe_count)
        next_var = tl.where(next_count == 0, 0.0, next_var)
        count, mean, std = next_count, next_mean, tl.sqrt_rn(tl.maximum(next_var, 0.0))
        tl.store(means + row * PATCHES + patch, mean)
        tl.store(stds + row * PATCHES + patch, std)
    if STORE_COUNTS:
        tl.store(final_counts + row, count)


def fused_patch_statistics(inputs, masks, *, return_final_count=False):
    """Return FP32 running means and standard deviations of shape ``[rows, patches]``.

    If requested, also return the final count for each row as a ``[rows]`` tensor.
    """
    if (tuple(inputs.shape) not in PACKED_PATCH_SHAPES or masks.shape != inputs.shape
            or inputs.device.type != 'cuda' or masks.device != inputs.device
            or inputs.dtype != torch.float32 or masks.dtype != torch.bool
            or not inputs.is_contiguous() or not masks.is_contiguous()):
        raise ValueError('Fused patch statistics require contiguous CUDA FP32 values and bool masks '
                         'with shape [2/4/6/8,64,32] or [32,224,32]')
    rows, patches = inputs.shape[:2]
    means = torch.empty(inputs.shape[:2], dtype=inputs.dtype, device=inputs.device)
    stds = torch.empty_like(means)
    count = means.new_empty((rows,)) if return_final_count else None
    _running_statistics[(rows,)](inputs, masks, means, stds, count, patches, return_final_count,
                                 num_warps=1, enable_fp_fusion=False)
    if return_final_count:
        return means, stds, count
    return means, stds


@torch.inference_mode()
def warm_eager_patch_statistics(device):
    for shape in PACKED_PATCH_SHAPES:
        inputs = torch.zeros(shape, device=device, dtype=torch.float32)
        masks = torch.zeros(shape, device=device, dtype=torch.bool)
        fused_patch_statistics(inputs, masks, return_final_count=True)
    torch.cuda.synchronize(device)


def eager_prefill_quantiles(model, context, padding, horizon):
    """Decode packed CUDA FP32 inputs of shape ``[rows, time]`` with a boolean padding mask.

    Run prefill only. Return the point and spread quantiles for the last
    context patch. Each result has shape ``[rows, horizon, 9]``.
    The cache layout and neural forward pass follow the
    pinned Google TimesFM Torch decode (Copyright 2025 Google LLC, Apache-2.0).
    """
    rows, width = context.shape
    patches = width // model.p
    inputs = context.reshape(rows, patches, model.p)
    masks = padding.reshape_as(inputs)
    means, stds, _ = fused_patch_statistics(inputs, masks, return_final_count=True)
    caches = [
        DecodeCache(
            next_index=context.new_zeros(rows, dtype=torch.int32),
            num_masked=context.new_zeros(rows, dtype=torch.int32),
            key=context.new_zeros((rows, patches, model.h, model.hd)),
            value=context.new_zeros((rows, patches, model.h, model.hd)),
        )
        for _ in range(model.x)
    ]
    normalized = torch.where(masks, 0.0, revin(inputs, means, stds, reverse=False))
    (_, _, point, spread), _ = model(normalized, masks, caches)
    point = revin(point, means, stds, reverse=True).reshape(rows, patches, model.o, model.q)
    spread = revin(spread, means, stds, reverse=True).reshape(rows, patches, model.os, model.q)
    return point[:, -1, :horizon, 1:], spread[:, -1, :horizon, 1:]
