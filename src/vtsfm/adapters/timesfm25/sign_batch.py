"""Preserve TimesFM request geometry while attention processes both signs."""

from contextvars import ContextVar

import torch


# Pattern rewrites can change rounding even when the model runs both signs
# independently. The adapter owns the CUDA Graph buffers.
WIDER_INDUCTOR_OPTIONS = {'pattern_matcher': False, 'triton.cudagraphs': False}


def request_statistics(values, rows):
    """Keep the native reduction order even when requests share a batch."""
    if not rows or len(rows) == 1:
        return values.mean(dim=-1, keepdim=True), values.std(dim=-1, keepdim=True)
    chunks = values.split(rows)
    return (torch.cat([x.mean(dim=-1, keepdim=True) for x in chunks]),
            torch.cat([x.std(dim=-1, keepdim=True) for x in chunks]))


def install_split_linear(model):
    """Keep native batch sizes for projections and small hidden-state reductions."""
    from timesfm.torch.normalization import RMSNorm

    active_rows = ContextVar('timesfm_split_linear_rows', default=())

    def wrap(forward, *, small_blocks_only=False):
        def split_forward(inputs):
            rows = active_rows.get()
            if not rows or (small_blocks_only and (min(rows) >= 4 or inputs.shape[1] != model.m)):
                return forward(inputs)
            if len(rows) == 1:
                n = rows[0]
                return torch.cat((forward(inputs[:n]), forward(inputs[n:])))
            return torch.cat([forward(chunk) for chunk in inputs.split(rows * 2)])

        return split_forward

    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = wrap(module.forward)
        elif isinstance(module, RMSNorm) and module.num_features == model.md:
            # Packing can change FP32 reduction order for 1–3 series with four
            # patches, both at 128-point prefill and at each continuation.
            module.forward = wrap(module.forward, small_blocks_only=True)
    return active_rows


def native_arithmetic(model):
    """Keep native reductions, rotations and nonlinear functions during compilation."""
    from timesfm.torch.normalization import RMSNorm
    from timesfm.torch.transformer import MultiHeadAttention

    native_calls = []
    for module in model.modules():
        if isinstance(module, (RMSNorm, torch.nn.ReLU, torch.nn.SiLU, torch.nn.GELU)):
            native_calls.append((module, 'forward'))
        if isinstance(module, MultiHeadAttention):
            native_calls.append((module, 'attention_fn'))
            if module.use_rotary_position_embeddings:
                native_calls.append((module.rotary_position_embedding, 'forward'))
            if module.use_per_dim_scale:
                native_calls.append((module.per_dim_scale, 'forward'))
    return native_calls
