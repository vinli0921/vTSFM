"""BF16 projections and attention for the pinned TimesFM decoder."""

from functools import partial

import torch


def _attention(fn, query, key, value, mask=None):
    # The upstream decoder allocates FP32 caches and updates them in place.
    return fn(query.bfloat16(), key.bfloat16(), value.bfloat16(), mask=mask)


def _input_bf16(module, args):
    return (args[0].bfloat16(),)


def _input_fp32(module, args):
    return (args[0].float(),)


def _output_bf16(module, args, output):
    return output.bfloat16()


def _output_fp32(module, args, output):
    return output.float()


def prepare_native_bf16(model):
    """Keep statistics, rotary math, normalization and forecast feedback in FP32."""
    if getattr(model, '_vtsfm_native_bf16', False):
        raise ValueError('TimesFM native BF16 is already configured')
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.bfloat16()

    handles = [
        model.tokenizer.register_forward_pre_hook(_input_bf16),
        model.output_projection_point.register_forward_hook(_output_fp32),
        model.output_projection_quantiles.register_forward_hook(_output_fp32),
    ]
    for layer in model.stacked_xf:
        # Native rotary operations promote queries and keys to FP32 before QK normalization.
        for norm in (layer.pre_attn_ln, layer.post_attn_ln, layer.pre_ff_ln, layer.post_ff_ln):
            handles.append(norm.register_forward_pre_hook(_input_fp32))
            handles.append(norm.register_forward_hook(_output_bf16))
        layer.attn.attention_fn = partial(_attention, layer.attn.attention_fn)
    model._vtsfm_native_bf16 = True
    return handles
