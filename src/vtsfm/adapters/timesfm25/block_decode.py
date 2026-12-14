# Copyright 2026 vTSFM contributors
#
# The forward functions below are derived from Google LLC's TimesFM 2.5 Torch
# implementation (Copyright 2025 Google LLC), licensed under Apache-2.0.
# https://github.com/google-research/timesfm/tree/e51928e27119cb17bebc005be2696b75e0a9e688
# See the repository LICENSE.
"""Decode TimesFM blocks in batches with a separate KV cache for each request.

Batch the tokenizer, QKV projections, RoPE, normalization, MLP, output
projection and forecast heads. Even a single request batches both signs.
Compute masks, positions and counts once per forward pass for all layers.

Each request updates its cache in place. For eligible CUDA FP32 caches of
equal width, one kernel per layer appends new patches and gathers K/V for
attention. Other paths concatenate K/V temporarily or run attention separately.
The temporary buffers never replace the original caches.

The caller controls inference mode and request lifetimes. The model methods
and weights stay unchanged. Call ``validate_block_decode_source`` once in the
stepper constructor.
"""

import hashlib
import inspect
import textwrap

import torch
from timesfm.torch.transformer import make_attn_mask


_PINNED_FORWARD_SHA256 = {
    'model': '357dc38ec0baac7984d0607f632ba68de0cf9d66c30adee2856e2d0efdae1abc',
    'transformer': '6f1cdfc64dd87b553003570edcce91e4c38348e12677856c9e390052820e9a67',
    'attention': 'd254502e9ad38240496e2915172865be8c5db45eaaa5366e3a6a5ebf6b2c39e3',
}


def validate_block_decode_source(model):
    """Check the source of each native forward method against the pinned version.

    Inspect the class because execution policies can wrap individual instances.
    """
    methods = [('model', type(model).forward)]
    for layer in model.stacked_xf:
        methods.extend((('transformer', type(layer).forward),
                        ('attention', type(layer.attn).forward)))
    checked = set()
    for name, method in methods:
        if (name, method) in checked:
            continue
        checked.add((name, method))
        try:
            source = textwrap.dedent(inspect.getsource(method)).strip()
        except (OSError, TypeError) as error:
            raise ValueError(f'Cannot verify pinned TimesFM {name}.forward source') from error
        if hashlib.sha256(source.encode()).hexdigest() != _PINNED_FORWARD_SHA256[name]:
            raise ValueError(f'Block decoding requires the pinned TimesFM {name}.forward source')


def _decode_groups(model, inputs, masks, cache_groups, positions, *, prefill=False):
    """Check row counts and write positions on the CPU before updating any cache."""
    if (inputs.ndim != 3 or inputs.shape[1] < 1 or inputs.shape[2] != model.p
            or (not prefill and inputs.shape[1] != model.m) or masks.shape != inputs.shape):
        if prefill:
            raise ValueError('Prefill requires [rows,positive patches,32] inputs and matching masks')
        raise ValueError('Block decode requires [rows,4,32] inputs and matching masks')
    if not cache_groups or len(cache_groups) != len(positions):
        raise ValueError('Block decode needs one CPU position per nonempty cache group')
    groups, cursor = [], 0
    for caches, position in zip(cache_groups, positions, strict=True):
        if type(position) is not int or position < 0 or len(caches) != model.x:
            raise ValueError('Block cache groups need nonnegative integer positions and every layer')
        # All layers use the same row count and capacity for this request.
        # The dtype, device and cache owner stay fixed across blocks.
        rows, capacity = caches[0].key.shape[:2]
        if rows < 1 or position + inputs.shape[1] > capacity:
            raise ValueError('Block cache request rows or write capacity are invalid')
        if any(cache.key.shape[:2] != (rows, capacity) for cache in caches[1:]):
            raise ValueError('Block layer caches must share request rows and capacity')
        groups.append((slice(cursor, cursor + rows), caches, position))
        cursor += rows
    if cursor != inputs.shape[0]:
        raise ValueError('Block cache group rows must exactly partition the neural batch')
    return groups


def _decode_positions(inputs, masks, groups):
    """Compute positions for all layers from the counters in layer zero.

    Each layer has its own counters. Their values match because all layers
    start at the same position, use the same masks and advance once per call.
    """
    n_patches = inputs.shape[1]
    next_index = torch.cat([caches[0].next_index for _, caches, _ in groups]).clone()
    num_masked = (torch.sum(masks[..., -1].to(torch.int32), dim=-1)
                  + torch.cat([caches[0].num_masked for _, caches, _ in groups]))
    position = (torch.arange(n_patches, device=inputs.device)[None, :]
                + next_index[:, None] - num_masked[:, None])
    return position, num_masked, next_index


def _decode_metadata(inputs, masks, groups):
    """Build a dense causal mask for each request once per forward pass."""
    n_patches = inputs.shape[1]
    position, num_masked, next_index = _decode_positions(inputs, masks, groups)
    attn_masks = [make_attn_mask(
        query_length=n_patches,
        num_all_masked_kv=num_masked[section],
        query_index_offset=next_index[section],
        kv_length=caches[0].value.shape[1],
    ) for section, caches, _ in groups]
    return position, num_masked, attn_masks


def _attention_forward(attention, inputs_q, groups, layer_index, position, num_masked, attn_masks,
                       batched_mask, attention_backend=None, attention_state=None,
                       cache_pack=None, defer_counters=False):
    # Preserve the operation order in the pinned MultiHeadAttention.forward.
    b, n_patches, _ = inputs_q.shape

    if attention.fuse_qkv:
        qkv = attention.qkv_proj(inputs_q)
        query, key, value = torch.chunk(qkv, 3, dim=-1)
        query = query.view(b, n_patches, attention.num_heads, attention.head_dim)
        key = key.view(b, n_patches, attention.num_heads, attention.head_dim)
        value = value.view(b, n_patches, attention.num_heads, attention.head_dim)
    else:
        query = attention.query(inputs_q).view(b, n_patches, attention.num_heads, attention.head_dim)
        key = attention.key(inputs_q).view(b, n_patches, attention.num_heads, attention.head_dim)
        value = attention.value(inputs_q).view(b, n_patches, attention.num_heads, attention.head_dim)

    if attention.use_rotary_position_embeddings:
        query = attention.rotary_position_embedding(query, position)
        key = attention.rotary_position_embedding(key, position)

    query = attention.query_ln(query)
    key = attention.key_ln(key)

    if attention.use_per_dim_scale:
        query = attention.per_dim_scale(query)

    if attention_backend is not None:
        # The backend handles only cache writes and attention.
        x = attention_backend.attend(layer_index, query, key, value, attention_state)
        for section, caches, _ in groups:
            caches[layer_index].next_index += n_patches
            caches[layer_index].num_masked = num_masked[section].clone()
    elif cache_pack is not None:
        key, value = cache_pack.append_and_pack(layer_index, key, value)
        x = attention.attention_fn(query, key, value, mask=batched_mask)
    else:
        for section, caches, start in groups:
            cache = caches[layer_index]
            stop = start + n_patches
            # Python indices avoid a CUDA scalar read. Copy only the new patches.
            cache.key[:, start:stop].copy_(key[section])
            cache.value[:, start:stop].copy_(value[section])
            if not defer_counters:
                cache.next_index += n_patches
                cache.num_masked = num_masked[section].clone()

        if batched_mask is not None:
            # Keep the full cache width and each row's mask. The temporary
            # tensors combine rows for attention and need no copy back.
            key = torch.cat([caches[layer_index].key for _, caches, _ in groups])
            value = torch.cat([caches[layer_index].value for _, caches, _ in groups])
            x = attention.attention_fn(query, key, value, mask=batched_mask)
        else:
            attended = [attention.attention_fn(
                query[section], caches[layer_index].key, caches[layer_index].value, mask=attn_mask,
            ) for (section, caches, _), attn_mask in zip(groups, attn_masks, strict=True)]
            x = torch.cat(attended, dim=0)
    x = x.reshape(b, n_patches, attention.in_features)
    out = attention.out(x)
    return out


def _transformer_forward(layer, input_embeddings, groups, layer_index, position, num_masked, attn_masks,
                         batched_mask, attention_backend=None, attention_state=None,
                         cache_pack=None, defer_counters=False):
    # Preserve Transformer.forward's norm, residual and feedforward expressions.
    attn_output = _attention_forward(
        layer.attn, layer.pre_attn_ln(input_embeddings), groups, layer_index,
        position, num_masked, attn_masks, batched_mask, attention_backend, attention_state,
        cache_pack, defer_counters,
    )
    attn_output = layer.post_attn_ln(attn_output) + input_embeddings
    output_embeddings = (
        layer.post_ff_ln(layer.ff1(layer.activation(layer.ff0(layer.pre_ff_ln(attn_output)))))
        + attn_output
    )
    return output_embeddings


def block_decode_forward(model, inputs, masks, cache_groups, positions, *, attention_backend=None,
                         prefill=False, optimize_cache=True):
    """Process four input patches per row and update each request's cache in place.

    Supply FP32 inputs of shape ``[sum(request_rows), 4, 32]`` and matching
    boolean masks. Each ``cache_groups[request][layer]`` holds one layer's
    cache. Supply the physical write index in ``positions[request]`` as a
    Python integer to avoid reading a counter back from the GPU.

    Return ``((input_embeddings, output_embeddings, point, spread), cache_groups)``
    with the original cache objects.

    For graph capture, ``prefill=True`` accepts any fixed positive patch count.
    Standard serving uses upstream prefill. Set ``optimize_cache=False`` to
    keep the original cache writes, packing and counter updates for comparisons.

    An experimental attention backend must supply two methods. Before the forward pass,
    ``prepare(model, inputs, masks, cache_groups, positions)`` checks the shapes
    and returns ``(groups, position, num_masked, state)``. Each group contains
    ``(row_slice, layer_caches, physical_position)``. The counters keep their
    native meaning even when the dense K/V tensors are empty.

    ``attend(layer, q, k, v, state)`` receives Q/K/V tensors of shape
    ``[rows, patches, heads, head_dim]``. The caller normalizes Q and K
    after optional RoPE. Only Q can receive per-dimension scaling.
    V stays as projected. Return the same shape and leave the counters
    unchanged. The caller advances them.
    """
    cache_pack = None
    # Defer counter updates only when all layers can share one update.
    # Graph capture and experimental backends keep per-layer updates.
    defer_counters = (optimize_cache and attention_backend is None and not prefill
                      and (inputs.device.type != 'cuda' or not torch.cuda.is_current_stream_capturing()))
    if attention_backend is None:
        groups = _decode_groups(model, inputs, masks, cache_groups, positions, prefill=prefill)
        position, num_masked, attn_masks = _decode_metadata(inputs, masks, groups)
        capacity = groups[0][1][0].key.shape[1]
        batched_mask = (torch.cat(attn_masks) if all(
            caches[0].key.shape[1] == capacity for _, caches, _ in groups
        ) else None)
        attention_state = None
        if defer_counters and batched_mask is not None:
            from .decode_cache import prepare_decode_cache_pack

            cache_pack = prepare_decode_cache_pack(groups, inputs)
    else:
        groups, position, num_masked, attention_state = attention_backend.prepare(
            model, inputs, masks, cache_groups, positions)
        attn_masks = batched_mask = None
    tokenizer_inputs = torch.cat([inputs, masks.to(inputs.dtype)], dim=-1)
    input_embeddings = model.tokenizer(tokenizer_inputs)

    output_embeddings = input_embeddings
    for i, layer in enumerate(model.stacked_xf):
        output_embeddings = _transformer_forward(
            layer, output_embeddings, groups, i, position, num_masked, attn_masks, batched_mask,
            attention_backend, attention_state, cache_pack, defer_counters,
        )
    output_ts = model.output_projection_point(output_embeddings)
    output_quantile_spread = model.output_projection_quantiles(output_embeddings)

    if defer_counters:
        for section, caches, _ in groups:
            # Give each layer a separate slice so fallback calls can update it in place.
            next_index = caches[0].next_index.expand(len(caches), -1) + inputs.shape[1]
            masked = num_masked[section].repeat(len(caches), 1)
            for layer, cache in enumerate(caches):
                cache.next_index, cache.num_masked = next_index[layer], masked[layer]

    return (input_embeddings, output_embeddings, output_ts, output_quantile_spread), cache_groups
