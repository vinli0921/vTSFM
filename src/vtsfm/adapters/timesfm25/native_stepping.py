# Copyright 2026 vTSFM contributors
#
# Attention transformations are derived from Google LLC's TimesFM Torch code
# (Copyright 2025 Google LLC), Apache-2.0. Decoder progression remains in the
# existing TimesFMStepper. See repository LICENSE and google-research/timesfm.
"""Test TimesFM with vLLM's Triton attention and KV block manager (issue #14).

Use the manual harness for the stepper that patches attention. It requires a
dedicated model instance. The fixed-shape serving subclass passes the backend
explicitly and leaves the model's attention methods in place. Both paths keep
TimesFM normalization, transformer layers, output heads and forecast assembly.
"""

from functools import partial
from types import MethodType

import torch
from timesfm.torch.util import DecodeCache

from .paged_cache import PagedCacheArena
from .stepping import TimesFMStepper


_NO_FORWARD_OVERRIDE = object()


def _run_cleanups(actions, primary_error=None):
    """Run all cleanup actions and preserve the first error."""
    first_error = primary_error
    for action in actions:
        try:
            action()
        except BaseException as cleanup_error:
            if first_error is None:
                first_error = cleanup_error
            elif cleanup_error is not first_error:
                first_error.add_note(f'Additional paged TimesFM cleanup failure: {cleanup_error!r}')
    if primary_error is None and first_error is not None:
        raise first_error


class PagedTimesFMStepper(TimesFMStepper):
    """Store TimesFM K/V in leased pages and keep the original forecast state.

    Each series has a separate lease for each sign. Both signs share one
    attention call per layer and use separate KV storage. Each ``DecodeCache``
    holds only counters and empty K/V tensors. Thus ``state.cache_bytes``
    excludes the arena. Report ``arena.cache_bytes`` and
    ``arena.leased_cache_bytes`` separately. Use one CUDA stream for all work.
    """

    _arena_type = None
    _patch_attention = True

    def __init__(self, runtime, *, max_sequences=2, max_tokens=284):
        if not all(hasattr(TimesFMStepper, method)
                   for method in ('_prefill_passes', '_advance_passes', '_store', '_block_decode_forward')):
            raise ValueError('Native proof requires the recorded optimized stepper and attention seam')
        if getattr(runtime.model, '_vtsfm_paged_stepper_mode', None) is not None:
            raise ValueError('TimesFM model is already owned by a paged stepper')
        super().__init__(runtime)
        attentions = [layer.attn for layer in self.model.stacked_xf]
        if not all(attention.fuse_qkv and not attention.use_bias
                   and attention.use_rotary_position_embeddings and attention.use_per_dim_scale
                   for attention in attentions):
            raise ValueError('Native proof requires the pinned fused-QKV TimesFM attention')
        arena_type = self._arena_type or PagedCacheArena
        self.arena = arena_type(self.model.x, self.model.h, self.model.hd,
                               2 * max_sequences, max_tokens, streams=1,
                               device=next(self.model.parameters()).device)
        self._routes = {}
        self._active = None
        self._counter = 0
        self._original = []
        self._closed = False
        self.model._vtsfm_paged_stepper_mode = 'patched' if self._patch_attention else 'explicit'
        if not self._patch_attention:
            return
        try:
            for index, attention in enumerate(attentions):
                original = vars(attention).get('forward', _NO_FORWARD_OVERRIDE)
                self._original.append((attention, original))
                attention.forward = MethodType(self._forward_for_layer(index), attention)
        except BaseException as error:
            _run_cleanups((self.close,), primary_error=error)
            raise

    def _restore_attention(self):
        # Preserve class-level descriptor lookup for unwrapped attention.
        for attention, original in reversed(self._original):
            if original is _NO_FORWARD_OVERRIDE:
                vars(attention).pop('forward', None)
            else:
                vars(attention)['forward'] = original
        self._original.clear()

    def _forward_for_layer(self, index):
        def forward(attention, inputs_q, *, decode_cache=None, patch_mask=None):
            if self._active is None or decode_cache is None:
                raise ValueError('Experimental native attention requires an active stepper call')
            rows, patches, _ = inputs_q.shape
            identities, starts, cuts = self._active
            if len(identities) != rows:
                raise ValueError('Native sequence metadata does not match transformer rows')
            if patch_mask is None:
                patch_mask = torch.zeros(rows, patches, dtype=torch.bool, device=inputs_q.device)
            query, key, value = [tensor.view(rows, patches, attention.num_heads, attention.head_dim)
                                 for tensor in torch.chunk(attention.qkv_proj(inputs_q), 3, dim=-1)]
            # Preserve upstream order exactly: RoPE, Q/K RMS, learned Q scaling.
            masked = patch_mask.to(torch.int32).sum(-1) + decode_cache.num_masked
            positions = (torch.arange(patches, device=inputs_q.device)[None, :]
                         + decode_cache.next_index[:, None] - masked[:, None])
            query = attention.rotary_position_embedding(query, positions)
            key = attention.rotary_position_embedding(key, positions)
            query, key = attention.query_ln(query), attention.key_ln(key)
            query = attention.per_dim_scale(query)
            sizes = [patches - cut for cut in cuts]
            dense_rows = not any(cuts)
            packed = ([tensor.reshape(rows * patches, attention.num_heads, attention.head_dim)
                       for tensor in (query, key, value)] if dense_rows else [
                           torch.cat([tensor[row, cut:] for row, cut in enumerate(cuts)]).contiguous()
                           for tensor in (query, key, value)])
            output = self.arena.attend(index, 0, *packed, identities, starts, sizes)
            if dense_rows:
                dense = output.reshape_as(query)
            else:
                dense = torch.zeros_like(query)
                cursor = 0
                for row, (cut, size) in enumerate(zip(cuts, sizes)):
                    dense[row, cut:] = output[cursor:cursor + size]
                    cursor += size
            decode_cache.next_index += patches
            decode_cache.num_masked = masked
            return attention.out(dense.reshape(rows, patches, attention.in_features)), decode_cache

        return forward

    @torch.inference_mode()
    def initialize(self, context, horizon):
        if self._closed:
            raise ValueError('Native stepper is closed')
        if (not isinstance(context, torch.Tensor) or context.ndim != 2
                or context.device != self.arena.device
                or 2 * context.shape[0] + len(self.arena.allocated) > self.arena.max_sequences):
            raise ValueError('Native inputs must fit the arena series slots on its CUDA device')
        state = super().initialize(context, horizon)
        attempted = []
        try:
            # Skip only fully masked patches. Trimming the raw history before
            # normalization changes the forecast.
            observed = ~state.padding
            starts = observed.shape[1] - observed.sum(-1)
            expected = torch.arange(observed.shape[1], device=context.device) < starts[:, None]
            if not torch.equal(state.padding, expected) or not observed.any(-1).all():
                raise ValueError('Native proof supports finite histories with left padding only')
            masked = [int(start) // self.model.p for start in starts.tolist()]
            self._counter += 1
            identities = tuple(tuple(f'proof-{self._counter}-sign-{stream}-row-{row}'
                                     for row in range(state.rows)) for stream in range(2))
            for stream_names in identities:
                for identity, cut in zip(stream_names, masked):
                    # A reservation can fail after the arena registers its lease.
                    attempted.append(identity)
                    self.arena.reserve(identity, state.cache_capacity - cut)
            self._routes[id(state)] = (state, identities, masked)
        except BaseException as error:
            _run_cleanups((
                *(partial(self.arena.release, identity) for identity in attempted),
                partial(super().release, state),
            ), primary_error=error)
            raise
        return state

    def sequence_ids(self, state):
        self._owner(state)
        return tuple(name for stream in self._routes[id(state)][1] for name in stream)

    def _activate(self, states, streams):
        identities, starts, cuts = [], [], []
        for stream in streams:
            for state in states:
                _, names, masked = self._routes[id(state)]
                identities.extend(names[stream])
                starts.extend(0 if not state.blocks_done else state.cache_position - cut for cut in masked)
                cuts.extend(masked if not state.blocks_done else [0] * state.rows)
        self._active = tuple(identities), tuple(starts), tuple(cuts)

    def _prefill_passes(self, states):
        self._activate(states, (0, 1))
        try:
            super()._prefill_passes(states)
        finally:
            self._active = None

    def _block_decode_forward(self, states, inputs, masks, cache_groups, positions):
        from .block_decode import block_decode_forward

        # The parent batches both signs. This backend changes only the cache
        # preparation and attention.
        self._activate(states, (0, 1))
        try:
            return block_decode_forward(self.model, inputs, masks, cache_groups, positions,
                                        attention_backend=self)
        finally:
            self._active = None

    def prepare(self, model, inputs, masks, cache_groups, positions):
        """Validate counter-only groups and prepare shared native RoPE metadata."""
        from .block_decode import _decode_positions

        if (model is not self.model or self._active is None or inputs.ndim != 3
                or inputs.shape[1:] != (model.m, model.p) or masks.shape != inputs.shape
                or not cache_groups or len(cache_groups) != len(positions)):
            raise ValueError('Native block attention requires matching active decode groups')
        groups, cursor = [], 0
        for caches, position in zip(cache_groups, positions, strict=True):
            if type(position) is not int or position < 0 or len(caches) != model.x:
                raise ValueError('Native decode groups require a physical position and every layer')
            rows = caches[0].next_index.numel()
            if rows < 1 or any(cache.next_index.shape != (rows,) or cache.num_masked.shape != (rows,)
                               or cache.key.shape != (rows, 0, model.h, model.hd)
                               or cache.value.shape != cache.key.shape for cache in caches):
                raise ValueError('Native decode requires counters with empty dense K/V')
            groups.append((slice(cursor, cursor + rows), caches, position))
            cursor += rows
        identities, starts, cuts = self._active
        if cursor != inputs.shape[0] or cursor != len(identities) or any(cuts):
            raise ValueError('Native decode routes must partition the unmasked neural batch')
        position, num_masked, _ = _decode_positions(inputs, masks, groups)
        return groups, position, num_masked, (identities, starts, (model.m,) * cursor)

    def attend(self, layer_index, query, key, value, metadata):
        """Run attention for both signs in one call per layer."""
        identities, starts, sizes = metadata
        shape = query.shape
        packed = [tensor.reshape(-1, self.model.h, self.model.hd) for tensor in (query, key, value)]
        return self.arena.attend(layer_index, 0, *packed, identities, starts, sizes).reshape(shape)

    def _new_caches(self, rows, capacity, device):
        # The arena stores K/V. Keep empty tensors for the native cache interface.
        return [DecodeCache(
            next_index=torch.zeros(rows, dtype=torch.int32, device=device),
            num_masked=torch.zeros(rows, dtype=torch.int32, device=device),
            key=torch.empty(rows, 0, self.model.h, self.model.hd, device=device),
            value=torch.empty(rows, 0, self.model.h, self.model.hd, device=device),
        ) for _ in range(self.model.x)]

    def _cohort(self, states, phase):
        states = tuple(states)
        if phase == 'prefill':
            return super()._cohort(states, phase)
        if not states or len({id(state) for state in states}) != len(states):
            raise ValueError('Native decode requires nonempty unique states')
        # Rows can have different cache positions. Check the phase, owner and
        # completion of each request separately.
        for state in states:
            super()._cohort([state], phase)
        return states

    def _free(self, state):
        route = self._routes.pop(id(state), None)
        if route is not None:
            _run_cleanups(partial(self.arena.release, identity)
                          for stream in route[1] for identity in stream)

    def _finish_block(self, states):
        super()._finish_block(states)
        _run_cleanups(partial(self._free, state) for state in states if self.complete(state))

    def release(self, state):
        self._owner(state)
        _run_cleanups((partial(self._free, state), partial(super().release, state)))

    def close(self):
        if self._closed:
            # A failed arena close can be retried on its original stream.
            self.arena.close()
            return
        try:
            _run_cleanups((
                *(partial(self.release, state) for state, _, _ in tuple(self._routes.values())),
                self.arena.close,
            ))
        finally:
            self._restore_attention()
            del self.model._vtsfm_paged_stepper_mode
            self._active = None
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        _run_cleanups((self.close,), primary_error=exc_value)
