"""Univariate Moirai attention with the pinned FP32 softmax arithmetic.

A constant bias cancels in exact arithmetic, but removing it or switching
SDPA kernels changes rounding. Share the mask and rotary lookups instead.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import inspect
import types
import weakref

import torch
import torch.nn.functional as F
from einops import rearrange, repeat

# sha256 of inspect.getsource(GroupedQueryAttention.forward) at uni2ts
# cfd46d4510ed8896f263116f32928eede05b0a75. Revalidate before changing the pin.
PINNED_FORWARD_SHA256 = '0cbd7ac8bcde724a399390d4e4cf48f877dc341e5eede35561e2412c2a33d5c3'


def upstream_forward_digest():
    from uni2ts.module.attention import GroupedQueryAttention

    return hashlib.sha256(inspect.getsource(GroupedQueryAttention.forward).encode()).hexdigest()


_FIXED_MODULE = ContextVar('moirai_fixed_module', default=None)


@contextmanager
def fixed_attention(module, inputs):
    """Validate the shared, immutable attention metadata before CUDA capture.

    The recursive round repeats the same IDs for every trajectory. Only
    the targets and prediction mask change. Eager calls keep their checks.
    """
    from .block_graph import _fixed_rotary_tables

    sample, time, variate = inputs[2:5]
    if not all(torch.equal(ids, ids[:1].expand_as(ids)) for ids in (sample, time)):
        raise ValueError('Moirai graph requires identical sample and time IDs across rows')
    if not (variate == variate[..., :1]).all():
        raise ValueError(MULTIVARIATE_ERROR)
    with _fixed_rotary_tables(module, time) as tables:
        token = _FIXED_MODULE.set(module)
        try:
            yield tables
        finally:
            _FIXED_MODULE.reset(token)


class _RotaryCache:
    """Reuse one set of rotary lookups across queries, keys and encoder layers."""

    def __init__(self, *, fixed=False):
        self.fixed = fixed
        self.ids = self.rotary = self.cos = self.sin = None

    def project(self, projection, ids, query, key):
        rotary = projection.query_proj
        if ids is not self.ids or rotary is not self.rotary:
            if not self.fixed:
                rotary._init_freq(max_len=ids.max() + 1)
            positions = ids[..., None, None, :]
            self.cos = rotary.cos[positions]
            self.sin = rotary.sin[positions]
            self.ids, self.rotary = ids, rotary

        def apply(x):
            before, middle, after = x.split(projection.split_sizes, dim=-1)
            middle = self.cos * middle + self.sin * rotary._rotate(middle)
            return torch.cat((before, middle, after), dim=-1)

        return apply(query), apply(key)


class _MaskState:
    """Share masks across rows only when all rows have identical masks.

    A weak reference identifies the mask without keeping it alive. A new
    tensor at the same address requires a new check.
    """

    def __init__(self):
        self.ref = None
        self.shared = False

    def is_shared(self, mask):
        if self.ref is not None and self.ref() is mask:
            return self.shared
        rows = mask.reshape(-1, *mask.shape[-2:])
        self.shared = len(rows) == 1 or torch.equal(rows, rows[:1].expand_as(rows))
        self.ref = weakref.ref(mask)
        return self.shared


MULTIVARIATE_ERROR = ('VTSFM_MOIRAI_ATTENTION=univariate is exact only for univariate input, but a row has '
                      'more than one variate ID; use VTSFM_MOIRAI_ATTENTION=upstream')


class _VariateCheck:
    """Check the shared variate IDs once per module call to limit host synchronization."""

    def __init__(self):
        self.ref = None

    def check(self, query, key):
        if query is key:
            if query is None or (self.ref is not None and self.ref() is query):
                return
            if not bool((query == query[..., :1]).all()):
                raise ValueError(MULTIVARIATE_ERROR)
            self.ref = weakref.ref(query)
            return
        # uni2ts treats missing IDs as zero. Distinct buffers need both checks.
        first = query[..., :1] if query is not None and key is not None else 0
        if not all(bool((ids == first).all()) for ids in (query, key) if ids is not None):
            raise ValueError(MULTIVARIATE_ERROR)


def _univariate_forward(self, query, key, value, attn_mask=None, query_var_id=None, kv_var_id=None,
                        query_time_id=None, kv_time_id=None, *, state, variates, rotary, verify):
    # Direct layer calls can reuse buffers with different IDs or padding.
    if verify or rotary is None:
        variates.ref = state.ref = None
    fixed = rotary is not None and rotary.fixed and not verify
    if not fixed:
        variates.check(query_var_id, kv_var_id)
    groups, per_group = self.num_groups, self.heads_per_group
    query = self.q_norm(rearrange(self.q_proj(query), '... l (g h d) -> ... g h l d', g=groups, h=per_group))
    key = self.k_norm(repeat(self.k_proj(key), '... l (g d) -> ... g h l d', g=groups, h=per_group))
    value = repeat(self.v_proj(value), '... l (g d) -> ... g h l d', g=groups, h=per_group)
    if query_time_id is not None and query_time_id is kv_time_id and rotary is not None:
        query, key = rotary.project(self.time_qk_proj, query_time_id, query, key)
    else:
        query_var_id, kv_var_id = self._get_var_id(query, key, query_var_id, kv_var_id)
        query_time_id, kv_time_id = self._get_time_id(query, key, query_time_id, kv_time_id)
        query, key = self._qk_proj(query, key, query_var_id=query_var_id, kv_var_id=kv_var_id,
                                   query_time_id=query_time_id, kv_time_id=kv_time_id)

    # Every pair has the same variate. Read the current learned weight, since
    # the runtime can install this patch before loading the checkpoint.
    bias = self.var_attn_bias.emb.weight[1].view(groups, per_group, 1, 1)
    if attn_mask is not None:
        if fixed or state.is_shared(attn_mask):
            attn_mask = attn_mask.reshape(-1, *attn_mask.shape[-2:])[0]
        bias = torch.where(attn_mask[..., None, None, :, :], bias, -torch.inf)
    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=bias, dropout_p=self.attn_dropout_p if self.training else 0.0,
        scale=self.softmax_scale)
    return self.out_proj(rearrange(out, '... g h l d -> ... l (g h d)'))


def install_univariate_attention(module, *, verify=False, check_source=True):
    """Patch one ``Moirai2Module`` instance and return a function to restore it.

    A forward pre-hook clears the mask and variate checks before each module
    call. This forces a new check even if the caller changed the IDs in place.
    Direct layer calls always check their inputs. Set ``verify=True`` to
    check them at each layer inside the encoder as well.
    """
    if check_source:
        digest = upstream_forward_digest()
        if digest != PINNED_FORWARD_SHA256:
            raise RuntimeError(f'uni2ts GroupedQueryAttention.forward changed (sha256 {digest}); '
                               'revalidate the univariate attention patch before using it')
    state = _MaskState()
    variates = _VariateCheck()
    rotary = None
    patched = [layer.self_attn for layer in module.encoder.layers]
    for attention in patched:
        if 'forward' in vars(attention):
            raise RuntimeError('Moirai attention already has an instance-level forward')

        if (attention.var_qk_proj is not None or attention.time_attn_bias is not None
                or attention.var_attn_bias is None or attention.time_qk_proj is None
                or attention.time_qk_proj.query_proj is not attention.time_qk_proj.key_proj):
            raise RuntimeError('Unexpected Moirai attention projections')

    def forward(self, *args, **kwargs):
        return _univariate_forward(self, *args, state=state, variates=variates,
                                   rotary=rotary, verify=verify, **kwargs)

    for attention in patched:
        attention.forward = types.MethodType(forward, attention)

    def reset_call_caches(_module, _args):
        nonlocal rotary
        rotary = _RotaryCache(fixed=_FIXED_MODULE.get() is _module)
        state.ref = None
        variates.ref = None

    def release_tables(_module, _args, _output):
        nonlocal rotary
        rotary = None

    hook = module.register_forward_pre_hook(reset_call_caches)
    release = module.register_forward_hook(release_tables, always_call=True)

    def uninstall():
        hook.remove()
        release.remove()
        for attention in patched:
            vars(attention).pop('forward', None)

    return uninstall
