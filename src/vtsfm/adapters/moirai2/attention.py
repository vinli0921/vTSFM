"""Optional univariate attention for the pinned Moirai 2.0 encoder (issue #24).

Each uni2ts layer passes 5-D tensors of shape [*batch, group, heads_per_group,
L, dim] to ``F.scaled_dot_product_attention``. It also builds a dense float bias
of shape [*batch, heads, 1, L, L] with ``BinaryAttentionBias``. The fused SDPA
kernels require 4-D inputs. The 5-D call uses the math backend and allocates
several tensors of size O(batch * heads * L^2) per layer.

Moirai forecasts each series independently (``target_dim=1``). All tokens
in a row have the same variate ID. Each head adds a constant bias to all
attention scores. In exact arithmetic this leaves the softmax unchanged.
FP32 results can differ. The 4-D call omits this bias and keeps the boolean
mask. For a lower triangular mask without padding, it sets ``is_causal`` instead.

Multivariate rows need different biases for pairs with different variate
IDs. The patched layers raise ``ValueError`` for these rows.
"""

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


class _MaskState:
    """Cache the causal mask check across layers for one encoder call.

    A weak reference identifies the mask without keeping it alive. A new
    tensor at the same address requires a new check.
    """

    def __init__(self):
        self.ref = None
        self.causal = False

    def is_causal(self, mask):
        if self.ref is not None and self.ref() is mask:
            return self.causal
        length = mask.shape[-1]
        tril = torch.ones(length, length, dtype=torch.bool, device=mask.device).tril()
        self.causal = mask.shape[-2] == length and bool(torch.equal(mask, tril.expand_as(mask)))
        self.ref = weakref.ref(mask)
        return self.causal


MULTIVARIATE_ERROR = ('VTSFM_MOIRAI_ATTENTION=univariate is exact only for univariate input, but a row has '
                      'more than one variate ID; use VTSFM_MOIRAI_ATTENTION=upstream')


class _VariateCheck:
    """Check the shared variate IDs once per module call to limit host synchronization."""

    def __init__(self):
        self.ref = None

    def check(self, *ids):
        ids = tuple(value for value in ids if value is not None)
        if not ids or (self.ref is not None and self.ref() is ids[0]):
            return
        first = ids[0][..., :1]
        if not all(bool((value == first).all()) for value in ids):
            raise ValueError(MULTIVARIATE_ERROR)
        self.ref = weakref.ref(ids[0])


def _univariate_forward(self, query, key, value, attn_mask=None, query_var_id=None, kv_var_id=None,
                        query_time_id=None, kv_time_id=None, *, state, variates, verify):
    if verify:
        # Check the IDs on every call, even if the same tensor was modified in place.
        variates.ref = None
    variates.check(query_var_id, kv_var_id)
    groups, per_group = self.num_groups, self.heads_per_group
    query = self.q_norm(rearrange(self.q_proj(query), '... l (g h d) -> ... g h l d', g=groups, h=per_group))
    key = self.k_norm(repeat(self.k_proj(key), '... l (g d) -> ... g h l d', g=groups, h=per_group))
    value = repeat(self.v_proj(value), '... l (g d) -> ... g h l d', g=groups, h=per_group)
    query_var_id, kv_var_id = self._get_var_id(query, key, query_var_id, kv_var_id)
    query_time_id, kv_time_id = self._get_time_id(query, key, query_time_id, kv_time_id)
    query, key = self._qk_proj(query, key, query_var_id=query_var_id, kv_var_id=kv_var_id,
                               query_time_id=query_time_id, kv_time_id=kv_time_id)

    lead, (_, _, length, dim) = query.shape[:-4], query.shape[-4:]
    heads = groups * per_group
    kv_length = key.shape[-2]
    mask, causal = None, False
    if attn_mask is not None:
        if state.is_causal(attn_mask):
            causal = True
        else:
            mask = attn_mask.reshape(-1, 1, length, kv_length)  # bool, broadcast over heads
    out = F.scaled_dot_product_attention(
        query.reshape(-1, heads, length, dim), key.reshape(-1, heads, kv_length, dim),
        value.reshape(-1, heads, kv_length, dim), attn_mask=mask, is_causal=causal,
        dropout_p=self.attn_dropout_p if self.training else 0.0, scale=self.softmax_scale)
    out = out.reshape(*lead, groups, per_group, length, dim)
    return self.out_proj(rearrange(out, '... g h l d -> ... l (g h d)'))


def install_univariate_attention(module, *, verify=False, check_source=True):
    """Patch one ``Moirai2Module`` instance and return a function to restore it.

    A forward pre-hook clears the mask and variate checks before each module
    call. This forces a new check even if the caller changed the IDs in place.
    Direct calls to a patched layer bypass the hook. They can reuse the first
    check for the same ID tensor. Set ``verify=True`` to check the IDs in
    every layer. This synchronizes with the host in each layer.
    """
    if check_source:
        digest = upstream_forward_digest()
        if digest != PINNED_FORWARD_SHA256:
            raise RuntimeError(f'uni2ts GroupedQueryAttention.forward changed (sha256 {digest}); '
                               'revalidate the univariate attention patch before using it')
    state = _MaskState()
    variates = _VariateCheck()
    patched = []
    for layer in module.encoder.layers:
        attention = layer.self_attn
        if 'forward' in vars(attention):
            raise RuntimeError('Moirai attention already has an instance-level forward')

        def forward(self, *args, **kwargs):
            return _univariate_forward(self, *args, state=state, variates=variates, verify=verify, **kwargs)

        attention.forward = types.MethodType(forward, attention)
        patched.append(attention)

    def reset_call_caches(_module, _args):
        state.ref = None
        variates.ref = None

    hook = module.register_forward_pre_hook(reset_call_caches)

    def uninstall():
        hook.remove()
        for attention in patched:
            vars(attention).pop('forward', None)

    return uninstall
