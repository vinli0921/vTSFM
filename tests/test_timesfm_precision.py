"""Check TimesFM BF16 compute and FP32 forecast state on a small official CPU model."""

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('timesfm')

from test_timesfm_block_decode import tiny_model  # noqa: E402
from timesfm.torch.normalization import RMSNorm  # noqa: E402
from timesfm.torch.transformer import PerDimScale  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from vtsfm.adapters.timesfm25.precision import prepare_native_bf16  # noqa: E402


def test_bf16_preserves_checkpoint_names_and_fp32_state_in_both_load_orders():
    original, served, native = tiny_model(), tiny_model(), tiny_model()
    checkpoint = original.state_dict()
    projections = {f'{path}.{name}' for path, layer in original.named_modules()
                   if isinstance(layer, torch.nn.Linear) for name, _ in layer.named_parameters()}
    assert projections
    prepare_native_bf16(served)
    served.load_state_dict(checkpoint, strict=True)
    native.load_state_dict(checkpoint, strict=True)
    prepare_native_bf16(native)
    for model in (served, native):
        assert tuple(model.state_dict()) == tuple(checkpoint)
        for name, value in model.state_dict().items():
            expected = checkpoint[name].bfloat16() if name in projections else checkpoint[name]
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match='already configured'):
        prepare_native_bf16(served)
    assert all(p.dtype == torch.float32 for p in original.parameters())
    assert original.stacked_xf[0].attn.attention_fn is not served.stacked_xf[0].attn.attention_fn


@torch.inference_mode()
def test_bf16_decode_preserves_masks_and_fp32_cache_through_continuation(monkeypatch):
    model = tiny_model()
    prepare_native_bf16(model)
    seen, patches = set(), []
    sdpa = F.scaled_dot_product_attention

    def check_attention(query, key, value, *, attn_mask, **kwargs):
        assert query.dtype == key.dtype == value.dtype == torch.bfloat16
        assert attn_mask.dtype == torch.bool and attn_mask.any() and not attn_mask.all()
        patches.append(query.shape[-2])
        return sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

    def check_input(module, args):
        seen.add(type(module))
        if isinstance(module, torch.nn.Linear):
            assert args[0].dtype == module.weight.dtype == torch.bfloat16
        else:
            assert args[0].dtype == torch.float32

    def check_cache(module, args, output):
        (_, _, point, spread), caches = output
        assert args[0].dtype == point.dtype == spread.dtype == torch.float32
        for cache in caches:
            assert cache.key.dtype == cache.value.dtype == torch.float32

    monkeypatch.setattr(F, 'scaled_dot_product_attention', check_attention)
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, RMSNorm, PerDimScale)):
            module.register_forward_pre_hook(check_input)
    model.register_forward_hook(check_cache)
    values = torch.linspace(-1, 1, 64).reshape(1, -1)
    padding = torch.zeros_like(values, dtype=torch.bool)
    padding[:, :model.p] = True
    outputs = model.decode(129, values, padding)
    assert seen == {torch.nn.Linear, RMSNorm, PerDimScale}
    assert patches == [2] * model.x + [model.m] * model.x
    for output in outputs:
        assert output.dtype == torch.float32 and torch.isfinite(output).all()
