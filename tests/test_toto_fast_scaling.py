"""Check Toto's inference-only unit scaling on a small random model.

Compare the wrappers on CPU. Use the Toto GPU environment for TorchScript reload.
"""

import os

import pytest

TINY = dict(patch_size=16, d_model=32, num_heads=2, num_layers=2, layer_group_size=2,
            num_variate_layers_per_group=1, variate_layer_first=False, residual_attn_ratio=1.0)


@pytest.mark.parametrize(('override', 'expected'), [
    (None, 'stride-aware'), ('0', '0'), ('1', '1'), ('native-layout', 'native-layout'),
    ('stride-aware', 'stride-aware'),
])
def test_unit_scaling_mode_default_and_overrides(override, expected):
    from vtsfm.adapters.toto2.spec import UNIT_SCALING_ENV, unit_scaling_mode

    environment = {} if override is None else {UNIT_SCALING_ENV: override}
    assert unit_scaling_mode(environment) == expected


@pytest.mark.parametrize('override', ['stride_aware', ''])
def test_unit_scaling_mode_rejects_invalid_overrides(override):
    from vtsfm.adapters.toto2.spec import UNIT_SCALING_ENV, unit_scaling_mode

    with pytest.raises(ValueError, match=UNIT_SCALING_ENV) as caught:
        unit_scaling_mode({UNIT_SCALING_ENV: override})
    assert repr(override) in str(caught.value)


@pytest.fixture
def fast_scaling_stub(monkeypatch):
    import importlib
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(is_grad_enabled=lambda: False))
    package = importlib.import_module('vtsfm.adapters.toto2')
    module_name = f'{package.__name__}.fast_scaling'
    monkeypatch.setitem(sys.modules, module_name, None)
    sys.modules.pop(module_name)
    monkeypatch.setattr(package, 'fast_scaling', None, raising=False)
    yield importlib.import_module(module_name)


def test_fast_unit_scaling_defaults_to_stride_aware_and_validates_mode(fast_scaling_stub):
    with fast_scaling_stub.fast_unit_scaling():
        assert fast_scaling_stub._active.get() == 'stride-aware'
    assert fast_scaling_stub._active.get() is False

    for mode in ('1', 'native-layout', 'stride-aware'):
        with fast_scaling_stub.fast_unit_scaling(mode=mode):
            assert fast_scaling_stub._active.get() == mode
        assert fast_scaling_stub._active.get() is False

    for mode in ('0', 'stride-aware', '1'):
        with fast_scaling_stub.fast_unit_scaling(enabled=False, mode=mode):
            assert fast_scaling_stub._active.get() is False

    for invalid in ('0', 'stride_aware', '', 'unknown'):
        with pytest.raises(ValueError, match='Unsupported Toto unit scaling mode'):
            with fast_scaling_stub.fast_unit_scaling(mode=invalid):
                pass
        assert fast_scaling_stub._active.get() is False


def test_stride_aware_identity_guard_handles_scalar_dtype_and_array_edges(fast_scaling_stub):
    import numpy as np

    class _Tensor:
        __array_ufunc__ = None

        def __init__(self, *, floating=True, contiguous=True):
            self._floating = floating
            self._contiguous = contiguous

        def is_floating_point(self):
            return self._floating

        def is_contiguous(self):
            return self._contiguous

        def __rmul__(self, scale):
            return ('mul', scale, self)

    dense_float = _Tensor(floating=True, contiguous=True)
    dense_int = _Tensor(floating=False, contiguous=True)
    strided_float = _Tensor(floating=True, contiguous=False)
    array_scale = np.array([1.0, 1.0])

    with fast_scaling_stub.fast_unit_scaling():
        assert fast_scaling_stub._fast(dense_float, 1.0, 1.0) is dense_float
        assert fast_scaling_stub._fast(dense_float, 1, 1.0) is dense_float
        for scale in (0.5, True, 1 + 0j, array_scale):
            tag, seen_scale, seen_tensor = fast_scaling_stub._fast(dense_float, scale, 1.0)
            assert tag == 'mul' and seen_scale is scale and seen_tensor is dense_float
        for tensor in (dense_int, strided_float):
            for scale in (1.0, 1):
                assert fast_scaling_stub._fast(tensor, scale, 1.0) == ('mul', scale, tensor)

    with fast_scaling_stub.fast_unit_scaling(mode='1'):
        assert fast_scaling_stub._fast(strided_float, 1.0, 1.0) is strided_float

    with fast_scaling_stub.fast_unit_scaling(mode='native-layout'):
        assert fast_scaling_stub._fast(dense_float, 1.0, 1.0) == ('mul', 1.0, dense_float)


@pytest.fixture
def toto(monkeypatch):
    torch = pytest.importorskip('torch')
    pytest.importorskip('toto2')
    from vtsfm.adapters.toto2 import fast_scaling
    from vtsfm.adapters.toto2.runtime import TotoRuntime

    monkeypatch.setenv('VTSFM_FORECAST_EXECUTION', 'eager')
    monkeypatch.delenv('VTSFM_TOTO_FAST_UNIT_SCALING', raising=False)
    torch.manual_seed(5)
    runtime = TotoRuntime(TINY)
    runtime.model.eval()
    yield runtime
    fast_scaling.uninstall()


def test_export_wrapper_matches_toto_forecast(toto):
    import torch
    from benchmarks.engines.exports import CONTEXT, HORIZON, tensor_forecaster

    context = torch.sin(torch.arange(CONTEXT, dtype=torch.float32) / 7).unsqueeze(0)
    with torch.inference_mode():
        expected = toto.forecast(context, HORIZON)
        exported = tensor_forecaster('toto2', toto.model)
        torch.testing.assert_close(exported(context), expected, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get('VTSFM_TEST_ADAPTER') != 'toto2',
                    reason='Run in the Toto GPU environment')
def test_cuda_export_preserves_cpu_shape_constants(toto, tmp_path):
    import torch
    from benchmarks.engines.exports import CONTEXT, HORIZON, tensor_forecaster, trace_and_validate

    toto.model.cuda()
    steps = torch.arange(CONTEXT, device='cuda', dtype=torch.float32).unsqueeze(0)
    cases = []
    for period in (7, 13):
        context = torch.sin(steps / period)
        cases.append((str(period), context, toto.forecast(context, HORIZON)))
    module = tensor_forecaster('toto2', toto.model)
    report = trace_and_validate(module, cases, tmp_path / 'export', {})
    assert set(report['saved_reload_vs_native']) == {'7', '13'}


def histories():
    import torch

    context = torch.full((3, 80), float('nan'))
    context[0] = torch.sin(torch.arange(80) / 7)
    context[1, 23:] = torch.cos(torch.arange(57) / 5) + 4
    context[2, 40:] = torch.linspace(-2, 3, 40)
    context[2, 50] = float('nan')  # A missing observation inside the history.
    return context


def count_function_calls(monkeypatch):
    """Count forwards of both libraries' autograd Functions (originals, not shims)."""
    import unit_scaling.scale

    from vtsfm.adapters.toto2 import fast_scaling

    calls = []

    def counting(function, forward):
        def counted(*args):  # Function.apply binds this signature.
            calls.append(function)
            return forward(*args)
        return staticmethod(counted)

    for function in (fast_scaling._InferenceScaledGrad.original, unit_scaling.scale._ScaledGrad):
        monkeypatch.setattr(function, 'forward', counting(function, function.forward))
    return calls


def test_installs_both_pinned_libraries(toto):
    import dd_unit_scaling.scale
    import unit_scaling.scale

    from vtsfm.adapters.toto2 import fast_scaling

    assert toto.fast_unit_scaling
    assert toto.unit_scaling_mode == 'stride-aware'
    assert set(fast_scaling.install()) == {'dd_unit_scaling.scale', 'unit_scaling.scale'}
    assert dd_unit_scaling.scale._ScaledGrad is fast_scaling._InferenceScaledGrad
    assert unit_scaling.scale._scale.__wrapped__ is fast_scaling._installed['unit_scaling.scale'][1]


@pytest.mark.parametrize('horizon', [17, 800])
def test_fast_forecast_equals_upstream_wrappers(toto, horizon):
    import torch

    context = histories()
    fast = toto.forecast(context, horizon)
    toto.fast_unit_scaling = False
    native = toto.forecast(context, horizon)
    assert fast.shape == (3, 9, horizon)
    torch.testing.assert_close(fast, native, rtol=0, atol=0)


def test_forecast_skips_autograd_functions_only_inside_the_runtime(toto, monkeypatch):
    import torch

    calls = count_function_calls(monkeypatch)
    toto.forecast(histories(), 17)
    assert calls == []

    # An official model in the same process keeps the upstream wrappers.
    inputs = {'target': torch.zeros((1, 1, 32)), 'target_mask': torch.ones((1, 1, 32), dtype=torch.bool),
              'series_ids': torch.zeros((1, 1), dtype=torch.long)}
    with torch.inference_mode():
        toto.model.forecast(inputs, horizon=17, decode_block_size=768)
    assert calls


def test_grad_enabled_keeps_upstream_backward_scaling(toto):
    import torch
    from dd_unit_scaling import functional as U

    from vtsfm.adapters.toto2.fast_scaling import fast_unit_scaling

    x = torch.ones(4, requires_grad=True)
    with fast_unit_scaling():
        residual, skip = U.residual_split(x, tau=0.5)
        (residual.sum() + 2 * skip.sum()).backward()
    denominator = (1 + 0.25) ** 0.5
    torch.testing.assert_close(x.grad, torch.full((4,), 0.5 / denominator + 2 / denominator))


def test_opt_out_and_source_change_keep_native_wrappers(monkeypatch, caplog):
    pytest.importorskip('toto2')
    import dd_unit_scaling.scale as dd_scale

    from vtsfm.adapters.toto2 import fast_scaling
    from vtsfm.adapters.toto2.runtime import TotoRuntime

    fast_scaling.uninstall()  # Another test may already have created a runtime.
    original = dd_scale._ScaledGrad
    monkeypatch.setenv('VTSFM_FORECAST_EXECUTION', 'eager')
    monkeypatch.setenv('VTSFM_TOTO_FAST_UNIT_SCALING', '0')
    assert not TotoRuntime(TINY).fast_unit_scaling
    assert dd_scale._ScaledGrad is original

    monkeypatch.setitem(fast_scaling.PINNED_SCALE_SOURCES, 'dd_unit_scaling.scale', '0' * 64)
    try:
        with caplog.at_level('WARNING'):
            assert fast_scaling.install() == ('unit_scaling.scale',)
        assert dd_scale._ScaledGrad is original
        assert 'dd_unit_scaling.scale source changed' in caplog.text
    finally:
        fast_scaling.uninstall()


def test_active_forecast_isolated_from_concurrent_native_and_nested_opt_out(toto):
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from dd_unit_scaling.scale import scale_bwd

    from vtsfm.adapters.toto2.fast_scaling import fast_unit_scaling

    x = torch.ones(1)

    @torch.inference_mode()
    def aliases_input():
        # The pinned backward-scaling forward allocates 1.0 * x; the fast path returns x.
        return scale_bwd(x, 2.0) is x

    with ThreadPoolExecutor(max_workers=1) as pool, fast_unit_scaling():
        assert aliases_input()
        assert not pool.submit(aliases_input).result()
        with fast_unit_scaling(enabled=False):
            assert not aliases_input()
        assert aliases_input()
    assert not aliases_input()


def test_concurrent_install_preserves_both_original_objects(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    pytest.importorskip('toto2')
    import dd_unit_scaling.scale as dd_scale
    import unit_scaling.scale as gc_scale

    from vtsfm.adapters.toto2 import fast_scaling

    fast_scaling.uninstall()  # Exercise fresh installations even after other runtime tests.
    originals = dd_scale._ScaledGrad, gc_scale._scale
    barrier = Barrier(2)
    digest = fast_scaling.source_digest

    def overlapping_digest(module):
        value = digest(module)
        barrier.wait(timeout=10)
        return value

    monkeypatch.setattr(fast_scaling, 'source_digest', overlapping_digest)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(fast_scaling.install) for _ in range(2)]
            for job in jobs:
                assert set(job.result()) == set(fast_scaling.PINNED_SCALE_SOURCES)
        assert fast_scaling._InferenceScaledGrad.original is originals[0]
        assert gc_scale._scale.__wrapped__ is originals[1]
    finally:
        fast_scaling.uninstall()
        # Restore even if a faulty installation captured one of its own shims.
        dd_scale._ScaledGrad, gc_scale._scale = originals


def test_stride_aware_scaling_keeps_native_layout_for_views(toto):
    import torch
    from dd_unit_scaling.scale import scale_fwd
    from vtsfm.adapters.toto2.fast_scaling import fast_unit_scaling

    contiguous = torch.arange(12, dtype=torch.float32)
    strided = contiguous[::2]
    tensor_scale = torch.tensor(1.0)
    with torch.inference_mode():
        native = scale_fwd(strided, 1.0)
        with fast_unit_scaling(mode='stride-aware'):
            assert scale_fwd(contiguous, 1.0) is contiguous
            for scale in (1.0, tensor_scale):
                result = scale_fwd(strided, scale)
                assert result.stride() == native.stride()
                torch.testing.assert_close(result, native, atol=0, rtol=0)


def test_native_layout_shim_preserves_pinned_multiplication_on_strided_input():
    torch = pytest.importorskip('torch')
    from vtsfm.adapters.toto2 import fast_scaling

    values = torch.arange(24, dtype=torch.float32).view(4, 6)[:, ::2]
    with torch.inference_mode(), fast_scaling.fast_unit_scaling(mode='native-layout'):
        for scale in (1.0, torch.tensor(1.0), torch.tensor(0.5)):
            expected = scale * values
            scaled = fast_scaling._fast(values, scale, 1.0)
            torch.testing.assert_close(scaled, expected, rtol=0, atol=0, check_stride=True)
            assert scaled.data_ptr() != values.data_ptr()


def test_stride_aware_shim_preserves_strides_and_skips_dense_scalar_identity():
    import numpy as np

    torch = pytest.importorskip('torch')
    from vtsfm.adapters.toto2 import fast_scaling

    dense = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    strided = dense[:, ::2]
    integers = torch.arange(6, dtype=torch.int64)
    with torch.inference_mode(), fast_scaling.fast_unit_scaling():
        assert fast_scaling._fast(dense, 1.0, 1.0) is dense
        assert fast_scaling._fast(dense, 1, 1.0) is dense
        bool_scaled = fast_scaling._fast(dense, True, 1.0)
        assert bool_scaled is not dense and bool_scaled.data_ptr() != dense.data_ptr()
        complex_scaled = fast_scaling._fast(dense, 1 + 0j, 1.0)
        assert complex_scaled.is_complex()
        int_scaled = fast_scaling._fast(integers, 1.0, 1.0)
        assert int_scaled.dtype == torch.float32
        scale = np.float32(1.0)
        scalar_scaled = fast_scaling._fast(dense, scale, 1.0)
        assert scalar_scaled.data_ptr() != dense.data_ptr()
        torch.testing.assert_close(scalar_scaled, scale * dense, rtol=0, atol=0, check_stride=True)
        for view in (strided, dense.T, dense[:, :1].T):
            scaled = fast_scaling._fast(view, 1.0, 1.0)
            torch.testing.assert_close(scaled, 1.0 * view, rtol=0, atol=0, check_stride=True)
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            tensors = fast_scaling._fast(torch.ones(3), torch.tensor(1.0), 1.0)
            assert tensors.shape == (3,)
