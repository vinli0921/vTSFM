import pytest


@pytest.fixture
def torch():
    return pytest.importorskip('torch')


def test_linear_layers_run_once_per_request_and_keep_values(torch, monkeypatch):
    from vtsfm.adapters.request_split import RequestSplitLinear

    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    expected_inputs = torch.randn(5, 3, 4)
    expected = model(expected_inputs)
    split = RequestSplitLinear(model)
    assert split.wrapped == 2
    sizes = []
    linear = torch.nn.functional.linear

    def record(inputs, *args, **kwargs):
        sizes.append(inputs.shape[0])
        return linear(inputs, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, 'linear', record)
    assert torch.equal(model(expected_inputs), expected)  # Inactive outside rows().
    assert sizes == [5, 5]
    sizes.clear()
    with split.rows([2, 3]):
        assert torch.allclose(model(expected_inputs), expected, rtol=0, atol=1e-6)
    assert sizes == [2, 3, 2, 3]
    sizes.clear()
    with split.rows([1, 2]):
        # A batch that is not a multiple of the request rows stays whole.
        model(expected_inputs)
        # Nine paths per row split as contiguous multiples.
        model(torch.randn(27, 4))
    assert sizes == [5, 5, 9, 18, 9, 18]
    sizes.clear()
    model(expected_inputs)
    assert sizes == [5, 5]  # Reset after the block.


def test_tiny_toto_runtime_splits_linear_layers_by_request(torch, monkeypatch):
    pytest.importorskip('toto2')
    from vtsfm.adapters.toto2.runtime import REQUEST_SPLIT_ENV, TotoRuntime

    monkeypatch.setenv(REQUEST_SPLIT_ENV, '1')
    monkeypatch.delenv('VTSFM_PRECISION', raising=False)
    monkeypatch.delenv('VTSFM_CONTINUOUS', raising=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        runtime = TotoRuntime(dict(patch_size=32, d_model=16, num_heads=2, num_layers=2,
            layer_group_size=2, num_variate_layers_per_group=1, variate_layer_first=False,
            residual_attn_ratio=0.5, norm_include_weight=True))
    runtime.model.eval()
    assert runtime.request_split is not None and runtime.request_split.wrapped > 0
    context = torch.sin(torch.arange(3 * 64, dtype=torch.float32) / 7).reshape(3, 64)
    whole = runtime.forecast(context, 96)
    sizes = set()
    linear = torch.nn.functional.linear

    def record(inputs, *args, **kwargs):
        sizes.add(inputs.shape[0])
        return linear(inputs, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, 'linear', record)
    with runtime.request_split.rows([1, 2]):
        split = runtime.forecast(context, 96)
    # Every linear call saw one request's rows, never the whole batch of three.
    assert sizes and 3 not in sizes
    torch.testing.assert_close(split, whole, rtol=1e-5, atol=1e-5)
