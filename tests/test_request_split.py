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
