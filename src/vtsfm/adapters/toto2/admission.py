"""Estimate Toto forecast costs from 32-point patches and 768-point blocks."""

from vtsfm.admission import ForecastCost, ForecastLimits


# See numerical-admission.md for the FP32 limits measured on the reference A100.
DEFAULT_LIMITS = ForecastLimits(
    max_request_rows=16, max_context=8192, max_horizon=1024,
    max_execution_rows=16, max_execution_work=1401856,
    max_scheduled_requests=4, max_forward_bytes=32 * 1024 * 1024,
)


def forecast_cost(rows: int, context: int, horizon: int) -> ForecastCost:
    """Count query and key pairs for temporal attention across all decode blocks.

    Let P and N be the numbers of context and forecast patches. The first
    call attends to P + min(N, 24) positions. Each later call embeds the
    previous 24 median patches and the new block. It reuses the context
    and median keys. Count the full width of each padded row. This count
    does not predict FLOPs or peak memory.

    Include left padding to a multiple of 32 points in the input size.
    Count all nine quantiles in the compact FP32 output [rows, 9, horizon],
    even if the request selects fewer. Measure model storage separately.
    Include full-patch forecast buffers and temporary tensors for scaling,
    attention and the output head. Multi-block forecasts also retain a
    cache of P + 2*N positions across calls.
    """
    for name, value in (('rows', rows), ('context', context), ('horizon', horizon)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    patches = (context + 31) // 32
    prediction_patches = (horizon + 31) // 32
    block_patches = min(24, prediction_patches)
    work = (patches + block_patches) ** 2
    predicted = block_patches
    while predicted < prediction_patches:
        block = min(block_patches, prediction_patches - predicted)
        work += (block_patches + block) * (patches + predicted + block)
        predicted += block
    return ForecastCost(
        rows=rows, context=context, horizon=horizon,
        work_units=rows * work,
        input_bytes=rows * patches * 32 * 4,
        output_bytes=rows * 9 * horizon * 4,
    )
