"""Admission limits and work estimates for TimesFM in FP32."""

from vtsfm.admission import ForecastCost, ForecastLimits


# These limits exclude model scratch memory. See docs/numerical-admission.md
# for hardware and peak memory measurements.
DEFAULT_LIMITS = ForecastLimits(
    max_request_rows=16, max_context=8192, max_horizon=1024,
    max_execution_rows=16, max_execution_work=2580992,
    max_scheduled_requests=4, max_forward_bytes=32 * 1024 * 1024,
)


def forecast_cost(rows: int, context: int, horizon: int) -> ForecastCost:
    """Estimate work and storage at the full padded width of each row.

    The decoder reads 32-point patches and predicts 128 points per block.
    Each subsequent block uses four patches from the previous forecast.
    Estimate attention work from the squared final cache length for both signs.
    Work units do not measure FLOPs or scratch memory. The decoder computes
    all nine quantiles even if the caller requests fewer.
    """
    for name, value in (('rows', rows), ('context', context), ('horizon', horizon)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    patches = (context + 31) // 32
    decode_steps = (horizon - 1) // 128
    tokens = patches + 4 * decode_steps
    return ForecastCost(
        rows=rows, context=context, horizon=horizon,
        work_units=2 * rows * tokens * tokens,
        input_bytes=rows * patches * 32 * 4,
        output_bytes=rows * 9 * horizon * 4,
    )
