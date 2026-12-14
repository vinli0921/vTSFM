"""CPU-only cost estimates for univariate Moirai 2.0 forecasts."""

from vtsfm.admission import ForecastCost, ForecastLimits


# Checkpoint config at 30f43ff08c8494f4943ae1521e9d4e94a0fbb389.
PATCH_SIZE = 16
OUTPUT_BLOCK_SIZE = PATCH_SIZE * 4
NATIVE_QUANTILES = 9

# See numerical-admission.md for the FP32 limits measured on the reference A100.
# Eight rows cover the seven-sensor tests and expand to 72 rows during recursion.
DEFAULT_LIMITS = ForecastLimits(
    max_request_rows=8, max_context=7168, max_horizon=1024,
    max_execution_rows=8, max_execution_work=285834752,
    max_scheduled_requests=4, max_forward_bytes=32 * 1024 * 1024,
)


def forecast_cost(rows: int, context: int, horizon: int) -> ForecastCost:
    """Estimate the work and tensor sizes for a padded forecast.

    ``Moirai2Forecast.forward`` allocates all history and forecast tokens once.
    Each call processes the full sequence without a KV cache. The first call
    uses one trajectory per row. Each later 64-point block uses nine trajectories
    per row and reduces 81 quantile candidates per forecast point.

    Count attention position pairs and quantile candidates as work units.
    These counts do not predict FLOPs or memory use. Charge each row for
    the longest history in the request, including masked positions.

    Round the input width up to a full patch. Count only the compact FP32
    result of shape [rows, 9, horizon] in the output size. Measure temporary
    model storage separately. It includes expanded targets, quantile reductions,
    full-sequence projections and predictions rounded to full patches.
    Allow for quadratic storage in packed scaling, attention masks and biases
    even if the backend can fuse operations.
    """
    for name, value in (('rows', rows), ('context', context), ('horizon', horizon)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    context_patches = (context + PATCH_SIZE - 1) // PATCH_SIZE
    prediction_patches = (horizon + PATCH_SIZE - 1) // PATCH_SIZE
    blocks = (prediction_patches + 3) // 4
    tokens = context_patches + prediction_patches
    module_rows = rows * (1 + NATIVE_QUANTILES * (blocks - 1))
    recursive_points = max(0, prediction_patches - 4) * PATCH_SIZE
    reduction_candidates = rows * NATIVE_QUANTILES ** 2 * recursive_points
    return ForecastCost(
        rows=rows, context=context, horizon=horizon,
        work_units=module_rows * tokens ** 2 + reduction_candidates,
        input_bytes=rows * context_patches * PATCH_SIZE * 4,
        output_bytes=rows * NATIVE_QUANTILES * horizon * 4,
    )
