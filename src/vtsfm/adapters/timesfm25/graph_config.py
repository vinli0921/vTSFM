"""Validate fixed-shape forecast settings without loading CUDA."""

from .admission import forecast_cost


FORECAST_MODE_ENV = 'VTSFM_TIMESFM_FORECAST_MODE'
FORECAST_SHAPE_ENV = 'VTSFM_TIMESFM_FORECAST_SHAPE'
DYNAMIC_FORECAST_MODE = 'dense-dynamic'
FORECAST_MODES = ('dense-graph', 'paged-graph', 'dense-eager', 'paged-eager', DYNAMIC_FORECAST_MODE)
# Experimental dense-dynamic mode: capture a call layout (rows per request,
# context, horizon) after this many eager calls and keep the most recent graphs.
DYNAMIC_GRAPH_HITS = 2
DYNAMIC_GRAPH_LIMIT = 16
DYNAMIC_GRAPH_LIMIT_ENV = 'VTSFM_TIMESFM_FORECAST_GRAPH_LIMIT'
# A capture runs inside a request. While calls arrive back to back (less than
# this many seconds since the last call ended), wait for more hits first.
DYNAMIC_GRAPH_IDLE_SECONDS = 0.02
DYNAMIC_GRAPH_BUSY_HITS = 8
# Skip a capture that would leave less than this much free GPU memory.
DYNAMIC_GRAPH_FREE_BYTES = 2 * 1024**3
# FixedForecast accepts at most this many rows, context points and horizon points.
DYNAMIC_GRAPH_MAX_SHAPE = (16, 8192, 1024)
# Each tested shape gives the row count, context length and forecast horizon.
FORECAST_GRAPH_SHAPE = (2, 512, 1024)
CHILLER_GRAPH_SHAPE = (5, 512, 96)
FUSED_GRAPH_SHAPE = (4, 2048, 96)


def resolve_fixed_forecast_shape(mode, value=None):
    if mode == DYNAMIC_FORECAST_MODE:
        if value is not None:
            raise ValueError('TimesFM dense-dynamic mode captures the served shapes and takes no forecast shape')
        return None
    if value is None:
        return FORECAST_GRAPH_SHAPE
    if mode is None:
        raise ValueError('--timesfm-forecast-shape requires --timesfm-forecast-mode')
    if isinstance(value, str):
        try:
            value = tuple(int(part) for part in value.split(','))
        except ValueError as error:
            raise ValueError(f'{FORECAST_SHAPE_ENV} must be ROWS,CONTEXT,HORIZON') from error
    if (not isinstance(value, (tuple, list)) or len(value) != 3
            or any(type(size) is not int for size in value)
            or tuple(value) not in (FORECAST_GRAPH_SHAPE, CHILLER_GRAPH_SHAPE, FUSED_GRAPH_SHAPE)):
        raise ValueError('Supported TimesFM forecast shapes are 2 512 1024, 5 512 96, and 4 2048 96')
    shape = tuple(value)
    if shape in (CHILLER_GRAPH_SHAPE, FUSED_GRAPH_SHAPE) and not mode.startswith('dense-'):
        raise ValueError(f'TimesFM forecast shape {" ".join(map(str, shape))} requires dense mode')
    return shape


def validate_fixed_forecast_execution(precision, execution):
    if precision not in (None, 'fp32') or execution != 'eager':
        raise ValueError('TimesFM fixed forecast modes require eager FP32 '
                         '(--forecast-execution eager --forecast-precision fp32)')


def validate_fixed_forecast_admission(limits, shape):
    if shape != FUSED_GRAPH_SHAPE:
        limits.validate_request(forecast_cost(*shape))
        return

    # A single row can trigger a padded four-row call. Check the row and work
    # limits for all four rows, even when each request contains only one.
    rows, context, horizon = shape
    row_cost = forecast_cost(1, context, horizon)
    limits.validate_request(row_cost)
    row_cap = limits.execution_row_cap(row_cost.work_units)
    if row_cap < rows:
        raise ValueError(f'TimesFM fixed forecast requires execution capacity for {rows} rows, '
                         f'but only {row_cap} fit the configured execution limits')


def dynamic_graph_limit(environment):
    value = environment.get(DYNAMIC_GRAPH_LIMIT_ENV)
    if value is None:
        return DYNAMIC_GRAPH_LIMIT
    if not value.isascii() or not value.isdecimal() or not 1 <= int(value) <= 64:
        raise ValueError(f'{DYNAMIC_GRAPH_LIMIT_ENV} must be an integer from 1 to 64')
    return int(value)


# Optional layouts to capture at startup in dense-dynamic mode, in the form of the
# snapshot's replays_by_layout: rows of each request joined by '+', then context and
# horizon, comma-separated, for example 1x512x128,1+1x512x128,4x2048x256.
DYNAMIC_GRAPH_WARM_ENV = 'VTSFM_TIMESFM_FORECAST_GRAPH_WARM'
PATCH_POINTS, BLOCK_POINTS = 32, 128


def format_layout(key):
    """Return the text form of a dynamic layout key ((rows per request), context, horizon)."""
    partition, context, horizon = key
    return f'{"+".join(map(str, partition))}x{context}x{horizon}'


def dynamic_graph_warm_layouts(limits, environment):
    """Parse the dense-dynamic startup capture list without importing Torch; return () when unset.

    Each entry is a layout as the cache keys it: the context on the 32-point patch grid,
    the horizon on the 128-point block grid, at most 16 rows, and one-row requests only
    in groups of 1, 2, 4, 8 or 16 (serving rounds such groups up, so others never replay).
    The admission check uses the smallest request that maps to the layout, so a list copied
    from a server with other limits is checked against what this server would admit.
    """
    value = environment.get(DYNAMIC_GRAPH_WARM_ENV, '').strip()
    if not value:
        return ()
    if environment.get(FORECAST_MODE_ENV) != DYNAMIC_FORECAST_MODE:
        raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} requires {FORECAST_MODE_ENV}={DYNAMIC_FORECAST_MODE}')
    max_rows, max_context, max_horizon = DYNAMIC_GRAPH_MAX_SHAPE
    layouts = []
    for entry in (part.strip() for part in value.split(',')):
        parts = entry.split('x')
        numbers = parts[0].split('+') + parts[1:] if len(parts) == 3 else []
        if not numbers or not all(n.isascii() and n.isdecimal() and int(n) > 0 for n in numbers):
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry!r} must be ROWS[+ROWS...]xCONTEXTxHORIZON '
                             'with positive integers, for example 1+1x512x128')
        partition = tuple(map(int, parts[0].split('+')))
        context, horizon = int(parts[1]), int(parts[2])
        if context % PATCH_POINTS or context > max_context:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry!r} needs a context that is a multiple of '
                             f'{PATCH_POINTS} and at most {max_context}')
        if horizon % BLOCK_POINTS or horizon > max_horizon:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry!r} needs a horizon that is a multiple of '
                             f'{BLOCK_POINTS} and at most {max_horizon}')
        if sum(partition) > max_rows:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry!r} has more than {max_rows} rows')
        if all(rows == 1 for rows in partition) and len(partition) not in (1, 2, 4, 8, 16):
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry!r}: one-row requests replay only in groups '
                             'of 1, 2, 4, 8 or 16, because serving rounds other groups up')
        try:
            limits.validate_request(forecast_cost(
                max(partition), context - PATCH_POINTS + 1, horizon - BLOCK_POINTS + 1))
        except ValueError as error:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry!r} exceeds the admission limits: {error}')
        layout = (partition, context, horizon)
        if layout in layouts:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} lists {entry!r} twice')
        layouts.append(layout)
    limit = dynamic_graph_limit(environment)
    if len(layouts) > limit:
        raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} lists {len(layouts)} layouts, more than the graph limit {limit}')
    return tuple(layouts)
