"""Validate Toto CUDA graph settings without loading CUDA."""

from dataclasses import fields

from .admission import DEFAULT_LIMITS, forecast_cost

GRAPH_SHAPE_ENV = 'VTSFM_TOTO_FORECAST_GRAPH_SHAPE'
GRAPH_SCALING_MODE = 'stride-aware'
FUSED_GRAPH_SLOTS = 4
FUSED_GRAPH_ROWS = DEFAULT_LIMITS.max_execution_rows
FUSED_GRAPH_SHAPES = tuple((rows, 2048, 96) for rows in range(1, FUSED_GRAPH_SLOTS + 1))
# Experimental 'dynamic' mode: capture a graph for a [rows, width] x horizon call
# shape once it has been seen this many times, and keep at most this many graphs.
DYNAMIC_GRAPH_HITS = 2
DYNAMIC_GRAPH_LIMIT = 32
# A capture delays the request that triggers it and everything queued behind it.
# Capture when the worker had been idle this long before the call (nothing was
# waiting), or once a shape is hot enough to be worth the delay under load.
DYNAMIC_GRAPH_IDLE_SECONDS = 0.02
DYNAMIC_GRAPH_BUSY_HITS = 8
DYNAMIC_GRAPH_LIMIT_ENV = 'VTSFM_TOTO_FORECAST_GRAPH_LIMIT'
# A capture is put off while less than this much device memory is free, so graphs do
# not take the memory that other servers sharing the GPU need.
DYNAMIC_GRAPH_FREE_BYTES = 2 * 1024**3
# Rounding a call up to a shared graph adds tokens (rows x patches). Replays on an
# L40S took about 6 ms plus 0.03 ms per token against about 31 ms for an eager call,
# so small graphs round freely and larger ones may grow by at most this ratio
# (16 rows for an 11-row call of about 800 tokens replayed slower than eager).
DYNAMIC_GRAPH_FREE_TOKENS = 384
DYNAMIC_GRAPH_TOKEN_RATIO = 1.25
NAMED_GRAPH_MODES = ('fused', 'dynamic')


def parse_graph_shape(value):
    if value is None:
        return None
    if isinstance(value, str):
        if value in NAMED_GRAPH_MODES:
            return value
        try:
            value = tuple(int(part) for part in value.split(','))
        except ValueError as error:
            raise ValueError(f'{GRAPH_SHAPE_ENV} must be ROWS,CONTEXT,HORIZON, fused or dynamic') from error
    if (not isinstance(value, (tuple, list)) or len(value) != 3
            or any(type(dim) is not int or dim < 1 for dim in value)):
        raise ValueError('Toto graph shape must contain three positive integers (ROWS CONTEXT HORIZON)')
    return tuple(value)


def validate_graph_shape(shape, limits):
    """Check the graph shape against the default or tighter admission limits."""
    # The wider eager measurements excluded the resident graph pool.
    for field in fields(DEFAULT_LIMITS):
        if getattr(limits, field.name) > getattr(DEFAULT_LIMITS, field.name):
            raise ValueError(f'Toto CUDA graphs require the default numerical admission ceiling ({field.name})')
    if shape == 'dynamic':
        # Shapes are captured as they arrive; each one already passed admission.
        return
    if shape == 'fused':
        # Four independent requests can each supply one row of the largest capture.
        rows, width, horizon = FUSED_GRAPH_SHAPES[-1]
        cost = forecast_cost(1, width, horizon)
        limits.validate_request(cost)
        if limits.execution_row_cap(cost.work_units) < rows:
            raise ValueError('Toto fused CUDA graphs require capacity for four execution rows')
        return
    rows, width, horizon = shape
    if rows > limits.max_request_rows or width > limits.max_context or horizon > limits.max_horizon:
        raise ValueError('Toto graph shape exceeds the numerical admission limits')
    limits.validate_request(forecast_cost(rows, width, horizon))


def validate_graph_execution(precision, execution):
    if precision not in (None, 'fp32') or execution != 'eager':
        raise ValueError('Toto CUDA graph replay requires eager FP32 forecasts')


def _power_of_two(value):
    return 1 << (value - 1).bit_length()


def dynamic_graph_shape(rows, width, horizon, limits, *, fuse_contexts=False, fuse_horizons=False):
    """Return the (rows, width, horizon) graph that serves this call in dynamic mode.

    Nearby call shapes share one graph so that captures repeat. Rows round up
    to a power of two (extra rows repeat the last series and are dropped).
    With context fusion on, the width rounds up to a power of two with
    unobserved left padding, as fused calls already do. With horizon fusion on,
    a single-block horizon rounds up to a power-of-two number of 32-step
    patches and the output keeps its own steps. A rounded shape must fit the
    model-call work limit and stay within the token budget above, because
    past that the extra compute outweighs the saved kernel launches; otherwise
    the call keeps more of its own dimensions.
    """
    width = -(-width // 32) * 32  # The runtime pads to a whole patch anyway.
    wide = min(_power_of_two(width), limits.max_context) if fuse_contexts else width
    block = 768  # DECODE_BLOCK_SIZE; longer horizons decode in several passes.
    long = min(_power_of_two(-(-horizon // 32)) * 32, block) if fuse_horizons and horizon <= block else horizon
    many = min(_power_of_two(rows), limits.max_execution_rows)
    def tokens(rows, width, horizon):
        return rows * (width // 32 + min(-(-horizon // 32), 24))

    budget = max(DYNAMIC_GRAPH_FREE_TOKENS, DYNAMIC_GRAPH_TOKEN_RATIO * tokens(rows, width, horizon))
    # Try the most widely shared shape first, then give up the costlier roundings.
    for shape in ((many, wide, long), (many, width, long), (rows, wide, long), (many, wide, horizon),
                  (many, width, horizon), (rows, width, long), (rows, wide, horizon)):
        work = forecast_cost(1, shape[1], shape[2]).work_units
        if limits.execution_row_cap(work) >= shape[0] and tokens(*shape) <= budget:
            return shape
    return rows, width, horizon


def dynamic_graph_limit(environment):
    """Return how many graphs dynamic mode keeps resident (1 to 64)."""
    value = environment.get(DYNAMIC_GRAPH_LIMIT_ENV)
    if value is None:
        return DYNAMIC_GRAPH_LIMIT
    if not value.isdigit() or not 1 <= int(value) <= 64:
        raise ValueError(f'{DYNAMIC_GRAPH_LIMIT_ENV} must be an integer from 1 to 64')
    return int(value)


# Optional shapes to capture at startup in dynamic mode, in the ROWSxWIDTHxHORIZON form of
# the snapshot's replays_by_shape, comma-separated, for example 1x512x96,4x2048x128.
DYNAMIC_GRAPH_WARM_ENV = 'VTSFM_TOTO_FORECAST_GRAPH_WARM'


def _graph_preimage(shape, limits, fuse_contexts, fuse_horizons):
    """Return the smallest-cost call (rows, width, horizon) that dynamic rounding maps to shape, or None.

    Only calls whose own request would pass admission count: each row may be its own request.
    """
    rows, width, horizon = shape
    widths = [width]
    if fuse_contexts:
        # A narrower padded width rounds up to this power of two (or to the context limit).
        widths += [w for w in range(32, width, 32) if min(_power_of_two(w), limits.max_context) == width]
    horizons = [horizon]
    if fuse_horizons and horizon <= 768:
        # Horizons in one 32-step class round alike; the shortest of each class is the cheapest.
        horizons += [32 * (k - 1) + 1 for k in range(1, -(-horizon // 32) + 1)
                     if 32 * (k - 1) + 1 < horizon and min(_power_of_two(k) * 32, 768) == horizon]
    for width0 in widths:
        for horizon0 in horizons:
            try:
                limits.validate_request(forecast_cost(1, width0, horizon0))
            except ValueError:
                continue
            for rows0 in range(rows, 0, -1):
                if dynamic_graph_shape(rows0, width0, horizon0, limits, fuse_contexts=fuse_contexts,
                                       fuse_horizons=fuse_horizons) == shape:
                    return rows0, width0, horizon0
    return None


def dynamic_graph_warm_shapes(limits, environment, *, fuse_contexts=False, fuse_horizons=False):
    """Parse the dynamic startup capture list without importing Torch; return () when unset.

    Each entry is a dynamic cache key. A shape that the dynamic rounding never produces
    for an admissible call (with this server's limits and fusion settings) would never
    replay, so it is refused.
    """
    value = environment.get(DYNAMIC_GRAPH_WARM_ENV, '').strip()
    if not value:
        return ()
    if environment.get(GRAPH_SHAPE_ENV) != 'dynamic':
        raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} requires {GRAPH_SHAPE_ENV}=dynamic')
    shapes = []
    for entry in (part.strip() for part in value.split(',')):
        parts = entry.split('x')
        if len(parts) != 3 or not all(p.isascii() and p.isdecimal() and int(p) > 0 for p in parts):
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry!r} must be ROWSxWIDTHxHORIZON '
                             'with positive integers, for example 1x512x96')
        shape = tuple(map(int, parts))
        if shape[1] % 32:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry!r} needs a width that is a multiple of 32')
        if shape[0] > limits.max_execution_rows or shape[1] > limits.max_context or shape[2] > limits.max_horizon:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry!r} exceeds the admission limits')
        if _graph_preimage(shape, limits, fuse_contexts, fuse_horizons) is None:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} entry {entry!r} is never produced by dynamic rounding '
                             'for an admissible call with these limits and fusion settings')
        if shape in shapes:
            raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} lists {entry!r} twice')
        shapes.append(shape)
    limit = dynamic_graph_limit(environment)
    if len(shapes) > limit:
        raise ValueError(f'{DYNAMIC_GRAPH_WARM_ENV} lists {len(shapes)} shapes, more than the graph limit {limit}')
    return tuple(shapes)
