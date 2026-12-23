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
DYNAMIC_GRAPH_LIMIT = 16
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
