"""CPU-safe selection for experimental TimesFM eager patch statistics."""

EAGER_PATCH_STATS_ENV = 'VTSFM_TIMESFM_EAGER_PATCH_STATS'
EAGER_PATCH_GEOMETRIES = ((2, 2048), (4, 2048), (6, 2048), (8, 2048), (32, 7168))


def validate_eager_patch_stats(precision, execution, *, continuous, graph, scope, layout):
    if (precision not in (None, 'fp32') or execution != 'eager' or continuous or graph
            or scope != 'core' or layout != 'split-linear'):
        raise ValueError('TimesFM eager patch statistics require standard whole-forecast eager FP32 with split-linear flips')
