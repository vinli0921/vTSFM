"""Select the numerical precision for one worker."""

import os


PRECISION_ENV = 'VTSFM_PRECISION'
TF32_OVERRIDE_ENV = 'NVIDIA_TF32_OVERRIDE'
PRECISIONS = ('fp32', 'tf32', 'bf16')


def validate_precision(adapter: str, precision: str | None) -> str | None:
    if precision is None:
        return None
    if precision not in PRECISIONS:
        raise ValueError(f'forecast precision must be one of {PRECISIONS}')
    if precision != 'fp32' and adapter not in ('timesfm25', 'toto2', 'moirai2'):
        raise ValueError('Experimental precision supports only numerical TSFM adapters')
    if precision == 'bf16' and adapter not in ('toto2', 'moirai2'):
        raise ValueError('Native BF16 supports Toto and Moirai')
    return precision


def configure_precision(adapter: str, precision: str | None = None) -> str:
    """Set matrix multiplication precision before the first forecast.

    Torch applies the setting to the entire process. All requests in the
    worker must use the same precision.
    """
    if precision is None:
        precision = os.environ.get(PRECISION_ENV)
    precision = validate_precision(adapter, precision)
    if precision is None:
        return 'fp32'
    expected = '1' if precision == 'tf32' else '0'
    override = os.environ.get(TF32_OVERRIDE_ENV)
    if override is not None and override != expected:
        raise ValueError(f'{TF32_OVERRIDE_ENV}={override!r} conflicts with {precision}; '
                         'start a fresh worker with matching precision settings')
    import torch

    torch.set_float32_matmul_precision('high' if precision == 'tf32' else 'highest')
    torch.backends.cuda.matmul.allow_tf32 = precision == 'tf32'
    return precision
