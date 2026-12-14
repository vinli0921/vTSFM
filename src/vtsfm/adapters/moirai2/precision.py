"""Moirai precision settings for BF16 projections and native FP32 forecast arithmetic."""

from uni2ts.module.norm import RMSNorm
from uni2ts.module.position import RotaryProjection

from vtsfm.adapters.precision import prepare_bf16, prepare_rotary_tables


def prepare_native_rotary_tables(model):
    """Use native CPU rotary tables for FP32 and TF32 without changing model dtypes."""
    for module in model.modules():
        if isinstance(module, RotaryProjection):
            prepare_rotary_tables(module)


def prepare_native_bf16(model):
    """Set up BF16 projections and return the precision hook handles."""
    if getattr(model, '_vtsfm_native_bf16', False):
        raise ValueError('Moirai native BF16 is already configured')
    # Cast the FP32 rotary output back to BF16 so queries, keys and values
    # have the same dtype at SDPA. Keep scaling and quantile reduction in FP32.
    modules = [module for module in model.modules() if isinstance(module, (RMSNorm, RotaryProjection))]
    for module in modules:
        if isinstance(module, RotaryProjection):
            prepare_rotary_tables(module)
    handles = prepare_bf16(model, fp32_modules=modules,
                           input_projection=model.in_proj, output_projection=model.out_proj)
    model._vtsfm_native_bf16 = True
    return handles
