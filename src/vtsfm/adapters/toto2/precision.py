"""Native BF16 Toto projections with FP32 normalization and numerical state."""

from vtsfm.adapters.precision import prepare_bf16, prepare_rotary_tables


def prepare_native_rotary_tables(model, rotary_type):
    """Use native CPU rotary tables for FP32 and TF32 without changing model dtypes."""
    for module in model.modules():
        if isinstance(module, rotary_type):
            prepare_rotary_tables(module)


def _large_variate_forward(module, state, *args, **kwargs):
    """Avoid the FlashAttention grid limit for large BF16 batches of single variates."""
    import torch

    forward = module._vtsfm_native_attention_forward
    if (state.device.type == 'cuda' and state.dtype == torch.bfloat16
            and state.shape[0] > 65535 and state.shape[-2] == 1):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        # Allow the efficient backend and the native math fallback.
        # The context restores the caller's flags even if forward fails.
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            return forward(state, *args, **kwargs)
    return forward(state, *args, **kwargs)


def prepare_native_bf16(model, norm_type, rotary_type, *, attention_type=None):
    """Configure BF16 before the first cached forecast and return the precision hook handles."""
    if getattr(model, '_vtsfm_native_bf16', False):
        raise ValueError('Toto native BF16 is already configured')
    if getattr(model, '_kv_cache', None) is not None:
        raise ValueError('Configure Toto precision before its first cached forecast')
    modules = [module for module in model.modules() if isinstance(module, (norm_type, rotary_type))]
    for module in modules:
        if isinstance(module, rotary_type):
            prepare_rotary_tables(module)
    handles = prepare_bf16(model, fp32_modules=modules,
                           input_projection=model.patch_proj, output_projection=model.output_head)
    if attention_type is not None:
        from types import MethodType

        for module in model.modules():
            if isinstance(module, attention_type) and module.is_variate_layer:
                # Bind the method to this instance so copies and device moves
                # use the correct module. A closure could retain the original.
                module._vtsfm_native_attention_forward = module.forward
                module.forward = MethodType(_large_variate_forward, module)
    model._vtsfm_native_bf16 = True
    return handles
