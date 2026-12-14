"""Compile selected model methods. Import Torch only when compilation starts."""

import os


EXECUTION_ENV = 'VTSFM_FORECAST_EXECUTION'
EXECUTION_MODES = ('eager', 'compile')

# Limit changes to arithmetic. The adapter manages CUDA Graph buffers separately.
INDUCTOR_OPTIONS = {
    'pattern_matcher': False,
    'epilogue_fusion': False,
    'prologue_fusion': False,
    'triton.cudagraphs': False,
}


def execution_mode(value=None):
    """Use the explicit mode, then the environment setting, then eager execution."""
    mode = os.environ.get(EXECUTION_ENV, 'eager') if value is None else value
    if mode not in EXECUTION_MODES:
        raise ValueError(f'Unknown forecast execution mode: {mode!r}')
    return mode


def compile_core(core, native_calls):
    """Compile an adapter's neural core and keep its checkpoint keys intact."""
    compile_method(core, 'forward', native_calls)


def compile_method(owner, method, native_calls=(), *, inductor_options=INDUCTOR_OPTIONS):
    """Compile one method and keep the selected calls in eager mode."""
    if os.environ.get('TRITON_DEFAULT_FP_FUSION') != '0':
        raise ValueError('Compiled forecasts require TRITON_DEFAULT_FP_FUSION=0 before importing Torch')

    import torch
    from torch._dynamo import config

    # TimesFM needs more than eight graphs when it alternates decode shapes.
    # These limits apply to the entire worker process.
    config.recompile_limit = 64
    config.accumulated_recompile_limit = 256
    # If the cache fills, run new shapes eagerly. Keep compiler errors visible.
    config.fail_on_recompile_limit_hit = False
    config.suppress_errors = False
    originals = []
    try:
        for module, attribute in native_calls:
            original = getattr(module, attribute)
            local = attribute in vars(module)
            setattr(module, attribute, torch.compiler.disable(original, recursive=True))
            originals.append((module, attribute, original, local))
        compiled = torch.compile(getattr(owner, method), backend='inductor', dynamic=False,
                                 fullgraph=False, options=dict(inductor_options))
        setattr(owner, method, compiled)
    except BaseException:
        for owner, attribute, original, local in reversed(originals):
            if local:
                setattr(owner, attribute, original)
            else:
                delattr(owner, attribute)
        raise
