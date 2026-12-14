"""Reduce the cost of Toto unit scaling during inference (issue #74).

Toto calls ``scale_fwd`` and ``scale_bwd`` about 720 times per forecast.
Their autograd wrappers use ``inspect`` to bind arguments on each call.
This accounts for most of the host time at batch size one.

The shortcuts apply only inside :func:`fast_unit_scaling` with gradients
disabled. Forward scaling computes ``s * x``. Backward scaling returns ``x``.
All other calls use the original functions.

Both scaling functions look up their implementation at call time. The patch
replaces ``dd_unit_scaling.scale._ScaledGrad`` in Toto and ``unit_scaling.scale._scale``
in Graphcore's library. The latter also covers ``U.silu`` and ``uu.Dropout``.
If a source digest changes, the installer skips that library and logs a warning.

The default ``stride-aware`` mode skips multiplication only for contiguous
floating-point inputs with a Python scalar scale of 1.0. Multiplying a
strided input can change its layout and affect rounding in later kernels.
The ``native-layout`` mode keeps every forward multiplication. Both modes
bypass autograd and keep tensor scales on the device.

Set ``VTSFM_TOTO_FAST_UNIT_SCALING=0`` for upstream autograd wrappers or
``=1`` for the legacy identity shortcut on any layout.
"""

import contextlib
from contextvars import ContextVar
import hashlib
import importlib
import inspect
import logging
from threading import Lock

import torch

logger = logging.getLogger(__name__)

# sha256 of inspect.getsource(<module>) for dd_unit_scaling at DataDog/toto
# c079fd7e32424c5d33f9e267c5d32a5630242eb5 and unit-scaling 0.3.5.
PINNED_SCALE_SOURCES = {
    'dd_unit_scaling.scale': '29ab85245f4bd10df19a6a25cafef1a7817f5f4544da2673f872b2eef40687c1',
    'unit_scaling.scale': 'f7fd58748a2a7fdaf379f066b8c96c23f86543ac89e25aaf61747f283c8b8b09',
}

_active = ContextVar('vtsfm_toto_fast_scaling', default=False)
_install_lock = Lock()
_installed = {}  # module name -> (attribute, original object)


def _fast(input, fwd_scale, bwd_scale):
    mode = _active.get()
    if not mode or torch.is_grad_enabled():
        return None
    if mode == '1':
        return input if fwd_scale == 1.0 else fwd_scale * input
    if (mode == 'stride-aware' and type(fwd_scale) in (int, float)
            and fwd_scale == 1.0 and input.is_floating_point() and input.is_contiguous()):
        return input
    return fwd_scale * input


class _InferenceScaledGrad:
    """Replace only the ``apply`` interface of ``dd_unit_scaling.scale._ScaledGrad``."""

    original = None

    @classmethod
    def apply(cls, input, fwd_scale, bwd_scale):
        output = _fast(input, fwd_scale, bwd_scale)
        return cls.original.apply(input, fwd_scale, bwd_scale) if output is None else output


def _make_scale(original):
    def _scale(t, fwd_scale=1.0, bwd_scale=1.0):
        output = _fast(t, fwd_scale, bwd_scale)
        return original(t, fwd_scale=fwd_scale, bwd_scale=bwd_scale) if output is None else output

    _scale.__wrapped__ = original
    return _scale


def source_digest(module):
    return hashlib.sha256(inspect.getsource(module).encode()).hexdigest()


def install():
    """Patch each pinned library once and return the names of all patched modules."""
    for name, attribute in (('dd_unit_scaling.scale', '_ScaledGrad'), ('unit_scaling.scale', '_scale')):
        if name in _installed:
            continue
        module = importlib.import_module(name)
        digest = source_digest(module)
        if digest != PINNED_SCALE_SOURCES[name]:
            logger.warning('%s source changed (sha256 %s); Toto keeps its native unit-scaling '
                           'wrappers there. Revalidate the #74 fast path before updating the pin.',
                           name, digest)
            continue
        # Another constructor can install the patch during import or hashing.
        # Check again under the lock so fallback always calls the original.
        with _install_lock:
            if name in _installed:
                continue
            original = getattr(module, attribute)
            if attribute == '_ScaledGrad':
                _InferenceScaledGrad.original = original
                replacement = _InferenceScaledGrad
            else:
                replacement = _make_scale(original)
            setattr(module, attribute, replacement)
            _installed[name] = (attribute, original)
    with _install_lock:
        return tuple(_installed)


def uninstall():
    """Restore the original objects for tests and A/B measurements."""
    with _install_lock:
        for name, (attribute, original) in _installed.items():
            setattr(importlib.import_module(name), attribute, original)
        _installed.clear()


@contextlib.contextmanager
def fast_unit_scaling(enabled: bool = True, *, mode: str = 'stride-aware'):
    """Use the selected shim for calls in this inference-only block."""
    if enabled and mode not in ('1', 'native-layout', 'stride-aware'):
        raise ValueError(f'Unsupported Toto unit scaling mode: {mode}')
    token = _active.set(mode if enabled else False)
    try:
        yield
    finally:
        _active.reset(token)
