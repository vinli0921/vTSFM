"""Keep the native matrix size for each Toto calibration origin.

Larger FP32 matrix products can round differently and change small
residuals. Import this module only for forecasts with multiple origins.
"""

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode


class _OriginLinearShapeError(ValueError):
    """A projection cannot be split into independent origins."""


class _OriginLinearMode(TorchFunctionMode):
    """Run each linear projection on contiguous rows for one origin at a time.

    Toto keeps origins on axis zero, even when it combines that axis with
    time. Equal splits restore the native matrix size. The mode applies
    only to the current thread.
    """

    def __init__(self, num_origins):
        super().__init__()
        if type(num_origins) is not int or num_origins < 2:
            raise ValueError('num_origins must be an integer of at least two')
        self.num_origins = num_origins

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is not F.linear:
            return func(*args, **kwargs)
        if torch.is_grad_enabled():
            raise RuntimeError('Toto calibration linear mode is inference-only')
        inputs = args[0] if args else kwargs['input']
        if (inputs.ndim < 2 or inputs.shape[0] == 0
                or inputs.shape[0] % self.num_origins):
            raise _OriginLinearShapeError('Linear inputs must preserve independent origin groups')
        outputs = []
        for part in inputs.split(inputs.shape[0] // self.num_origins, dim=0):
            # Torch passes these calls to the next mode on the stack.
            if args:
                outputs.append(func(part.contiguous(), *args[1:], **kwargs))
            else:
                outputs.append(func(**{**kwargs, 'input': part.contiguous()}))
        return torch.cat(outputs, dim=0)
