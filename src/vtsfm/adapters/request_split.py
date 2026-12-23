"""Run a model's linear layers once per fused request (experimental).

CUDA matrix multiplies can round differently when the number of rows changes,
even in FP32 (#145, #151). A model that feeds its own outputs back, such as
Moirai, amplifies that difference block by block. Splitting every nn.Linear
call by request gives each request the row count it would have alone, while
attention and the other row-wise operations stay batched.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import torch


class RequestSplitLinear:
    """Wrap every nn.Linear in `model`; inactive until `rows()` names the requests."""

    def __init__(self, model):
        self._rows = ContextVar('vtsfm_request_split_rows', default=())
        self.wrapped = 0
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module.forward = self._wrap(module.forward)
                self.wrapped += 1

    def _wrap(self, forward):
        def split_forward(inputs):
            rows = self._rows.get()
            total = sum(rows)
            # Models may expand the batch (for example nine quantile paths per
            # row). Split in proportion only when rows stay contiguous multiples.
            if len(rows) < 2 or inputs.shape[0] % total:
                return forward(inputs)
            scale = inputs.shape[0] // total
            return torch.cat([forward(chunk) for chunk in inputs.split([n * scale for n in rows])])

        return split_forward

    @contextmanager
    def rows(self, rows):
        """Split linear layers by these per-request row counts inside the block."""
        token = self._rows.set(tuple(rows))
        try:
            yield
        finally:
            self._rows.reset(token)
