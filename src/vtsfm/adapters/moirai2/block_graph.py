"""One fixed-geometry CUDA graph for the native recursive Moirai module call."""

from contextlib import contextmanager
import hashlib
import inspect
from types import MethodType

import torch
from uni2ts.module.position import RotaryProjection


_ROTARY_FORWARD_SHA256 = 'f17c299d7c0267504d135f853a4ef2150dc1383db1f24ea3528b7c90b2435801'


def _fixed_rotary_forward(self, x, seq_id):
    # Same native gathers and arithmetic, with initialized tables of known size.
    return self.cos[seq_id] * x + self.sin[seq_id] * self._rotate(x)


@contextmanager
def _fixed_rotary_tables(model, time_ids):
    # The native forward's table resize check synchronizes on seq_id.max().
    # The stepper generates these IDs from fixed geometry, independently of
    # history values and recursive progress. Restore eager dispatch after capture.
    digest = hashlib.sha256(inspect.getsource(RotaryProjection.forward).encode()).hexdigest()
    if digest != _ROTARY_FORWARD_SHA256:
        raise RuntimeError('Moirai rotary forward changed; revalidate block graph capture')
    min_id, max_id = int(time_ids.min()), int(time_ids.max())
    projections = [module for module in model.modules() if isinstance(module, RotaryProjection)]
    for rotary in projections:
        if ('forward' in vars(rotary) or min_id < 0 or rotary.cos is None or rotary.sin is None
                or rotary.cos.device != time_ids.device or rotary.sin.device != time_ids.device
                or min(rotary.cos.size(-2), rotary.sin.size(-2)) <= max_id):
            raise ValueError('Moirai block graph requires native cached rotary tables for all time IDs')
    try:
        for rotary in projections:
            rotary.forward = MethodType(_fixed_rotary_forward, rotary)
        yield tuple((rotary.cos, rotary.sin) for rotary in projections)
    finally:
        for rotary in projections:
            vars(rotary).pop('forward', None)


def _signature(inputs):
    return tuple((x.shape, x.stride(), x.dtype, x.device) for x in inputs)


class RecursiveBlockGraph:
    def __init__(self, model, inputs):
        self.signature = _signature(inputs)
        self.stream = torch.cuda.current_stream(inputs[0].device)
        self.replays = 0
        # Retain expanded-field strides without allocating duplicate trajectories.
        # Writes to the smaller backing views cannot alias another request's state.
        self.staging = []
        static = []
        for source in inputs:
            slices = tuple(slice(0, 1) if size > 1 and stride == 0 else slice(None)
                           for size, stride in zip(source.shape, source.stride(), strict=True))
            view = source[slices]
            buffer = torch.empty_strided(view.shape, source.stride(), dtype=source.dtype, device=source.device)
            self.staging.append((buffer, slices))
            static.append(buffer.expand(source.shape))
        self._stage(inputs)

        warmup = torch.cuda.Stream(device=inputs[0].device)
        warmup.wait_stream(self.stream)
        self.graph = torch.cuda.CUDAGraph()
        # Eager calls of other shapes can grow the module's table buffers. Hold
        # the captured addresses for as long as replay can read them.
        with _fixed_rotary_tables(model, inputs[3]) as self.rotary_tables, torch.cuda.stream(warmup):
            for _ in range(3):
                model(*static, training_mode=False)
            # Supply an explicit side stream and join it before the first replay.
            with torch.cuda.graph(self.graph, stream=warmup):
                self.output = model(*static, training_mode=False)
        self.stream.wait_stream(warmup)

    def _stage(self, inputs):
        for source, (buffer, slices) in zip(inputs, self.staging, strict=True):
            buffer.copy_(source[slices])

    def try_run(self, inputs):
        if (self.graph is None or self.signature != _signature(inputs)
                or self.stream != torch.cuda.current_stream(inputs[0].device)):
            return None
        self._stage(inputs)
        self.graph.replay()
        self.replays += 1
        # The stepper consumes the relevant slice on this stream before replaying again.
        return self.output

    def close(self):
        if self.graph is not None:
            self.stream.synchronize()
            self.graph.reset()
        self.graph = self.staging = self.output = self.rotary_tables = None
