"""Run whole forecasts with KV positions on the CPU and optional compilation of prefill."""

from vtsfm.compilation import compile_method

from .block_decode import block_decode_forward
from .sign_batch import WIDER_INDUCTOR_OPTIONS, native_arithmetic
from .stepping import TimesFMStepper


class PositionedForecast(TimesFMStepper):
    """Run prefill and decode in sequence with separate KV caches for each sign."""

    def __init__(self, runtime, *, compiled):
        super().__init__(runtime)
        if compiled:
            # Prefill always writes at position zero. Compile it once per input
            # shape. Run decode eagerly to avoid compiling each write position.
            compile_method(self, '_prefill_forward', native_arithmetic(self.model),
                           inductor_options=WIDER_INDUCTOR_OPTIONS)

    def _forward(self, inputs, masks, caches, positions, *, prefill):
        return block_decode_forward(self.model, inputs, masks, caches, positions,
                                    prefill=prefill, optimize_cache=False)

    def _prefill_forward(self, inputs, masks, caches):
        outputs, groups = self._forward(inputs, masks, [caches], [0], prefill=True)
        return outputs, groups[0]

    def _block_decode_forward(self, states, inputs, masks, cache_groups, positions):
        return self._forward(inputs, masks, cache_groups, positions, prefill=False)

    def run(self, context, observed, horizon, *, request_rows=None):
        state = self.initialize(context.masked_fill(~observed, float('nan')), horizon,
                                request_rows=request_rows)
        try:
            self.prefill([state])
            while not self.complete(state):
                self.advance([state])
            return self.finalize(state)
        finally:
            self.release(state)
