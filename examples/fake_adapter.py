"""Repeat the last observation to test the execution contract on the CPU.

This example uses NumPy. Model adapters put inputs on the model device
before they create a PreparedRequest. They combine the tensors, normalize
the data and run the model in execute().
"""

import numpy as np

from vtsfm.execution import ExecutionResult, PreparedBatch


class LastValueAdapter:
    def execute(self, batch: PreparedBatch) -> ExecutionResult:
        context = np.concatenate([request.context for request in batch.requests])
        key = batch.plan.key
        if not all(request.observed_mask[:, -1].all() for request in batch.requests):
            raise ValueError('LastValueAdapter requires the final observation')
        values = np.broadcast_to(context[:, -1, None, None],
            (len(context), max(1, len(key.quantile_levels)), key.prediction_length)).copy()
        return ExecutionResult(batch, values)
