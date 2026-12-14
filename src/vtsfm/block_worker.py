"""Track forecast blocks in the vLLM 0.33 V1 worker.

The runner updates progress before each forward pass. Release adapter
state before the runner removes finished requests, even on steps with
no scheduled tokens.
"""

from vtsfm.adapters.multimodal import MODALITY
from vtsfm.adapters.transport import decode_metadata
from vtsfm.block_pooling import BlockSlot
from vtsfm.worker import ForecastWorker
from vtsfm.stepping import forecast_blocks


def block_slots(runner):
    """Return slots in worker order or None during profiling.

    The first step transfers the contexts. Later steps use the cached IDs
    and progress. num_computed_tokens counts completed forecast blocks.
    """
    if runner.input_batch.num_reqs == 0:
        return None
    slots = []
    for request_id in runner.input_batch.req_ids:
        state = runner.requests[request_id]
        features = [feature for feature in state.mm_features if feature.modality == MODALITY]
        if len(features) != 1 or features[0].data is None:
            raise ValueError('Each forecast block slot must retain one numerical payload')
        metadata = decode_metadata(features[0].data['request_metadata'].data)
        blocks = forecast_blocks(metadata['horizon'])
        if (state.num_prompt_tokens != blocks
                or not 0 <= state.num_computed_tokens < blocks):
            raise ValueError('Forecast block markers/progress do not match the numerical horizon')
        slots.append(BlockSlot(request_id=request_id, wire_id=metadata['request_id'],
                               progress=state.num_computed_tokens, blocks=blocks))
    return tuple(slots)


class ForecastBlockWorker(ForecastWorker):
    """Release the state of completed and cancelled forecasts."""

    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        model = self.model_runner.get_model()
        if getattr(model, 'block_executor', None) is None:
            raise ValueError('ForecastBlockWorker requires an adapter block executor')
        model.block_executor.set_slots(lambda: block_slots(self.model_runner))

    def execute_model(self, scheduler_output):
        # EngineCore calls the worker for finished-only scheduler output too.
        # Consume these IDs before GPUModelRunner pops its cached requests.
        self.model_runner.get_model().block_executor.forget(scheduler_output.finished_req_ids)
        return super().execute_model(scheduler_output)
