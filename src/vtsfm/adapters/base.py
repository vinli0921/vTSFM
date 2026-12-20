"""Describe an adapter without importing its model."""

from dataclasses import dataclass

from vtsfm.execution import ExecutionCapabilities
from vtsfm.admission import ForecastLimits


FORECAST_VLLM_ARGS = (
    '--runner', 'pooling', '--config-format', 'vtsfm', '--enforce-eager',
    '--no-enable-prefix-caching', '--skip-tokenizer-init', '--enable-mm-embeds',
    '--dtype', 'float32', '--max-model-len', '8192',
    '--max-num-batched-tokens', '8192', '--max-num-seqs', '1',
    '--worker-cls', 'vtsfm.worker.ForecastWorker',
)


@dataclass(frozen=True)
class AdapterSpec:
    """Model paths, supported features and launch settings for one adapter.

    Group attention support does not specify which kernel the adapter uses.
    """

    name: str
    model_id: str
    model_revision: str
    architectures: tuple[str, ...]
    model_class: str
    io_processor_class: str
    upstream_io_plugin: str | None
    native_server_module: str | None
    vllm_args: tuple[str, ...]
    supports_group_attention: bool = False
    execution_capabilities: ExecutionCapabilities | None = None
    admission_limits: ForecastLimits | None = None
    # A CPU-only module:function path lets the launcher check limits before loading weights.
    admission_cost: str | None = None
    eager_fp32_admission_ceiling: ForecastLimits | None = None
    # Precisions measured against the wider eager whole-forecast ceiling above.
    wide_admission_precisions: tuple[str, ...] = ('fp32',)
