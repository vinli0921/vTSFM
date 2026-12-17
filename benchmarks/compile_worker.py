"""Untimed probes for compilation and arithmetic in the serving worker."""

import inspect

from vtsfm.benchmark_memory import MemoryMetrics


class CompileMetrics(MemoryMetrics):
    def bench_toto_compile_scope(self):
        runtime = self.model_runner.get_model().runtime
        result = super().bench_toto_compile_scope()
        result['unit_scaling_mode'] = getattr(runtime, 'unit_scaling_mode', '1')
        return result

    def bench_timesfm_compile_scope(self):
        runtime = self.model_runner.get_model().runtime
        targets = []
        if hasattr(runtime.model.forward, '_torchdynamo_orig_callable'):
            if runtime.compile_scope == 'whole':
                if hasattr(runtime._forecast_body, '_torchdynamo_orig_callable'):
                    targets.append('whole')
            else:
                targets.append(runtime.compile_scope)
        staged = getattr(runtime, 'positioned_forecast', None)
        if staged is not None and hasattr(staged._prefill_forward, '_torchdynamo_orig_callable'):
            targets.append('positioned')
        return {'compile_targets': targets, 'scope': runtime.compile_scope,
                'flip_layout': runtime.flip_layout, 'runtime_file': inspect.getfile(type(runtime))}
