"""Build and load the parity-gated fixed-shape TorchScript arm for #51."""

import argparse
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ADAPTERS = ('timesfm25', 'toto2')
CONTEXT = 2048
HORIZON = 96
SHAPE = (1, CONTEXT, HORIZON)
OUTPUT_SHAPE = (1, 9, HORIZON)
TOLERANCE = 1e-4
MODEL_FILE = 'model.pt'
MANIFEST_FILE = 'artifact.json'
TIMESFM_TRACE_LAYOUT = 'split-linear'


def validate_geometry(rows, contexts, horizon):
    if rows != 1 or set(contexts) != {CONTEXT} or horizon != HORIZON:
        raise ValueError('TorchScript benchmark supports only one series, context 2048, horizon 96')


def tensor_forecaster(adapter, reference):
    """Wrap the adapter forecast in a Torch module with the native model weights."""
    import torch

    if adapter == 'timesfm25':
        from vtsfm.adapters.timesfm25.runtime import TimesFMRuntime
        from vtsfm.adapters.timesfm25.sign_batch import install_split_linear

        runtime = TimesFMRuntime.__new__(TimesFMRuntime)
        runtime.model = reference.model
        runtime._split_linear_rows = install_split_linear(runtime.model)
    elif adapter == 'toto2':
        from vtsfm.adapters.toto2 import fast_scaling
        from vtsfm.adapters.toto2.runtime import TotoRuntime
        from vtsfm.adapters.toto2.spec import unit_scaling_mode

        runtime = TotoRuntime.__new__(TotoRuntime)
        runtime.model = reference
        # Reuse the reference weights and the default scaling mode for this fixed export.
        runtime.unit_scaling_mode = unit_scaling_mode({})
        runtime.fast_unit_scaling = True
        fast_scaling.install()
    else:
        raise ValueError(f'No TorchScript benchmark path for {adapter!r}')

    class TensorForecast(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, context):
            if adapter == 'timesfm25':
                # The exporter and loader accept only a single B1/C2048/H96
                # request. Capture that partition before TorchScript tracing.
                with runtime.split_linear((1,)):
                    return runtime._forecast_body(context, torch.isfinite(context), HORIZON)
            return runtime._forecast(context, torch.isfinite(context), HORIZON)

    return TensorForecast(runtime.model).eval().requires_grad_(False)


def _sha256(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def _parity(name, actual, expected):
    import torch

    if tuple(actual.shape) != OUTPUT_SHAPE or actual.dtype != torch.float32:
        raise ValueError(f'{name}: expected FP32 forecast of shape {OUTPUT_SHAPE}')
    torch.testing.assert_close(actual, expected, atol=TOLERANCE, rtol=TOLERANCE)
    return {
        'max_abs_error': (actual - expected).abs().max().item(),
        'bitwise_equal': torch.equal(actual, expected),
    }


def _load_trace(path, device):
    import torch

    # Keep shape constants on the CPU and weights on the device used for the trace.
    model = torch.jit.load(path).eval()
    for name, parameter in model.named_parameters():
        if parameter.device != device:
            raise ValueError(f'TorchScript parameter {name} is on {parameter.device}, expected {device}')
    return model


def trace_and_validate(module, cases, directory, reference_metadata, *, optimize_graph=True):
    """Save the TorchScript graph for this device and verify it after reload.

    Supply a name, an FP32 input tensor and a native reference tensor for each case.
    Use different histories of the same shape to detect a graph that depends on
    the original input values. Exclude startup and validation from serving time.
    """
    import torch

    if len(cases) < 2:
        raise ValueError('At least two different benchmark cases are required for export parity')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    device = next(module.parameters()).device

    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    started = time.perf_counter()
    synchronize()
    with torch.no_grad():
        eager = {name: _parity(name, module(context), expected)
                 for name, context, expected in cases}
        traced = torch.jit.trace(module, (cases[0][1],), check_trace=True)
        torch.jit.save(traced, directory / MODEL_FILE)
    synchronize()
    build_seconds = time.perf_counter() - started
    del traced

    started = time.perf_counter()
    reloaded = _load_trace(directory / MODEL_FILE, device)
    with torch.inference_mode(), torch.jit.optimized_execution(optimize_graph):
        saved = {name: _parity(name, reloaded(context), expected)
                 for name, context, expected in cases}
    synchronize()
    parity_seconds = time.perf_counter() - started

    artifact = directory / MODEL_FILE
    record = {
        'format': 'torchscript-trace',
        'graph_executor': 'optimized' if optimize_graph else 'simple',
        'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
        'device': str(device),
        'geometry': list(SHAPE),
        'atol': TOLERANCE,
        'rtol': TOLERANCE,
        'eager_vs_native': eager,
        'saved_reload_vs_native': saved,
        'artifact_sha256': _sha256(artifact),
        'artifact_bytes': artifact.stat().st_size,
        'build_seconds': build_seconds,
        'reload_and_parity_seconds': parity_seconds,
        **reference_metadata,
    }
    (directory / MANIFEST_FILE).write_text(json.dumps(record, indent=2) + '\n')
    return record


def _workload_cases(adapter, workload):
    if workload['adapter'] != adapter:
        raise ValueError('Workload manifest adapter does not match --adapter')
    names = set(workload['workloads']['w1'])
    cases = [case for case in workload['cases'] if case['name'] in names]
    if len(cases) != 4 or len(names) != 4:
        raise ValueError('Expected four distinct W1 cases for export qualification')
    for case in cases:
        geometry = case['geometry']
        validate_geometry(geometry['rows'], geometry['context_lengths'], geometry['horizon'])
    return cases


class ExportedForecaster:
    """Serve a saved FP32 graph without loading a second copy of the native weights."""

    def __init__(self, adapter, directory):
        import torch
        from vtsfm.adapters import get_adapter
        from vtsfm.adapters.forecast import parse_request

        if adapter not in ADAPTERS:
            raise ValueError(f'No TorchScript benchmark path for {adapter!r}')
        directory = Path(directory)
        manifest = json.loads((directory / MANIFEST_FILE).read_text())
        spec = get_adapter(adapter)
        checks = {
            'format': 'torchscript-trace', 'adapter': adapter, 'precision': 'fp32',
            'model_id': spec.model_id, 'model_revision': spec.model_revision,
            'geometry': list(SHAPE), 'torch': str(torch.__version__),
            'cuda': torch.version.cuda, 'device': 'cuda:0',
            'atol': TOLERANCE, 'rtol': TOLERANCE,
        }
        if adapter == 'timesfm25':
            checks['timesfm_flip_layout'] = TIMESFM_TRACE_LAYOUT
        for field, required in checks.items():
            if manifest.get(field) != required:
                raise ValueError(f'TorchScript artifact {field} is {manifest.get(field)!r}, expected {required!r}')
        if len(manifest.get('saved_reload_vs_native', ())) != 4:
            raise ValueError('TorchScript artifact is missing parity evidence')
        executor = manifest.get('graph_executor', 'optimized')
        if executor not in ('optimized', 'simple'):
            raise ValueError('TorchScript artifact records an unsupported graph executor')
        self.optimize_graph = executor == 'optimized'
        artifact = directory / MODEL_FILE
        if _sha256(artifact) != manifest.get('artifact_sha256'):
            raise ValueError('TorchScript artifact does not match its recorded SHA256')
        if os.environ.get('NVIDIA_TF32_OVERRIDE') != '0':
            raise ValueError('TorchScript benchmarking requires NVIDIA_TF32_OVERRIDE=0')
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        self.torch = torch
        self.device = torch.device('cuda:0')
        self.settings = import_module(f'vtsfm.adapters.{adapter}.spec').FORECAST_SETTINGS
        self.parse_request = parse_request
        # Record the build GPU and serving GPU separately. The runner checks
        # the serving GPU's UUID before timing.
        properties = torch.cuda.get_device_properties(self.device)
        uuid = getattr(properties, 'uuid', None)
        self.manifest = {
            **manifest,
            'build_runtime': manifest['runtime'],
            'runtime': {
                **manifest['runtime'], 'uuid': str(uuid) if uuid is not None else None,
                'gpu': torch.cuda.get_device_name(self.device),
                'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'torch_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            },
        }
        self.model = _load_trace(artifact, self.device)

    def metadata(self):
        return self.manifest

    def predict_array(self, data):
        inputs, horizon, _ = self.parse_request(data, self.settings)
        histories = [item['target'] for item in inputs]
        validate_geometry(len(histories), map(len, histories), horizon)
        with self.torch.inference_mode(), self.torch.jit.optimized_execution(self.optimize_graph):
            context = self.torch.tensor(histories, dtype=self.torch.float32, device=self.device)
            return self.model(context).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', choices=ADAPTERS, required=True)
    parser.add_argument('--cases', type=Path, required=True, help='Issue #51 workload manifest')
    parser.add_argument('--output', type=Path, required=True, help='Fresh artifact output directory')
    parser.add_argument('--graph-executor', choices=('optimized', 'simple'), default='optimized',
                        help='Use the same executor for export parity and subsequent Triton serving')
    args = parser.parse_args()
    cases = _workload_cases(args.adapter, json.loads(args.cases.read_text()))
    if os.environ.get('NVIDIA_TF32_OVERRIDE') != '0':
        parser.error('Set NVIDIA_TF32_OVERRIDE=0 for this FP32 experiment')
    if os.environ.get('VTSFM_TEST_PRECISION', 'fp32') != 'fp32':
        parser.error('TorchScript artifact creation requires FP32')
    if args.output.exists():
        parser.error('Artifact directory must not exist')

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))
    from model_integration_support import NativeForecaster

    native = NativeForecaster(args.adapter)
    records = []
    for case in cases:
        data = case['data']
        expected = torch.from_numpy(native.predict_array(data)).to(native.device)
        history = data['inputs'][0]['target']
        context = torch.tensor([history], dtype=torch.float32, device=native.device)
        records.append((case['name'], context, expected))
    module = tensor_forecaster(args.adapter, native.reference)
    root = Path(__file__).resolve().parents[2]
    metadata = native.metadata()
    if args.adapter == 'timesfm25':
        metadata['timesfm_flip_layout'] = TIMESFM_TRACE_LAYOUT
    metadata.update(
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        workload_sha256=_sha256(args.cases),
        precision='fp32',
    )
    report = trace_and_validate(module, records, args.output, metadata,
                                optimize_graph=args.graph_executor == 'optimized')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
