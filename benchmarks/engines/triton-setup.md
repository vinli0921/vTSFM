# Triton Python runtime for the A100 comparison

The host runs the Linux amd64 Triton 2.59.0 binaries and the Python backend
from `nvcr.io/nvidia/tritonserver:25.06-pyt-python-py3`. The archived
amd64 image manifest is
`sha256:04b14537ec9bbdb2596805ad147941a74a50dd7f17a5b9b5040bf8cd60b57a88`.
The executable, `lib/`, and `backends/` must come from that same image.
The Python backend stub links against `libpython3.12.so.1.0` and
`libcudart.so.12`. Check the executable and the stub with `ldd`
on the deployment host before reserving the GPU.

On the shared node, the previously qualified standalone extraction is at
`~/vtsfm-issue51-20261118/tooling/triton-2.59/extracted/opt/tritonserver`.
It also provides `runtime-lib/` with `libb64.so.0d`, `libcudart.so.12`,
`libdcgm.so.3`, and `libnuma.so.1`. That archive keeps the original
image and layer manifests and SHA-256 for each of the local runtime libs.
On another Linux host, put the image's server and backend files in the
same relative layout and make their dependent libraries available locally.
The benchmark runner prepends the Triton installation's `lib/` and
`runtime-lib/` and the CPython base's `lib/` to the library search path.
The GPU driver is supplied by the machine.

| Adapter | Triton Python environment |
| --- | --- |
| Toto | Standard pinned Python 3.12 Toto adapter environment |
| TimesFM | CPython 3.12 plus a TimesFM and Transformers overlay matching the driver pins. The Nov 18 run reused the Toto Python 3.12 Torch runtime and placed the TimesFM-specific packages first using `--triton-overlay` |
| Moirai | Dedicated CPython 3.12 environment with the same native model and framework pins as the CPython 3.11 Moirai driver. No adapter overlay needed |

The known Moirai Python 3.12 environment was built without the vLLM
`serve` extra. The separate benchmark driver still uses the normal
vTSFM Moirai setup. With the Moirai driver and CPython 3.12 interpreter
already available, reproduce the native environment in a fresh path:

```bash
uv pip freeze --python "$moirai_driver_python" |
  awk '/^[A-Za-z0-9_.-]+==/' > "$moirai_constraints"
uv venv --python "$python312" "$moirai_triton_env"
uv pip install --python "$moirai_triton_env/bin/python" --torch-backend cu130 \
  --override scripts/moirai2-overrides.txt --constraint "$moirai_constraints" \
  'torch==2.14.0' 'transformers==5.20.2' 'pandas==2.3.3' -e '.[moirai2]'
```

The Moirai environment uses Torch 2.14.0+cu130, NumPy 1.26.4, SciPy
1.11.4, and uni2ts commit `cfd46d4510ed8896f263116f32928eede05b0a75`.
On the shared node, both Python versions produced identical forecasts on
the same CPU smoke inputs. Each server arm still needs independent CUDA
HTTP parity before its timings qualify.
