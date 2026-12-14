"""Prepare model weights and buffers before the first forecast."""


def prepare_rotary_tables(module):
    """Build the FP32 rotary tables on the CPU to match the native loader.

    CUDA sine and cosine can differ by one unit in the last place (#85).
    This difference can change BF16 rounding and later recursive forecasts.
    Call once before inference. Keep the original theta and table length.
    """
    device = next(module.buffers()).device
    if device.type == 'cpu':
        return
    length = module.cos.shape[-2]
    module.cpu()
    module.cos = None
    module.sin = None
    module._init_freq(max_len=length)
    module.to(device=device)


def prepare_bf16(model, *, fp32_modules, input_projection, output_projection):
    """Convert compute weights to BF16 before the first forecast.

    Keep the selected parameters, floating-point buffers and public inputs
    and outputs in FP32. Preserve parameter names for strict weight loading.
    The hooks apply only to this model instance.
    """
    import torch

    # Save the originals. Converting BF16 values back to FP32 cannot restore lost bits.
    parameters = [(parameter, parameter.detach().clone())
                  for module in fp32_modules for parameter in module.parameters()]
    buffers = [(module, name, value) for module in model.modules()
               for name, value in module.named_buffers(recurse=False)
               if value.is_floating_point()]
    model.to(dtype=torch.bfloat16)
    for module in fp32_modules:
        module.float()
    with torch.no_grad():
        for parameter, original in parameters:
            parameter.copy_(original)
    for module, name, original in buffers:
        setattr(module, name, original)

    def input_bf16(module, args):
        return (args[0].to(torch.bfloat16), *args[1:])

    def input_fp32(module, args):
        return (args[0].float(), *args[1:])

    def output_bf16(module, args, output):
        return output.to(torch.bfloat16)

    def output_fp32(module, args, output):
        return output.float()

    handles = [input_projection.register_forward_pre_hook(input_bf16),
               output_projection.register_forward_hook(output_fp32)]
    for module in fp32_modules:
        handles.extend((module.register_forward_pre_hook(input_fp32),
                        module.register_forward_hook(output_bf16)))
    return handles
