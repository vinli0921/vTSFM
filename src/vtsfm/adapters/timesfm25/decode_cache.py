"""Append and gather K/V for independent dense CUDA caches during decode.

Write only new patches to each request's cache. Gather the full cache width
for the native FP32 attention kernel and its masks. All layers reuse the
same scratch buffers and pointer table for one forward pass. Prefill, CUDA
graphs and caches with different capacities use the reference implementation.
"""

import torch


class _DecodeCachePack:
    def __init__(self, groups, inputs):
        sample = groups[0][1][0].key
        self.rows, self.capacity = inputs.shape[0], sample.shape[1]
        self.heads, self.dim = sample.shape[2:]
        pointers = []
        for layer in range(len(groups[0][1])):
            layer_rows = []
            for _, caches, start in groups:
                key, value = caches[layer].key, caches[layer].value
                for row in range(key.shape[0]):
                    layer_rows.append((key.data_ptr() + row * key.stride(0) * 4,
                                       value.data_ptr() + row * value.stride(0) * 4, start))
            pointers.append(layer_rows)
        # Copy the table once per forward pass. A blocking copy keeps the host
        # data alive until the transfer ends. Use the caller's CUDA stream.
        self.pointers = torch.tensor(pointers, dtype=torch.int64, device='cpu').to(inputs.device)
        self.scratch = torch.empty((2, self.rows, self.capacity, self.heads, self.dim),
                                   device=inputs.device, dtype=torch.float32)

    def append_and_pack(self, layer, key, value):
        from .decode_cache_kernel import append_and_pack

        packed_key, packed_value = self.scratch.unbind(0)
        append_and_pack(self.pointers, layer, key, value, packed_key, packed_value)
        return packed_key, packed_value


def prepare_decode_cache_pack(groups, inputs):
    """Prepare CUDA FP32 buffers or return ``None`` to use the reference path.

    Each group contains ``(row_slice, layer_caches, CPU_write_position)``.
    Rows can have gaps between them, but each row must be contiguous.
    The pointer table has one entry per layer and row. The two scratch
    buffers use the same space as the two reference ``cat`` results.
    """
    if inputs.device.type != 'cuda' or inputs.dtype != torch.float32:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    first = groups[0][1][0].key
    capacity, heads, dim = first.shape[1:]
    for section, caches, start in groups:
        for cache in caches:
            for tensor in (cache.key, cache.value):
                if (tensor.device != inputs.device or tensor.dtype != torch.float32
                        or tensor.shape != (section.stop - section.start, capacity, heads, dim)
                        or tensor.stride()[1:] != (heads * dim, dim, 1)
                        or tensor.stride(0) < capacity * heads * dim):
                    return None
    return _DecodeCachePack(groups, inputs)
