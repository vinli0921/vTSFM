"""Two fixed-geometry CUDA graphs for Toto's native request-owned blocks."""

from dataclasses import replace
from time import perf_counter

import torch


class TotoBlockGraph:
    """One static KV workspace for both phases; only live prefixes leave it."""

    def __init__(self, decode, run_block, block_patches):
        self.device = decode.target.device
        self.caller = torch.cuda.current_stream(self.device)
        self.signature = self._signature(decode)
        self.block_patches = block_patches
        self.prefix_patches = decode.target.size(-1) // decode.quantiles.size(-1) - decode.quantiles.size(-2)
        self.prefill_replays = self.continuation_replays = 0
        start = perf_counter()
        self._static = replace(
            decode, target=decode.target.clone(), observed=decode.observed.clone(),
            group_ids=decode.group_ids.clone(), time_ids=decode.time_ids.clone(),
            quantiles=torch.empty_like(decode.quantiles),
            cache=type(decode.cache)(len(decode.cache.cache_layers), max_size=decode.cache.max_size).to(self.device),
            cache_valid=None,
        )
        warmup = torch.cuda.Stream(device=self.device)
        warmup.wait_stream(self.caller)
        self.prefill_graph, self.continuation_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()

        with torch.cuda.stream(warmup):
            for _ in range(3):
                self._prepare_prefill(decode)
                run_block(self._static, 0)
                run_block(self._static, block_patches)
            self._prepare_prefill(decode)
            with torch.cuda.graph(self.prefill_graph, stream=warmup):
                run_block(self._static, 0)
            # Populate the captured prefill's state and establish the prefix
            # positions before capturing the dependent continuation.
            self.prefill_graph.replay()
            with torch.cuda.graph(self.continuation_graph, stream=warmup):
                run_block(self._static, block_patches)
        warmup.synchronize()
        self.setup_seconds = perf_counter() - start

    @staticmethod
    def _signature(decode):
        return tuple((x.shape, x.stride(), x.dtype, x.device)
                     for x in (decode.target, decode.observed, decode.group_ids, decode.time_ids, decode.quantiles))

    @property
    def replays(self):
        return self.prefill_replays + self.continuation_replays

    def supports(self, decode):
        return (self.prefill_graph is not None and self.continuation_graph is not None
                and self.signature == self._signature(decode)
                and self.caller == torch.cuda.current_stream(self.device))

    def _copy_inputs(self, decode):
        self._static.target.copy_(decode.target)
        self._static.observed.copy_(decode.observed)
        self._static.group_ids.copy_(decode.group_ids)
        self._static.time_ids.copy_(decode.time_ids)

    def _prepare_prefill(self, decode):
        self._copy_inputs(decode)
        for layer in self._static.cache.cache_layers:
            layer._position.zero_()

    def _copy_cache_prefix(self, source, destination):
        prefix = self.prefix_patches
        for src, dst in zip(source.cache_layers, destination.cache_layers, strict=True):
            if not dst._initialized:
                # Use native cache layout and capacity so a continuation can
                # still run eager if the static workspace is ineligible.
                dst.register_buffer('keys', torch.empty_like(src.keys), persistent=False)
                dst.register_buffer('values', torch.empty_like(src.values), persistent=False)
                dst._initialized = True
            dst.keys[:, :, :prefix].copy_(src.keys[:, :, :prefix])
            dst.values[:, :, :prefix].copy_(src.values[:, :, :prefix])
            dst._position.copy_(src._position)

    def run_prefill(self, decode):
        self._prepare_prefill(decode)
        self.prefill_graph.replay()
        self._copy_cache_prefix(self._static.cache, decode.cache)
        decode.cache_valid = self._static.cache_valid.clone()
        decode.target.copy_(self._static.target)
        decode.observed.copy_(self._static.observed)
        decode.quantiles[..., :self.block_patches, :].copy_(self._static.quantiles[..., :self.block_patches, :])
        self.prefill_replays += 1

    def run_continuation(self, decode):
        self._copy_inputs(decode)
        self._copy_cache_prefix(decode.cache, self._static.cache)
        self._static.cache_valid.copy_(decode.cache_valid)
        self.continuation_graph.replay()
        # The native first-block result belongs to the suspended request.
        # Only the final block from this graph replay is used.
        decode.quantiles[..., self.block_patches:, :].copy_(self._static.quantiles[..., self.block_patches:, :])
        self.continuation_replays += 1

    def close(self):
        if self.continuation_graph is not None or self.prefill_graph is not None:
            self.caller.synchronize()
            stream = getattr(self, 'stream', None)
            if stream is not None and stream != self.caller:
                stream.synchronize()
            if self.continuation_graph is not None:
                self.continuation_graph.reset()
            if self.prefill_graph is not None:
                self.prefill_graph.reset()
        self.prefill_graph = self.continuation_graph = self._static = None
