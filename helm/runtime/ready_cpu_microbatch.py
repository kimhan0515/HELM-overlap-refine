"""Opportunistic CPU decode batches for the per-request ready runtime."""
import heapq
import threading
import time

import torch
import torch.nn.functional as F
from torch.utils._pytree import tree_map
from transformers.cache_utils import DynamicCache

from helm.kernels import microbatch_decode
from .ready_torch import CPUCompletion
from .ready_torch_optimized import OptimizedTorchTasks


class _RequestCaches:
    """Expose one batched attention update while keeping persistent KV per request."""

    def __init__(self, caches, positions=None):
        self.caches = caches
        self.positions = positions

    def update(self, keys, values, layer_idx, cache_kwargs):
        updated = []
        for row, cache in enumerate(self.caches):
            # cache_position is [sequence]. RoPE tensors are [batch, sequence, dim].
            metadata = {name: value if name == 'cache_position' else value[row:row+1]
                        for name, value in cache_kwargs.items()}
            if self.positions is not None:
                metadata['cache_position'] = self.positions[row]
            updated.append(cache.update(keys[row:row+1], values[row:row+1], layer_idx, metadata))
        keys, values = zip(*updated)
        if self.positions is None:
            return torch.cat(keys), torch.cat(values)
        return self._padded(keys), self._padded(values)

    @staticmethod
    def _padded(tensors):
        # Allocate one scratch tensor. Persistent caches retain their real lengths.
        _, heads, _, dim = tensors[0].shape
        length = max(t.size(-2) for t in tensors)
        packed = tensors[0].new_zeros((len(tensors), heads, length, dim))
        for row, tensor in enumerate(tensors):
            packed[row:row+1, :, :tensor.size(-2)].copy_(tensor)
        return packed


class CPUMicrobatchTorchTasks(OptimizedTorchTasks):
    """Batch compatible ready CPU decode tasks while keeping GPU tasks request-sized."""

    def __init__(self, compiled, *, cpu_microbatch_size, cpu_microbatch_mixed_positions=False, **kwargs):
        if cpu_microbatch_size not in (2, 3, 4):
            raise ValueError('CPU microbatch size must be 2–4')
        self.cpu_microbatch_size = cpu_microbatch_size
        self.cpu_microbatch_mixed_positions = cpu_microbatch_mixed_positions
        super().__init__(compiled, **kwargs)

    def _execute(self, graph, **kwargs):
        if not self.prefilling and kwargs.get('mode') == 'ready':
            kwargs['cpu_batcher'] = self
        return super()._execute(graph, **kwargs)

    def pop_ready(self, state):
        queue = state.queues['cpu']
        graph = state.graph
        anchor = graph.tasks[queue[0][2]]
        if len(queue) == 1 or anchor.kind != 'compute' or not self._eligible(anchor):
            return (state.pop('cpu'),)

        position = self.positions[anchor.request] + anchor.step
        mixed = self.cpu_microbatch_mixed_positions
        selected = [anchor]
        prepare = None
        for _, _, tid in sorted(queue)[1:]:
            candidate = graph.tasks[tid]
            if not self._eligible(candidate):
                continue
            candidate_position = self.positions[candidate.request] + candidate.step
            if (candidate.kind == 'compute' and candidate.stage == anchor.stage
                    and (mixed or candidate_position == position)):
                selected.append(candidate)
                if len(selected) == self.cpu_microbatch_size:
                    break
            # A ready init or previous-token finish can expose a peer. Do this
            # small amount of useful work now, without waiting for future arrivals
            # or an outstanding GPU transfer. Compute always starts from the oldest.
            elif prepare is None and ((candidate.kind == 'init' and (mixed or candidate_position == position))
                    or (candidate.kind == 'finish' and (mixed or candidate_position + 1 == position))):
                prepare = candidate
        if len(selected) < self.cpu_microbatch_size and prepare is not None:
            selected = [prepare]
        if len(selected) == 1 and selected[0] is anchor:
            return (state.pop('cpu'),)

        ids = {task.id for task in selected}
        queue[:] = [entry for entry in queue if entry[2] not in ids]
        heapq.heapify(queue)
        for task in selected:
            state.status[task.id] = 'launching'
        return selected

    def _eligible(self, task):
        request = self.requests[task.request]
        return (request.prompt.shape[0] == 1 and type(request.cache) is DynamicCache
                and not request.cache.offloading)

    def submit_batch(self, tasks):
        return CPUCompletion(self.cpu.submit(self._compute_batch, tasks))

    @torch.inference_mode()
    def _compute_batch(self, tasks):
        start = time.perf_counter_ns() if self.diagnostic else None
        inputs = [self._inputs(task) for task in tasks]
        mixed = self.cpu_microbatch_mixed_positions and len({self.positions[t.request] + t.step for t in tasks}) > 1
        packed, positions = {}, None
        for name in inputs[0]:
            rows = [item[name] for item in inputs]
            if name == 'cache_position':
                # Full-attention Qwen3/Llama use this 1-D argument at cache.update.
                # RoPE gets the actual [batch, 1] position_ids independently.
                packed[name] = rows[0]
                positions = rows if mixed else None
            elif mixed and name == 'attention_mask':
                # Temporary KV views have a common length. Mask the padded
                # columns so they cannot contribute to a shorter request.
                length = max(mask.size(-1) for mask in rows)
                packed[name] = torch.cat([F.pad(mask, (0, length-mask.size(-1)),
                                               value=torch.finfo(mask.dtype).min) for mask in rows])
            else:
                packed[name] = tree_map(lambda *values: torch.cat(values), *rows)
        stage = tasks[0].stage
        self.program.local.cache = _RequestCaches([self.requests[t.request].cache for t in tasks], positions)
        try:
            with microbatch_decode():
                outputs = self.compiled.stages[stage].module(**packed)
            if stage == len(self.compiled.stages) - 1:
                logits = outputs['logits'][:, -1:]
                outputs = {'@token': logits.argmax(-1), '@logits': logits}
            # Return one value per graph edge so downstream copies and GPU
            # stages retain the request-local shapes used by the compiler.
            for row, task in enumerate(tasks):
                for ref in task.outputs:
                    self._put(ref, tree_map(lambda t: t[row:row+1], outputs[ref.name]))
        finally:
            self.program.local.cache = None
        if self.diagnostic:
            self.native_spans.append(dict(task=tasks[0].id, request=tasks[0].request,
                step=tasks[0].step, kind='compute', batch_tasks=[t.id for t in tasks],
                start_ns=start, end_ns=time.perf_counter_ns(), thread=threading.get_native_id()))
