"""Opt-in CPU completion notifications and resident step metadata.

The coordinator owns scheduling and logical lifetimes. A worker callback only
signals an Event. No CUDA callback or additional compute worker is introduced.
Metadata preparation remains inside run(), hence inside outer decode timing.
"""
import threading

import torch

from .ready_optimized import execute_optimized
from .ready_torch_optimized import OptimizedTorchTasks


class CompletionSignal:
    """Generation-based notification; completion-before-wait cannot be lost."""
    def __init__(self):
        self.condition = threading.Condition()
        self.generation = self.observed = 0

    def reset(self):
        with self.condition:
            self.observed = self.generation

    def notify(self, _future=None):
        with self.condition:
            self.generation += 1
            self.condition.notify()

    def wait(self, timeout):
        with self.condition:
            self.condition.wait_for(lambda: self.generation != self.observed, timeout)
            self.observed = self.generation


class ResponsiveTorchTasks(OptimizedTorchTasks):
    def __init__(self, compiled, *, completion_notifications=False, **kwargs):
        self.completion_notifications = completion_notifications
        self.wakeup = CompletionSignal()
        self.metadata = {}
        self._preparation_guard = threading.Lock()
        self.notification_waits = 0
        super().__init__(compiled, **kwargs)

    def submit_async(self, task, waits, record_event):
        handle = super().submit_async(task, waits, record_event)
        if self.completion_notifications and task.resource == 'cpu':
            handle.future.add_done_callback(self.wakeup.notify)
        return handle

    def _wait(self, timeout):
        self.notification_waits += 1
        self.wakeup.wait(timeout)

    def _execute(self, graph, **kwargs):
        for request in self.requests.values():
            for layer in request.cache.layers:
                for tensor in (layer.keys, layer.values):
                    if tensor is not None and tensor.device.type == 'cuda':
                        tensor.record_stream(self.streams['gpu'])
        with torch.inference_mode(), torch.cuda.stream(self.streams['gpu']):
            result = execute_optimized(graph, self,
                wait_for_progress=self._wait if self.completion_notifications else None, **kwargs)
        result['notification_waits'] = self.notification_waits
        return result

    def _compute(self, task):
        if self.compiled.resident_metadata and task.kind == 'init':
            request = self.requests[task.request]
            ids = request.prompt if self.prefilling else torch.tensor([[request.next_token]], dtype=torch.long)
            for ref in task.outputs:
                value = ids if ref.name == 'input_ids' else self.metadata[(task.request, task.step, ref.device)][ref.name]
                self._put(ref, value)
        else:
            super()._compute(task)

    @torch.inference_mode()
    def _prepare_metadata(self, requests, steps, prefill):
        dtype = next(self.program.wrapper.parameters()).dtype
        shared = {}
        for request in requests:
            position = 0 if prefill else request.cache.get_seq_length()
            length = request.prompt.shape[1] if prefill else 1
            count = 1 if prefill else steps
            shape = (position, length, count)
            if shape not in shared:
                values = {}
                for device in ('cpu', 'cuda'):
                    positions = torch.arange(position, position + length + count - 1, device=device)
                    mask = torch.zeros(1, 1, length, position + length + count - 1, dtype=dtype, device=device)
                    if length > 1:
                        mask = torch.triu(torch.full_like(mask, torch.finfo(dtype).min), diagonal=1)
                    for step in range(count):
                        pos = positions[step:step + length]
                        values[(step, device)] = dict(position_ids=pos[None], cache_position=pos,
                            attention_mask=mask[..., :position + step + length])
                shared[shape] = values
            for (step, device), value in shared[shape].items():
                self.metadata[(request.id, step, device)] = value

    def run(self, requests, steps=1, *, prefill=False, **kwargs):
        # The base runtime synchronizes prepared tensors before graph execution
        # and records CUDA input-stream lifetimes at each consumer submission.
        # Keep the preparation inside the same non-reentrant execution guard.
        if self.closed:
            raise RuntimeError('Runtime is closed')
        if not self._preparation_guard.acquire(blocking=False):
            raise RuntimeError('One active run per runtime')
        try:
            self.wakeup.reset()
            self.notification_waits = 0
            try:
                if self.compiled.resident_metadata:
                    self._prepare_metadata(requests, steps, prefill)
                return super().run(requests, steps=steps, prefill=prefill, **kwargs)
            finally:
                self.metadata.clear()
        finally:
            self._preparation_guard.release()

    def close(self):
        if not self._preparation_guard.acquire(blocking=False):
            raise RuntimeError('Cannot close an active run')
        try:
            return super().close()
        finally:
            self._preparation_guard.release()

