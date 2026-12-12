"""One producer stream/inference scope per run; unchanged task arithmetic."""
import torch

from .ready_optimized import execute_optimized
from .ready_torch import CUDACompletion,tree_map
from .ready_torch_async import AsyncTorchTasks


class OptimizedTorchTasks(AsyncTorchTasks):
    def _execute(self,graph,**kwargs):
        for request in self.requests.values():
            for layer in request.cache.layers:
                for tensor in (layer.keys,layer.values):
                    if tensor is not None and tensor.device.type=='cuda':
                        tensor.record_stream(self.streams['gpu'])
        with torch.inference_mode(),torch.cuda.stream(self.streams['gpu']):
            return execute_optimized(graph,self,**kwargs)

    def _cuda_submit(self,task,waits,record_event):
        stream=self.streams[task.resource]
        for handle in waits:stream.wait_event(handle.event)
        # The coordinator can drop a value after submission. Tell the CUDA
        # allocator which stream still owns each queued tensor read.
        def protect(t,path):
            if t.device.type=='cuda':t.record_stream(stream)
            return t
        for value in task.inputs:tree_map(self.values[value],protect)
        keepalive=self._copy(task) if task.kind=='copy' else []
        if task.kind!='copy':self._compute(task)
        if record_event:
            # Same-stream successors already follow FIFO order. Record
            # events only where dependency or buffer lifetimes require one.
            event=torch.cuda.Event();event.record(stream)
            return CUDACompletion(event,keepalive)
        if keepalive:raise RuntimeError('DMA requires a completion frontier')
        return None

    def submit_async(self,task,waits,record_event):
        if task.resource=='cpu':return self.submit(task)
        if task.resource=='gpu':return self._cuda_submit(task,waits,record_event)
        with torch.cuda.stream(self.streams[task.resource]):
            return self._cuda_submit(task,waits,record_event)
