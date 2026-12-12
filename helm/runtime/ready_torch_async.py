"""FIFO GPU submission with events only at CUDA resource boundaries."""
import torch

from .ready_async import execute_async
from .ready_torch import CUDACompletion,TorchTasks,tree_map


class AsyncTorchTasks(TorchTasks):
    def _execute(self,graph,**kwargs):
        # Prepared KV clones may originate on the caller's default stream.
        # Attention replaces old cache tensors while kernels still read them.
        # Register that hidden input once; subsequently created KV is on gpu.
        for request in self.requests.values():
            for layer in request.cache.layers:
                for tensor in (layer.keys,layer.values):
                    if tensor is not None and tensor.device.type=='cuda':
                        tensor.record_stream(self.streams['gpu'])
        return execute_async(graph,self,**kwargs)

    def submit_async(self,task,waits,record_event):
        if task.resource=='cpu':return self.submit(task)
        stream=self.streams[task.resource]
        with torch.inference_mode(),torch.cuda.stream(stream):
            for handle in waits:stream.wait_event(handle.event)
            def protect(t,path):
                if t.device.type=='cuda':t.record_stream(stream)
                return t
            for value in task.inputs:tree_map(self.values[value],protect)
            keepalive=self._copy(task) if task.kind=='copy' else []
            if task.kind!='copy':self._compute(task)
            if record_event:
                event=torch.cuda.Event();event.record(stream)
                return CUDACompletion(event,keepalive)
            if keepalive:raise RuntimeError('DMA requires a completion frontier')
        return None

    def drain_async(self):
        for stream in self.streams.values():
            try:stream.synchronize()
            except Exception:pass  # preserve the original task failure
