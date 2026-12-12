"""Actual CPU/CUDA backend for the dependency-ready task state machine.

One native CPU team, one GPU compute stream, independent H2D/D2H streams.
All inputs become visible only after physical completion events. The runtime
does not move parameters or KV and never reserves a CPU worker for DMA waits.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
import threading
import time

import torch
from transformers.cache_utils import DynamicCache

from .ready_queue import execute


def tree_map(value, fn, path=()):
    if isinstance(value, torch.Tensor): return fn(value, path)
    if isinstance(value, tuple): return tuple(tree_map(v,fn,path+(i,)) for i,v in enumerate(value))
    if isinstance(value, list): return [tree_map(v,fn,path+(i,)) for i,v in enumerate(value)]
    if isinstance(value, dict): return {k:tree_map(v,fn,path+(k,)) for k,v in value.items()}
    raise TypeError(f'Unsupported boundary value: {type(value)}')


def tensor_bytes(value):
    total = 0
    def count(t, path):
        nonlocal total
        total += t.numel()*t.element_size()
        return t
    tree_map(value,count)
    return total


@dataclass
class Request:
    id: int
    prompt: torch.Tensor
    cache: object = field(default_factory=DynamicCache)
    next_token: int | list[int] = 0
    tokens: list = field(default_factory=list)
    logits: list = field(default_factory=list)


class CPUCompletion:
    def __init__(self,future): self.future=future
    def ready(self): return self.future.done()
    def result(self): return self.future.result()
    def wait(self): return self.future.result()


class CUDACompletion:
    def __init__(self,event,keepalive): self.event,self.keepalive=event,keepalive
    def ready(self): return self.event.query()
    def result(self): pass
    def wait(self): self.event.synchronize()


def place_weights(compiled, native_cpu=True):
    """Move parameters outside graph execution, preserving same-device ties."""
    program=compiled.program
    embedding, head = program.wrapper.embed_tokens, program.wrapper.lm_head
    tied = embedding.weight is head.weight
    if tied:
        embedding_device = compiled.placement[0]
        head_device = compiled.placement[-1]
        if embedding_device != head_device:
            # Separate parameter owners so each device can keep a resident copy.
            head.weight = torch.nn.Parameter(head.weight.detach(), requires_grad=False)
    for device in ('cpu','cuda'):
        for unit,target in zip(program.units,compiled.placement):
            if target==device:
                module = program.wrapper.get_submodule(program.targets[unit.unit_id])
                if tied and module is head and embedding_device == head_device:
                    head.weight = embedding.weight
                module.to(device)
    program.wrapper.rotary_emb.to(compiled.placement[1])
    if native_cpu:
        from helm.kernels import patch_cpu_linears, is_available, load_error
        if any(d=='cpu' for d in compiled.placement) and not is_available():
            raise RuntimeError(f'CPU expert kernel unavailable: {load_error()}')
        for stage in compiled.stages:
            if stage.device=='cpu': patch_cpu_linears(stage.module)
    for stage in compiled.stages: stage.module.eval()


class TorchTasks:
    """Execute compiled stages with one CPU worker and separate CUDA streams."""

    def __init__(self,compiled,*,worker_cpu=None,producer_cpu=None,cpu_threads=1):
        self.compiled=compiled;self.program=compiled.program
        self.original_affinity=set(os.sched_getaffinity(0))
        self.streams={r:torch.cuda.Stream() for r in ('gpu','h2d','d2h')}
        self.closed=False;self.pool={};self.lock=threading.Lock();self.native_spans=[]
        self.execution_lock=threading.Lock()
        def initialize():
            if worker_cpu is not None: os.sched_setaffinity(0,{worker_cpu})
            torch.set_num_threads(cpu_threads)
        self.cpu=ThreadPoolExecutor(max_workers=1,thread_name_prefix='ready-cpu',initializer=initialize)
        self.cpu.submit(lambda:None).result()
        if producer_cpu is not None: os.sched_setaffinity(0,{producer_cpu})
        self.values={};self.requests={}

    def _put(self,key,value):
        self.values[key]=value
        self.peak_live_values=max(self.peak_live_values,len(self.values))

    def _inputs(self,task): return {v.name:self.values[v] for v in task.inputs}

    def _cpu_task(self,task):
        started=time.perf_counter_ns()
        self.cpu_task_id=task.id
        try:
            with torch.inference_mode(): self._compute(task)
        finally:self.cpu_task_id=None
        ended=time.perf_counter_ns()
        if self.diagnostic:
            self.native_spans.append(dict(task=task.id,request=task.request,step=task.step,
                kind=task.kind,start_ns=started,end_ns=ended,thread=threading.get_native_id()))

    def _compute(self,task):
        request=self.requests[task.request]
        if task.kind=='init':
            position=self.positions[task.request]+task.step
            if self.prefilling:
                ids=request.prompt;position=0
            else: ids=torch.tensor(request.next_token,dtype=torch.long).reshape(-1,1)
            length=ids.shape[1];end=position+length
            mask=torch.zeros(1,1,length,end,dtype=self.dtype)
            if length>1: mask=torch.triu(torch.full_like(mask,torch.finfo(self.dtype).min),diagonal=1)
            inputs=dict(input_ids=ids,attention_mask=mask,
                position_ids=torch.arange(position,end)[None],cache_position=torch.arange(position,end))
            for ref in task.outputs: self._put(ref,inputs[ref.name])
        elif task.kind=='finish':
            inputs=self._inputs(task)
            batch_tokens=inputs['@token'].reshape(-1).tolist()
            token=batch_tokens[0] if len(batch_tokens)==1 else batch_tokens
            request.next_token=token;request.tokens.append(token)
            if '@logits' in inputs: request.logits.append(inputs['@logits'].clone())
        elif task.kind=='compute':
            # The same stage modules serve every request. Bind the active KV
            # cache in thread-local state before calling the compiled module.
            self.program.local.cache=request.cache
            try:
                outputs=self.compiled.stages[task.stage].module(**self._inputs(task))
                if task.stage==len(self.compiled.stages)-1:
                    logits=outputs['logits'][:,-1:]
                    outputs={'@token':logits.argmax(-1), '@logits':logits}
                for ref in task.outputs: self._put(ref,outputs[ref.name])
            finally: self.program.local.cache=None
        else: raise ValueError(task.kind)

    def _copy(self,task):
        src,dst=task.inputs[0],task.outputs[0]
        value=self.values[src];keepalive=[value]
        def copy(t,path):
            if t.device.type!=src.device: raise RuntimeError('Wrong source residency')
            # Scope reusable DMA buffers to a request and tensor shape. The
            # completion handle keeps the tensors alive until the copy finishes.
            key=(task.request,src.name,path,tuple(t.shape),t.dtype,dst.device)
            if key not in self.pool:
                target=torch.empty_like(t,device=dst.device,pin_memory=dst.device=='cpu')
                staging=torch.empty_like(t,device='cpu',pin_memory=True) if src.device=='cpu' else None
                self.pool[key]=(target,staging)
            target,staging=self.pool[key];keepalive.extend((target,staging))
            if staging is not None: staging.copy_(t);target.copy_(staging,non_blocking=True)
            else: target.copy_(t,non_blocking=True)
            return target
        output=tree_map(value,copy);self._put(dst,output)
        self.copy_bytes+=tensor_bytes(value)
        return keepalive

    def submit(self,task):
        if task.resource=='cpu': return CPUCompletion(self.cpu.submit(self._cpu_task,task))
        stream=self.streams[task.resource]
        with torch.inference_mode(),torch.cuda.stream(stream):
            keepalive=self._copy(task) if task.kind=='copy' else []
            if task.kind!='copy': self._compute(task)
            event=torch.cuda.Event();event.record(stream)
        return CUDACompletion(event,keepalive)

    def complete(self,task):
        # Release logical references. The completion backend calls this after
        # physical completion; the async backend may call it at CUDA submission
        # after registering stream use and retaining DMA buffers separately.
        for ref in task.inputs:
            self.uses[ref]-=1
            if not self.uses[ref]: self.values.pop(ref,None)
        for ref in task.outputs:
            if not self.uses.get(ref,0): self.values.pop(ref,None)
        self.peak_live_values=max(self.peak_live_values,len(self.values))

    def _execute(self,graph,**kwargs):
        return execute(graph,self,**kwargs)

    def run(self,requests,steps=1,*,prefill=False,mode='ready',capture_logits=False,
            arrivals=None,diagnostic=True,timeout_s=300.):
        """Run prefill once or decode from the requests' existing token and KV state."""
        if self.closed: raise RuntimeError('Runtime is closed')
        if not self.execution_lock.acquire(blocking=False): raise RuntimeError('One active run per runtime')
        try:
            if not requests:raise ValueError('At least one request required')
            if len({r.id for r in requests})!=len(requests): raise ValueError('Duplicate request ID')
            if any(r.prompt.device.type!='cpu' or r.prompt.ndim!=2 or min(r.prompt.shape)<1 for r in requests):
                raise ValueError('Each prompt must be a nonempty CPU token tensor with shape [batch, sequence]')
            self.requests={r.id:r for r in requests}
            self.positions={r.id:r.cache.get_seq_length() for r in requests}
            self.prefilling=prefill;self.diagnostic=diagnostic
            self.dtype=next(self.program.wrapper.parameters()).dtype
            graph=self.compiled.graph([r.id for r in requests],1 if prefill else steps,capture_logits)
            self.uses=dict(graph.consumers);self.values={};self.copy_bytes=0;self.peak_live_values=0;self.native_spans=[]
            # Keep caller/default-stream setup outside execution. There are no
            # device-wide synchronizations between individual tasks.
            torch.cuda.synchronize()
            result=self._execute(graph,mode=mode,arrivals=arrivals,trace=diagnostic,timeout_s=timeout_s)
            result.update(copy_bytes=self.copy_bytes,peak_live_values=self.peak_live_values,
                remaining_live_values=len(self.values),cpu_call_spans=self.native_spans,
                tokens={r.id:list(r.tokens) for r in requests})
            if self.values: raise RuntimeError('Completed graph retained live activation replicas')
            return result
        except BaseException:
            # A GPU/copy submission can raise after enqueuing some work but
            # before returning its event handle. Drain that work as well.
            self.cpu.submit(lambda:None).result()
            for stream in self.streams.values():
                try:stream.synchronize()
                except Exception:pass
            raise
        finally:
            self.values.clear();self.requests={};self.execution_lock.release()

    def close(self):
        if self.closed:return
        if not self.execution_lock.acquire(blocking=False): raise RuntimeError('Cannot close an active run')
        try:
            self.cpu.shutdown(wait=True)
            for stream in self.streams.values():stream.synchronize()
            self.pool.clear();self.values.clear();os.sched_setaffinity(0,self.original_affinity)
            self.closed=True
        finally:self.execution_lock.release()

    def __enter__(self): return self
    def __exit__(self,*args):self.close()
