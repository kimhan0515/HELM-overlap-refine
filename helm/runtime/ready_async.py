"""Dependency-driven CUDA submission, distinct from physical completion.

CUDA->CUDA edges release at submission (FIFO or event wait on the device).
Any edge involving CPU execution releases only at physical completion. Events
are needed at CUDA resource boundaries and leaves, never internal FIFO edges.
"""
from collections import deque
import heapq
import math
import time

from .ready_queue import RESOURCES

CUDA_RESOURCES=('gpu','h2d','d2h')


class SubmissionState:
    """Track which tasks can be enqueued and which have physically finished.

    CUDA consumers may enqueue once a predecessor has been submitted because
    streams and CUDA events enforce the remaining order. A CPU consumer can
    read a value only after its producer has completed.
    """

    def __init__(self,graph):
        self.graph=graph;self.order={r:i for i,r in enumerate(graph.requests)}
        self.admitted=set();self.status=['waiting']*len(graph.tasks)
        self.remaining=[len(t.deps) for t in graph.tasks]
        self.queues={r:[] for r in RESOURCES};self.completed=0
        self.request_remaining={r:0 for r in graph.requests}
        for task in graph.tasks:self.request_remaining[task.request]+=1
        self.fences={t.id for t in graph.tasks if t.resource!='cpu' and
            (not graph.successors[t.id] or any(graph.tasks[s].resource!=t.resource for s in graph.successors[t.id]))}

    def _ready(self,tid):
        t=self.graph.tasks[tid]
        if self.status[tid]=='waiting' and not self.remaining[tid] and t.request in self.admitted:
            heapq.heappush(self.queues[t.resource],(self.order[t.request],t.step,tid))
            self.status[tid]='ready'

    def admit(self,request):
        if request not in self.order or request in self.admitted:raise ValueError('Unknown/already admitted request')
        self.admitted.add(request)
        for task in self.graph.tasks:
            if task.request==request:self._ready(task.id)

    def pop(self,resource):
        if not self.queues[resource]:return None
        _,_,tid=heapq.heappop(self.queues[resource]);self.status[tid]='launching'
        return self.graph.tasks[tid]

    def _release(self,successor):
        self.remaining[successor]-=1;self._ready(successor)

    def submitted(self,task):
        if self.status[task.id]!='launching':raise RuntimeError('Submission without ready task')
        self.status[task.id]='submitted'
        if task.resource!='cpu':
            # CUDA-to-CUDA edges become submission-ready here. CPU readers
            # are released by finish() once the producing event completes.
            for successor in self.graph.successors[task.id]:
                if self.graph.tasks[successor].resource!='cpu':self._release(successor)

    def finish(self,task):
        if self.status[task.id]!='submitted':raise RuntimeError('Completion without submitted task')
        self.status[task.id]='done';self.completed+=1;self.request_remaining[task.request]-=1
        for successor in self.graph.successors[task.id]:
            if task.resource=='cpu' or self.graph.tasks[successor].resource=='cpu':self._release(successor)


def execute_async(graph,backend,*,mode='ready',arrivals=None,trace=True,timeout_s=300.,poll_s=.00005):
    """Finite workload. Backend must honor stream FIFO, waits and safe lifetimes.

    Only CPU futures and boundary-event frontiers are polled. Same-stream GPU
    successors may be submitted before predecessors physically finish. CPU
    tasks never reserve their worker while waiting for DMA or GPU completion.
    """
    if mode not in ('ready','serial'):raise ValueError('Unknown execution mode')
    arrivals={r:float((arrivals or {}).get(r,0.)) for r in graph.requests}
    if any(not math.isfinite(v) or v<0 for v in arrivals.values()) or any(arrivals[a]>arrivals[b] for a,b in zip(graph.requests,graph.requests[1:])):
        raise ValueError('Requests must be ordered by nonnegative arrival time')
    if timeout_s<=0 or poll_s<0:raise ValueError('Invalid timeout/poll interval')
    state=SubmissionState(graph);pending={r:deque() for r in CUDA_RESOURCES}
    fences={r:deque() for r in CUDA_RESOURCES};handles={};cpu=None
    records=[];admissions=[];next_request=0;events=waits=queries=max_gpu_pending=0;finished=False
    start=time.perf_counter_ns()
    def stamp():return time.perf_counter_ns()-start
    def finish(task,record):
        state.finish(task)
        if trace:record['completed_ns']=stamp()
    try:
        while state.completed<len(graph.tasks):
            progressed=False;elapsed=stamp()/1e9
            if elapsed>timeout_s:raise TimeoutError('Asynchronous ready queue execution timed out')
            while next_request<len(graph.requests):
                request=graph.requests[next_request]
                if elapsed<arrivals[request] or (mode=='serial' and next_request and state.request_remaining[graph.requests[next_request-1]]):break
                state.admit(request);admissions.append(dict(request=request,time_ns=stamp()))
                next_request+=1;progressed=True
                if mode=='serial':break
            if cpu is not None and cpu[1].ready():
                task,handle,record=cpu;handle.result();backend.complete(task)
                finish(task,record);cpu=None;progressed=True
            for resource in CUDA_RESOURCES:
                checkpoints=fences[resource]
                while checkpoints:
                    tid,handle=checkpoints[0];queries+=1
                    if not handle.ready():break
                    handle.result();checkpoints.popleft();handles.pop(tid,None)
                    while pending[resource]:
                        task,record=pending[resource].popleft();finish(task,record)
                        if task.id==tid:break
                    progressed=True
            for resource in RESOURCES:
                if resource=='cpu' and cpu is not None:continue
                task=state.pop(resource)
                if task is None:continue
                dependencies=[d for d in task.deps if graph.tasks[d].resource!='cpu' and
                    resource!='cpu' and graph.tasks[d].resource!=resource and state.status[d]!='done']
                record=dict(task=task.id,request=task.request,step=task.step,kind=task.kind,
                    resource=resource,deps=task.deps,started_ns=stamp(),waited_for=dependencies,
                    fence=task.id in state.fences,
                    ready_requests=sorted({graph.tasks[x[2]].request for x in state.queues[resource]}))
                handle=backend.submit_async(task,[handles[d] for d in dependencies],task.id in state.fences)
                if trace:record['submitted_ns']=stamp();records.append(record)
                state.submitted(task)
                if resource=='cpu':cpu=(task,handle,record)
                else:
                    # CUDA reads are protected by FIFO/record_stream; pinned copy
                    # buffers remain owned by their completion handle and pool.
                    backend.complete(task)
                    pending[resource].append((task,record));waits+=len(dependencies)
                    if task.id in state.fences:
                        handles[task.id]=handle;fences[resource].append((task.id,handle));events+=1
                    if resource=='gpu':max_gpu_pending=max(max_gpu_pending,len(pending[resource]))
                progressed=True
            if not progressed:
                if cpu is None and not any(pending.values()) and next_request==len(graph.requests):
                    raise RuntimeError('No runnable tasks: submission/dependency error')
                time.sleep(poll_s)
        finished=True
        return dict(mode=mode,seconds=stamp()/1e9,trace=records,admissions=admissions,
            completed_tasks=state.completed,task_count=len(graph.tasks),
            priority='oldest admitted request among submission-ready tasks',
            events_recorded=events,stream_waits=waits,event_queries=queries,
            max_gpu_pending=max_gpu_pending,gpu_compute_inflight_limit=None)
    finally:
        if cpu is not None:
            try:cpu[1].wait()
            except Exception:pass
        # Also covers an enqueue failure before a boundary event was recorded.
        if not finished:backend.drain_async()
