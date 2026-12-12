"""Lean coordinator: preserve frontier semantics while reducing host work.

No event polling while CPU compute is in flight: CUDA successors can already
use submitted events, and another CPU consumer cannot run until the worker is
free. All frontiers are polled before a newly idle worker selects its next task.
"""
from collections import Counter, deque
import math
import time

from .ready_async import CUDA_RESOURCES,SubmissionState
from .ready_queue import RESOURCES


def execute_optimized(graph,backend,*,mode='ready',arrivals=None,trace=True,timeout_s=300.,poll_s=.00005,
                      wait_for_progress=None, cpu_batcher=None):
    """Finite workload. Backend must honor stream FIFO, waits and safe lifetimes.

    Boundary frontiers are polled when the CPU worker is free. Same-stream GPU
    successors may be submitted before predecessors physically finish. CPU
    tasks never reserve their worker while waiting for DMA or GPU completion.
    """
    if mode not in ('ready','serial'):raise ValueError('Unknown execution mode')
    arrivals={r:float((arrivals or {}).get(r,0.)) for r in graph.requests}
    if any(not math.isfinite(v) or v<0 for v in arrivals.values()) or any(arrivals[a]>arrivals[b] for a,b in zip(graph.requests,graph.requests[1:])):
        raise ValueError('Requests must be ordered by nonnegative arrival time')
    if timeout_s<=0 or poll_s<0:raise ValueError('Invalid timeout/poll interval')
    state=SubmissionState(graph);pending={r:deque() for r in CUDA_RESOURCES}
    # Event checkpoints are stream frontiers. Once one completes, FIFO order
    # proves completion of all preceding tasks on that stream as well.
    fences={r:deque() for r in CUDA_RESOURCES};handles={};cpu=None
    records=[];admissions=[];next_request=0;events=waits=queries=max_gpu_pending=0;finished=False
    batch_peers = ()
    batch_sizes = Counter()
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
                finish(task,record)
                # A batch shares one CPU future. Each logical task still
                # releases its own outputs and advances its own graph.
                for member, member_record in batch_peers:
                    backend.complete(member)
                    finish(member, member_record)
                batch_peers = ()
                cpu=None;progressed=True
            for resource in (CUDA_RESOURCES if cpu is None else ()):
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
                group = ()
                if cpu_batcher is not None and resource == 'cpu' and state.queues[resource]:
                    group = cpu_batcher.pop_ready(state)
                    task = group[0]
                    if task.kind == 'compute':
                        batch_sizes[len(group)] += 1
                else:
                    task=state.pop(resource)
                if task is None:continue
                dependencies=[d for d in task.deps if graph.tasks[d].resource!='cpu' and
                    resource!='cpu' and graph.tasks[d].resource!=resource and state.status[d]!='done']
                record=None
                if trace:
                    record=dict(task=task.id,request=task.request,step=task.step,kind=task.kind,
                        resource=resource,deps=task.deps,started_ns=stamp(),waited_for=dependencies,
                        fence=task.id in state.fences,
                        ready_requests=sorted({graph.tasks[x[2]].request for x in state.queues[resource]}))
                if len(group) > 1:
                    handle = cpu_batcher.submit_batch(group)
                    batch_peers = []
                    for peer in group[1:]:
                        peer_record = None
                        if trace:
                            record['cpu_batch_leader'] = task.id
                            peer_record = dict(record, task=peer.id, request=peer.request, step=peer.step,
                                               deps=peer.deps, submitted_ns=stamp())
                            records.append(peer_record)
                        state.submitted(peer)
                        batch_peers.append((peer, peer_record))
                else:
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
                if wait_for_progress is None:
                    time.sleep(poll_s)
                else:
                    # A CPU future signals completion. CUDA readiness still
                    # requires polling whenever no CPU computation is active.
                    now=stamp()/1e9
                    delay=min(.001 if cpu is not None else poll_s, max(0.,timeout_s-now))
                    if mode=='ready' and next_request<len(graph.requests):
                        delay=min(delay,max(0.,arrivals[graph.requests[next_request]]-now))
                    wait_for_progress(delay)
        finished=True
        result = dict(mode=mode,seconds=stamp()/1e9,trace=records,admissions=admissions,
            completed_tasks=state.completed,task_count=len(graph.tasks),
            priority='oldest admitted request among submission-ready tasks',
            events_recorded=events,stream_waits=waits,event_queries=queries,
            max_gpu_pending=max_gpu_pending,gpu_compute_inflight_limit=None)
        if cpu_batcher is not None:
            result['cpu_decode_batch_histogram'] = dict(batch_sizes)
            result['priority'] = 'oldest ready compute anchors CPU batches; ready token setup may run first'
        return result
    finally:
        if cpu is not None:
            try:cpu[1].wait()
            except Exception:pass
        # Also covers an enqueue failure before a boundary event was recorded.
        if not finished:backend.drain_async()
