"""Completion-driven ready queues; no predicted runtimes or precomputed order."""
import heapq
import math
import time


RESOURCES = ('cpu', 'gpu', 'h2d', 'd2h')


class ReadyState:
    """Single-coordinator state machine. Only dependency-ready tasks can pop."""
    def __init__(self, graph):
        self.graph = graph
        self.order = {r:i for i,r in enumerate(graph.requests)}
        self.admitted = set()
        self.remaining = [len(t.deps) for t in graph.tasks]
        self.status = ['waiting']*len(graph.tasks)
        self.queues = {r:[] for r in RESOURCES}
        self.running = {r:None for r in RESOURCES}
        self.completed = 0

    def _ready(self, tid):
        task = self.graph.tasks[tid]
        if self.status[tid]=='waiting' and not self.remaining[tid] and task.request in self.admitted:
            heapq.heappush(self.queues[task.resource], (self.order[task.request], task.step, tid))
            self.status[tid] = 'ready'

    def admit(self, request):
        if request not in self.order or request in self.admitted:
            raise ValueError('Unknown/already admitted request')
        self.admitted.add(request)
        for task in self.graph.tasks:
            if task.request == request: self._ready(task.id)

    def pop(self, resource):
        if self.running[resource] is not None or not self.queues[resource]: return None
        _, _, tid = heapq.heappop(self.queues[resource])
        self.status[tid] = 'running'; self.running[resource] = tid
        return self.graph.tasks[tid]

    def finish(self, tid):
        task = self.graph.tasks[tid]
        if self.status[tid]!='running' or self.running[task.resource] != tid:
            raise RuntimeError('Completion without matching running task')
        self.status[tid] = 'done'; self.running[task.resource] = None; self.completed += 1
        for successor in self.graph.successors[tid]:
            self.remaining[successor] -= 1
            self._ready(successor)


def execute(graph, backend, *, mode='ready', arrivals=None, trace=True, timeout_s=300., poll_s=.00005):
    """Finite admitted workload, one compute in flight per device.

    Arrival offsets model requests arriving during execution; no launch order is
    computed in advance. ``serial`` uses the exact same task/data/backend path,
    admitting the next request only after the previous one finishes completely.
    A completion handle's ready() must mean *physical completion*, not enqueue.
    """
    if mode not in ('ready','serial'): raise ValueError('Unknown execution mode')
    arrivals = {r:float((arrivals or {}).get(r,0.)) for r in graph.requests}
    if any(not math.isfinite(v) or v<0 for v in arrivals.values()) or any(arrivals[a]>arrivals[b] for a,b in zip(graph.requests,graph.requests[1:])):
        raise ValueError('Requests must be ordered by nonnegative arrival time')
    if timeout_s<=0 or poll_s<0:raise ValueError('Invalid timeout/poll interval')
    state = ReadyState(graph); running = {}; records = []; admissions = []; next_request = 0
    # Serial admission must not scan the entire finite graph on every poll.
    # That host-only O(tasks) loop otherwise inflates the serial control as N grows.
    request_tasks = dict.fromkeys(graph.requests, 0)
    for task in graph.tasks: request_tasks[task.request] += 1
    admitted_tasks = 0
    started = time.perf_counter_ns()
    def stamp(): return time.perf_counter_ns()-started
    try:
        while state.completed < len(graph.tasks):
            progressed = False
            elapsed = stamp()/1e9
            if elapsed > timeout_s: raise TimeoutError('Ready queue execution timed out')
            while next_request < len(graph.requests):
                request = graph.requests[next_request]
                if elapsed < arrivals[request] or (mode=='serial' and next_request and state.completed < admitted_tasks):
                    break
                state.admit(request); admissions.append(dict(request=request,time_ns=stamp()))
                admitted_tasks += request_tasks[request]
                next_request += 1; progressed = True
                if mode=='serial': break
            for resource,(task,handle,record) in list(running.items()):
                if handle.ready():
                    handle.result()  # propagate worker/device failure before releasing dependencies
                    backend.complete(task)
                    if trace: record['completed_ns'] = stamp()
                    del running[resource]; state.finish(task.id); progressed = True
            for resource in RESOURCES:
                task = state.pop(resource)
                if task is None: continue
                record = dict(task=task.id, request=task.request, step=task.step, kind=task.kind,
                    resource=resource, deps=task.deps, started_ns=stamp(),
                    ready_requests=sorted({graph.tasks[v[2]].request for v in state.queues[resource]}))
                handle = backend.submit(task)
                if trace: record['submitted_ns']=stamp(); records.append(record)
                running[resource] = (task,handle,record); progressed = True
            if not progressed:
                if not running and next_request==len(graph.requests):
                    raise RuntimeError('No runnable tasks: dependency/state error')
                time.sleep(poll_s)
        return dict(mode=mode,seconds=stamp()/1e9,trace=records,admissions=admissions,
                    completed_tasks=state.completed,task_count=len(graph.tasks),
                    priority='oldest admitted request among ready tasks',
                    gpu_compute_inflight_limit=1)
    finally:
        # Exceptional paths drain physical operations before buffers may die.
        for task, handle, record in list(running.values()):
            try: handle.wait()
            except Exception: pass  # preserve the original failure, drain other resources too
