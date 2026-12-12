"""Run the unchanged production scheduler on a virtual hardware clock.

The scheduler's code object is reused with a private time namespace. Nothing is
patched globally, and no alternative ready ordering is invented by the model.
CPU physical completion, CUDA submission edges, FIFO and boundary waits remain
the same as OptimizedTorchTasks. Host and GPU work overlap within each region.
"""
from collections import defaultdict
import heapq
import math
from types import FunctionType

from helm.runtime.ready_optimized import execute_optimized
from .concurrent_cost import MeasuredCosts


class Clock:
    def __init__(self,poll_s):self.now=0.;self.events=[];self.poll_s=poll_s
    def perf_counter_ns(self):return round(self.now*1e9)
    def event(self,when):heapq.heappush(self.events,when)
    def sleep(self,seconds):
        quantum=max(seconds,self.poll_s)
        while self.events and self.events[0]<=self.now+1e-12:heapq.heappop(self.events)
        if self.events:
            ticks=max(1,math.ceil((self.events[0]-self.now)/quantum-1e-10))
            self.now+=ticks*quantum
        else:self.now+=quantum


class Completion:
    def __init__(self,backend,task,finish):self.backend=backend;self.task=task;self.finish=finish
    def ready(self):return self.backend.clock.now+1e-12>=self.finish
    def result(self):
        if not self.ready():raise RuntimeError('Premature physical completion in simulation')
        self.backend.retire(self.task)
    def wait(self):self.backend.clock.now=max(self.backend.clock.now,self.finish);self.result()


class VirtualHardware:
    def __init__(self,graph,cost,clock,*,trace=False):
        self.graph=graph;self.cost=cost;self.clock=clock;self.trace=trace
        self.tails=dict.fromkeys(('cpu','gpu','h2d','d2h'),0.)
        self.busy=dict.fromkeys(('host','cpu','gpu','h2d','d2h'),0.)
        self.finished={};self.values={};self.uses=dict(graph.consumers)
        self.allocated={};self.pool={};self.next_alloc=0;self.current=defaultdict(int);self.peak=defaultdict(int)
        self.copy_holds={};self.copy_bytes=0;self.records=[]
        self.cpu_task=None;self.previous_cpu_unit=None

    def host_duration(self,task,start):
        base=self.cost.host_seconds(task)
        if task.resource!='gpu' or self.cpu_task is None or self.tails['cpu']<=start:return base
        busy=self.cost.host_seconds(task,self.cost.kind(self.cpu_task))
        if not busy or busy==base:return base
        # CPU may finish halfway through this host submission. Integrate host
        # work at the measured co-run and idle rates, rather than charging an
        # entire submission at the co-run rate after CPU work has finished.
        overlap=min(busy,self.tails['cpu']-start)
        return overlap+base*max(0.,1-overlap/busy)

    def allocate(self,device,size,persistent=False):
        index=self.next_alloc;self.next_alloc+=1
        self.allocated[index]=[device,size,0,persistent];self.current[device]+=size
        self.peak[device]=max(self.peak[device],self.current[device]);return index

    def hold(self,index):self.allocated[index][2]+=1
    def drop(self,index):
        allocation=self.allocated[index];allocation[2]-=1
        if not allocation[2] and not allocation[3]:
            self.current[allocation[0]]-=allocation[1];del self.allocated[index]

    def outputs(self,task):
        for value in task.outputs:
            size=self.cost.output_bytes(value)
            if task.kind=='init' and self.cost.plan.resident_metadata and value.name in ('attention_mask','position_ids','cache_position'):
                # All equal-length requests share immutable step metadata.
                name='mask' if value.name=='attention_mask' else 'positions'
                key=('resident_metadata',value.device,name)
                if key not in self.pool:
                    amount=((self.cost.workload.context+self.cost.workload.steps)*self.cost.program.dtype_size
                            if name=='mask' else self.cost.workload.steps*8)
                    self.pool[key]=self.allocate(value.device,amount,True)
                allocation=self.pool[key]
            elif task.kind=='copy':
                # The real pool persists per request/name/shape across token steps.
                key=(value.request,value.name,value.device,size)
                if key not in self.pool:
                    self.pool[key]=self.allocate(value.device,size,True)
                    if task.resource=='h2d':self.allocate('cpu',size,True)
                allocation=self.pool[key]
            else:allocation=self.allocate(value.device,size)
            self.values[value]=allocation;self.hold(allocation)

    def submit_async(self,task,waits,record_event):
        start=self.clock.now;host=self.host_duration(task,start);host_end=start+host
        waited={h.task.id for h in waits}
        for dep in task.deps:
            parent=self.graph.tasks[dep]
            if 'cpu' in (task.resource,parent.resource):
                if self.finished[dep]>start+1e-12:raise RuntimeError('CPU edge released before physical completion')
            elif parent.resource!=task.resource and self.finished[dep]>start+1e-12 and dep not in waited:
                raise RuntimeError('Missing cross-stream device wait')
        self.busy['host']+=host
        dependencies=max([h.finish for h in waits]+[0.])
        if task.resource=='cpu':
            begin=max(self.tails['cpu'],start+(self.cost.profile['host']['worker_wake_s'] if self.cost.host else 0.))
            end=begin+self.cost.cpu_seconds(task,self.previous_cpu_unit);self.busy['cpu']+=end-begin
            self.cpu_task=task
            # Embedding reads one row, not its entire parameter table. Tiny
            # metadata/norm/finish tasks do not replace the last large weight
            # access. This is an immediate-reuse feature, not a full LLC model.
            ids=self.cost.plan.parts[task.stage]['units'] if task.kind=='compute' else ()
            if task.kind=='compute' and sum(self.cost.program.units[i].param_bytes for i in ids)>=2**20 and self.cost.kind(task)!='embedding':
                self.previous_cpu_unit=task.stage
        else:
            launches=self.cost.dma_launches(task) if task.kind=='copy' else self.cost.gpu_launches(task)
            end=max(self.tails[task.resource],dependencies)
            for offset,duration in launches:
                begin=max(end,start+offset*host)
                end=begin+duration;self.busy[task.resource]+=duration
            # A recorded event cannot execute before its host enqueue.
            end=max(end,host_end)
        self.tails[task.resource]=end;self.finished[task.id]=end
        self.outputs(task)
        if task.kind=='copy':
            allocation=self.values[task.inputs[0]];self.hold(allocation);self.copy_holds[task.id]=allocation
            self.copy_bytes+=sum(self.cost.sizes(task))
        self.clock.now=host_end+self.cost.overhead;self.busy['host']+=self.cost.overhead
        if record_event or task.resource=='cpu':self.clock.event(end)
        if self.trace:self.records.append(dict(task=task.id,request=task.request,step=task.step,resource=task.resource,
            kind=task.kind,host_start=start,host_end=host_end,physical_finish=end))
        return Completion(self,task,end) if record_event or task.resource=='cpu' else None

    def retire(self,task):
        if task.id in self.copy_holds:self.drop(self.copy_holds.pop(task.id))

    def complete(self,task):
        for value in task.inputs:
            self.uses[value]-=1
            if not self.uses[value]:self.drop(self.values.pop(value))
        for value in task.outputs:
            if not self.uses.get(value,0):self.drop(self.values.pop(value))

    def drain_async(self):self.clock.now=max([self.clock.now]+list(self.tails.values()))

    def wait_for_progress(self,seconds):
        # Only CPU future completion signals the condition; CUDA events are
        # still polled by the same production coordinator when CPU is idle.
        if self.tails['cpu']>self.clock.now:
            self.clock.now=min(self.clock.now+seconds,self.tails['cpu'])
        else:self.clock.sleep(seconds)


def simulate(plan,profile,workload,*,mode='ready',host=True,trace=False,arrivals=None):
    graph=plan.graph(range(workload.requests),workload.steps)
    cost=MeasuredCosts(plan.program,profile,workload,host=host,mode=mode,plan=plan)
    if plan.resident_metadata != profile.get('runtime',{}).get('resident_metadata',False):
        raise ValueError('Metadata compiler mode must match calibrated runtime profile')
    clock=Clock(profile['host']['poll_s'] if host else 1e-9);backend=VirtualHardware(graph,cost,clock,trace=trace)
    for value in (arrivals or {}).values():clock.event(value)
    function=FunctionType(execute_optimized.__code__,{**execute_optimized.__globals__,'time':clock},
                          'simulated_execute',execute_optimized.__defaults__,execute_optimized.__closure__)
    function.__kwdefaults__=execute_optimized.__kwdefaults__.copy()
    result=function(graph,backend,mode=mode,trace=trace,arrivals=arrivals,timeout_s=1e9,poll_s=.00005 if host else 0.,
                    wait_for_progress=backend.wait_for_progress if host and profile.get('runtime',{}).get('completion_notifications') else None)
    if backend.values or backend.copy_holds:raise RuntimeError('Simulated activation lifetime leak')
    setup=(profile['host'].get('setup_fixed_s',0.)+profile['host'].get('setup_per_task_s',0.)*len(graph.tasks)) if host else 0.
    total=result['seconds']+setup
    return dict(seconds=total,engine_seconds=result['seconds'],setup_seconds=setup,
        tokens_per_second=workload.requests*workload.steps/total,
        busy_seconds=backend.busy,peak_activation_bytes=dict(backend.peak),
        copy_bytes=backend.copy_bytes,events_recorded=result['events_recorded'],
        event_queries=result['event_queries'],completed_tasks=result['completed_tasks'],
        task_count=result['task_count'],schedule=backend.records if trace else [],
        scheduler_code='helm.runtime.ready_optimized.execute_optimized',
        limitations='Conditional measured service times when supplied; immediate CPU weight reuse, not a full cache/GIL/DRAM simulator')
