"""Measured costs for a fixed-shape multi-graph placement simulation."""
from dataclasses import dataclass
import math

from .ready_placement import value_sizes


@dataclass(frozen=True)
class Workload:
    requests: int = 4
    context: int = 64
    steps: int = 32
    capacity: int = 4
    seed_copies: int = 1

    def __post_init__(self):
        if any(type(v) is not int or v<1 for v in (self.requests,self.context,self.steps,self.capacity)):
            raise ValueError('Positive integer workload dimensions required')
        if self.capacity<self.requests or type(self.seed_copies) is not int or self.seed_copies<0:raise ValueError('Invalid resident request capacity')


class MeasuredCosts:
    """No throughput fitting: per-type/unit CPU, host and device launch samples."""
    def __init__(self,program,profile,workload,*,host=True,mode='ready',plan=None):
        self.program=program;self.profile=profile;self.workload=workload;self.host=host;self.mode=mode
        self.plan=plan
        for resource in ('cpu','gpu'):
            if resource not in profile:raise ValueError(f'Missing {resource} profile')

    def kind(self,task):
        if task.kind in ('init','finish'):return task.kind
        if self.plan is not None:
            ids=self.plan.parts[task.stage]['units']
            if len(ids)>1:return 'group:'+','.join(map(str,ids))
        unit=self.program.units[task.stage]
        if self.plan is not None:unit=self.program.units[self.plan.parts[task.stage]['units'][0]]
        # First QKV owns rotary computation in the ungrouped frontend.
        return 'qkv_rope' if unit.unit_type=='qkv' and unit.layer_start==0 else unit.unit_type

    def compute(self,task):
        table=self.profile['cpu' if task.resource=='cpu' else 'gpu'];key=self.kind(task)
        if task.kind=='compute' and self.plan is not None:
            ids=self.plan.parts[task.stage]['units'];group=','.join(map(str,ids))
            if group in table.get('groups',{}):return table['groups'][group]
            if len(ids)>1:raise ValueError(f'Missing measured group service: {task.resource}/{group}')
            unit_id=ids[0]
        else:unit_id=task.stage
        if str(unit_id) in table.get('units',{}):return table['units'][str(unit_id)]
        return table[key]

    def sizes(self,task):
        return value_sizes(self.program,task.inputs[0].name,
                           self.workload.context+task.step+1)

    def host_seconds(self,task,cpu_kind=None):
        if not self.host:return 0.
        if task.resource=='cpu':return self.profile['host']['cpu_submit_s']
        if task.kind=='compute':
            sample=self.compute(task)
            return sample.get('host_by_cpu',{}).get(cpu_kind,sample['host_s'])
        sizes=self.sizes(task);link=self.profile['links'][task.resource]
        key=','.join(map(str,sizes))
        if key in link.get('host_shapes',{}):return link['host_shapes'][key]
        return link['host_tensor_s']*len(sizes)+sum(sizes)/link['host_bandwidth_bytes_s']

    def gpu_launches(self,task):
        sample=self.compute(task)
        return sample['launches']

    def cpu_seconds(self,task,previous_unit=None):
        sample=self.compute(task)
        phase='serial' if not self.host or self.mode=='serial' or self.workload.requests==1 else f'R{self.workload.requests}'
        reuse='repeat' if task.kind=='compute' and task.stage==previous_unit else 'switch'
        return sample.get('cpu_by_context',{}).get(f'{phase}/{reuse}',sample['cpu_s'])

    def dma_launches(self,task):
        sizes=self.sizes(task);link=self.profile['links'][task.resource]
        total=len(sizes)
        return [(j/max(total,1),link['latency_s']+size/link['bandwidth_bytes_s']) for j,size in enumerate(sizes)]

    def output_bytes(self,value):
        if value.name=='@logits':return self.program.config.vocab_size*self.program.dtype_size
        return sum(value_sizes(self.program,value.name,self.workload.context+value.step+1))

    @property
    def overhead(self):return self.profile['host']['coordinator_s'] if self.host else 0.


def validate_profile(profile):
    """Reject missing/nonphysical costs rather than silently using free operators."""
    for resource in ('cpu','gpu'):
        required=set() if profile.get('schema')=='grouped-v1' else {'embedding','qkv_rope','qkv','attention','mlp_up','mlp_down','norm','output'}
        if resource=='cpu':required|={'init','finish'}
        if required-set(profile[resource]):raise ValueError(f'Incomplete {resource} operation profile')
        samples=[(name,sample) for name,sample in profile[resource].items() if name not in ('units','groups')]
        samples.extend(profile[resource].get('groups',{}).items())
        for name,sample in samples:
            fields=('cpu_s',) if resource=='cpu' else ('host_s',)
            if any(not math.isfinite(sample[k]) or sample[k]<0 for k in fields):raise ValueError('Invalid compute cost')
            for field in ('host_by_cpu','cpu_by_context'):
                if any(not math.isfinite(v) or v<0 for v in sample.get(field,{}).values()):raise ValueError('Invalid conditional cost')
            if resource=='gpu':
                if not sample['launches']:raise ValueError('GPU operation has no measured launches')
                if any(not 0<=a<=1 or not math.isfinite(b) or b<0 for a,b in sample['launches']):raise ValueError('Invalid GPU launch profile')
    for link in profile['links'].values():
        if link['latency_s']<0 or link['bandwidth_bytes_s']<=0 or link['host_bandwidth_bytes_s']<=0:
            raise ValueError('Invalid transfer profile')
    for key in ('cpu_submit_s','worker_wake_s','coordinator_s','poll_s'):
        if not math.isfinite(profile['host'][key]) or profile['host'][key]<0:raise ValueError('Invalid host profile')
    if profile['memory']['reserve_bytes']<0:raise ValueError('Invalid memory reserve')
