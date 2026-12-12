"""Select fixed placements by simulating the deployed multi-graph runtime."""
from dataclasses import dataclass,replace
import math

from .concurrent_cost import Workload,validate_profile
from .concurrent_sim import simulate
from .ready_graph import compile_tasks


@dataclass(frozen=True)
class MemoryBudget:
    gpu_bytes: int
    cpu_bytes: int = 48*2**30

    def __post_init__(self):
        if self.gpu_bytes<=0 or self.cpu_bytes<=0:raise ValueError('Positive memory budgets required')


def residency(program,placement,profile,workload,peak=None):
    weights=dict(cpu=0,cuda=0);kv=dict(cpu=0,cuda=0)
    for unit,device in zip(program.units,placement):
        weights[device]+=unit.param_bytes
        kv[device]+=unit.kv_bytes_per_token
    tokens=workload.capacity*(workload.context+workload.steps)
    seeds=workload.capacity*workload.seed_copies*workload.context
    result={}
    for device in ('cpu','cuda'):
        activation=(peak or {}).get(device,0)
        reserve=profile['memory']['reserve_bytes'] if device=='cuda' else profile['memory'].get('cpu_reserve_bytes',0)
        seed_kv=(sum(kv.values()) if device=='cpu' else 0) if profile['memory'].get('seed_storage')=='cpu' else kv[device]
        kv_bytes=kv[device]*tokens+seed_kv*seeds
        result[device]=dict(weights=weights[device],kv=kv_bytes,
            peak_activation_and_pool=activation,reserve=reserve,
            total=weights[device]+kv_bytes+activation+reserve)
    return result


def candidate_family(program):
    """Finite predeclared families; no eval-time throughput hill climbing."""
    n=len(program.units);layers=len(program.layers);result={};seen=set()
    def add(name,cpu,embedding=True):
        placement=['cuda']*n
        for i in cpu:placement[i]='cpu'
        if embedding:placement[0]='cpu'
        key=tuple(placement)
        if key not in seen:result[name]=key;seen.add(key)
    add('all_gpu',[],False);add('embedding_only',[])
    counts=[k for k in (1,2,3,4,6,8,12,16,24,32) if k<=layers]
    for kind in ('mlp_up','mlp_down','qkv','attention'):
        units=[u.unit_id for u in program.units if u.unit_type==kind]
        for count in counts:
            spread=[units[min(layers-1,int((j+.5)*layers/count))] for j in range(count)]
            add(f'{kind}_prefix_{count}',units[:count])
            add(f'{kind}_spaced_{count}',spread)
            add(f'{kind}_suffix_{count}',units[-count:])
    for count in (1,2,3,4,6,8):
        if count<=layers:add(f'block_prefix_{count}',range(1,1+4*count))
    ups=[u.unit_id for u in program.units if u.unit_type=='mlp_up']
    for embedding in (True,False):
        for count in (0,1,2,3,4,6,8,12,16):
            if count<=layers:add(f'head_up_{count}_embed_{int(embedding)}',[n-2,n-1]+ups[:count],embedding)
    for count in (1,2,3,4):
        if count<=layers:add(f'head_block_prefix_{count}',[n-2,n-1]+list(range(1,1+4*count)))
    for kind in ('mlp_down','qkv','attention'):
        units=[u.unit_id for u in program.units if u.unit_type==kind]
        for count in (4,8,12,16,24,32):
            if count<=layers:add(f'head_{kind}_{count}',[n-2,n-1]+units[:count])
    return result


def select(program,profile,workload,budget,*,candidates=None,objectives=('throughput','latency','no_host'),trace=False):
    """Same memory-feasible family for every objective, using deployment capacity.

    throughput: ready execution with the requested concurrency; latency: one
    graph at a time; no_host: ablation dropping host submission/dispatch costs.
    None uses measured evaluation makespans to select a candidate.
    """
    validate_profile(profile)
    if set(objectives)-{'throughput','latency','no_host'}:raise ValueError('Unknown placement objective')
    family=candidate_family(program) if candidates is None else candidates
    ranked=[];rejected=[]
    memory_work=replace(workload,requests=workload.capacity)
    def fits(m):return m['cuda']['total']<=budget.gpu_bytes and m['cpu']['total']<=budget.cpu_bytes
    for name,placement in family.items():
        placement=tuple(placement)
        if len(placement)!=len(program.units) or set(placement)-{'cpu','cuda'}:raise ValueError('Invalid candidate placement')
        lower=residency(program,placement,profile,memory_work)
        if not fits(lower):
            rejected.append(dict(name=name,reason='resident weights/KV/reserve',memory=lower));continue
        plan=compile_tasks(program,placement,lower=False)
        memory_schedule=simulate(plan,profile,memory_work)
        footprint=residency(program,placement,profile,memory_work,memory_schedule['peak_activation_bytes'])
        if not fits(footprint):
            rejected.append(dict(name=name,reason='activation/pool liveness peak',memory=footprint));continue
        scores={}
        for objective in objectives:
            shape=replace(workload,requests=1) if objective=='latency' else workload
            result=(memory_schedule if objective=='throughput' and shape==memory_work and not trace else
                    simulate(plan,profile,shape,host=objective!='no_host',trace=trace))
            scores[objective]=result
        ranked.append(dict(name=name,placement=placement,memory=footprint,scores=scores,
            cpu_units=[i for i,d in enumerate(placement) if d=='cpu'],
            dispatch_points=len(plan.parts)))
    if not ranked:raise MemoryError('No candidate fits the common deployment memory model')
    selected={objective:min(ranked,key=lambda row:(row['scores'][objective]['seconds'],row['name']))
              for objective in objectives}
    return dict(selected=selected,alternatives=ranked,rejected=rejected,
        objective='Predicted finite multi-graph completion time on unchanged runtime',
        workload=workload.__dict__,budget=budget.__dict__,
        memory_rule='Common measured workspace/allocator reserve + capacity-scaled KV/seeds + simulated activation and transfer-pool peak',
        limitations='Fixed-shape profiles and finite candidate family; no throughput fitting or optimality guarantee')
