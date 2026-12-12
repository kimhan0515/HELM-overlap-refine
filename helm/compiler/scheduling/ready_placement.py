"""Small measured-cost placement baseline for the ready-queue runtime.

No beam search, fitted objective or online migration. Enumerate CPU prefixes and
single-operation families, charge real live cross-device edges, and minimize a
resource/recurrence interval proxy. This is a first policy, not an optimal scheduler.
Blocking isolated GPU timings include host overhead; the proxy is not a proven
lower bound on the real concurrent runtime.
"""
from .ready_graph import compile_tasks


def candidates(program,extra=()):
    n=len(program.units);layers=len(program.layers);result={}
    result['all_gpu']=tuple(['cuda']*n)
    for blocks in range(1,min(8,layers)+1):
        result[f'prefix_{blocks}']=tuple(['cpu']*(1+4*blocks)+['cuda']*(n-1-4*blocks))
    for kind in ('mlp_up','mlp_down'):
        for count in range(1,min(8,layers)+1):
            p=['cuda']*n;p[0]='cpu'
            for u in program.units:
                if u.unit_type==kind and u.layer_start<count:p[u.unit_id]='cpu'
            result[f'{kind}_{count}']=tuple(p)
    p=['cuda']*n;p[0]=p[-1]='cpu';result['cpu_head']=tuple(p)
    for name,placement in extra:result[name]=tuple(placement)
    return result


def memory(program,placement,context,steps,requests):
    gpu=[u for u,d in zip(program.units,placement) if d=='cuda']
    weights=sum(u.param_bytes for u in gpu)
    kv=sum(u.kv_bytes_per_token for u in gpu)*(context+steps)*requests
    # Same 5%+200MiB reserve convention as HELM, with an explicit common
    # activation/workspace allowance. Apply this gate to every new candidate.
    cfg=program.config;ds=program.dtype_size
    activation=32*2**20+context*cfg.vocab_size*ds+requests*4*cfg.intermediate_size*ds
    reserve=int(.05*(weights+activation))+200*2**20
    return dict(weights=weights,kv=kv,activation=activation,reserve=reserve,total=weights+kv+activation+reserve)


def value_sizes(program,name,context):
    if name=='@token':return [8]
    spec=program.specs[name]
    if spec=='mask':return [context*program.dtype_size]
    def leaves(s):return [s] if isinstance(s,int) else [n for v in s for n in leaves(v)]
    return leaves(spec)


def value_bytes(program,name,context):
    return sum(value_sizes(program,name,context))


def score(program,placement,profile,context,steps,requests):
    totals={'cpu':0.,'cuda':0.};used=set()
    for layer in range(len(program.layers)):
        ids=list(range(1+4*layer,5+4*layer))
        devices={placement[i] for i in ids}
        if len(devices)==1:
            device=next(iter(devices));totals[device]+=profile[device]['block'];used.update(ids)
    for index,unit in enumerate(program.units):
        if index not in used:totals[placement[index]]+=profile[placement[index]][unit.unit_type]
    compiled=compile_tasks(program,placement,group_adjacent=True,coalesce_blocks=True,max_group_units=4)
    graph=compiled.graph(range(1),1)
    copy_s=0.;payload=0;calls=0;copy_tasks=0
    for task in graph.tasks:
        if task.kind!='copy':continue
        sizes=value_sizes(program,task.inputs[0].name,context+steps//2)
        link=profile['links'][task.resource]
        copy_s+=sum(link['latency_s']+size/link['bandwidth_bytes_per_s'] for size in sizes)
        payload+=sum(sizes);calls+=len(sizes);copy_tasks+=1
    latency=totals['cpu']+totals['cuda']+copy_s
    return dict(cpu_s=totals['cpu'],gpu_s=totals['cuda'],copy_s=copy_s,
        bytes_per_token=payload,copies_per_token=calls,copy_tasks_per_token=copy_tasks,serial_s=latency,
        interval_s=max(totals['cpu'],totals['cuda'],copy_s,latency/requests),
        stage_count=len(compiled.stages))


def choose(program,profile,context,steps,requests,budget_bytes,extra=()):
    choices=[]
    for name,placement in candidates(program,extra).items():
        footprint=memory(program,placement,context,steps,requests)
        if footprint['total']>budget_bytes:continue
        estimate=score(program,placement,profile,context,steps,requests)
        choices.append(dict(name=name,placement=placement,memory=footprint,**estimate))
    if not choices:raise MemoryError('No feasible candidate in the small placement family')
    return dict(selected=min(choices,key=lambda v:(v['interval_s'],v['copies_per_token'],v['name'])),
                alternatives=choices,objective='min measured resource/recurrence interval proxy',
                limitations='Isolated same-shape costs; no concurrent-interference fit; finite template candidates')
