"""Small profile-guided probe: keep CPU work count, spread its GPU intervals."""
import math


def spaced_mlp_up(program,gpu_cost_s,count=2):
    """Place CPU embedding plus equally sized MLPUp cuts near GPU quantiles.

    Costs may be measured GPU service proxies (including host dispatch). This
    is a hypothesis-generating heuristic, not a throughput-optimal scheduler.
    It neither increases CPU offload count nor tunes itself on eval throughput.
    """
    if len(gpu_cost_s)!=len(program.units) or any(not math.isfinite(v) or v<0 for v in gpu_cost_s):
        raise ValueError('Finite nonnegative GPU cost required for each region')
    candidates=[u for u in program.units if u.unit_type=='mlp_up']
    if type(count) is not int or not 1<=count<=len(candidates):raise ValueError('Invalid CPU cut count')
    if len({u.param_bytes for u in candidates})!=1:raise ValueError('Equal-size MLPUp regions required')
    total=sum(gpu_cost_s)
    if total<=0:raise ValueError('Positive GPU service cost required')
    prefix=[];elapsed=0.
    for cost in gpu_cost_s:prefix.append(elapsed);elapsed+=cost
    available={u.unit_id for u in candidates};chosen=[]
    targets=[total*(2*j+1)/(2*count) for j in range(count)]
    for target in targets:
        unit=min(available,key=lambda i:(abs(prefix[i]-target),i))
        chosen.append(unit);available.remove(unit)
    placement=['cuda']*len(program.units);placement[0]='cpu'
    for unit in chosen:placement[unit]='cpu'
    actual=[cost if device=='cuda' else 0. for cost,device in zip(gpu_cost_s,placement)]
    cuts=[sum(actual[:i]) for i in sorted(chosen)];gpu_total=sum(actual)
    gaps=[b-a for a,b in zip(cuts,cuts[1:])]+[gpu_total-cuts[-1]+cuts[0]]
    return dict(placement=placement,cpu_mlp_up_units=sorted(chosen),
        cpu_mlp_up_layers=[program.units[i].layer_start for i in sorted(chosen)],
        targets_s=targets,estimated_gpu_intervals_s=gaps,
        scope='Fixed CPU region count and size; GPU interval spacing probe only')
