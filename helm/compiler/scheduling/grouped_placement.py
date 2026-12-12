"""Joint placement/grouping selection using independently measured services.

Each profile describes grouped CPU work, producer work and GPU kernels on the
same deployed runtime. Calibration completion times are not objective inputs.
Use a separate held-out run to establish actual gains over an incumbent.
"""
from dataclasses import replace

from .concurrent_cost import validate_profile
from .concurrent_placement import residency
from .concurrent_sim import simulate
from .ready_graph import compile_tasks


def select_grouped(program, candidates, profiles, workload, budget):
    rows = []
    rejected = []
    names = [row['name'] for row in candidates]
    if len(set(names)) != len(names):
        raise ValueError('Unique candidate names required')
    capacity = replace(workload, requests=workload.capacity)
    for spec in candidates:
        name = spec['name']
        profile = profiles[name]
        validate_profile(profile)
        placement = tuple(spec['placement'])
        compiler = spec.get('compiler', {})
        plan = compile_tasks(program, placement, lower=False, **compiler)
        footprint = residency(program, placement, profile, capacity)
        def fits(memory):
            return memory['cuda']['total'] <= budget.gpu_bytes and memory['cpu']['total'] <= budget.cpu_bytes
        if not fits(footprint):
            rejected.append(dict(name=name, reason='resident weights/KV/reserve', memory=footprint))
            continue
        resident = simulate(plan, profile, capacity)
        footprint = residency(program, placement, profile, capacity, resident['peak_activation_bytes'])
        if not fits(footprint):
            rejected.append(dict(name=name, reason='activation/transfer pool peak', memory=footprint))
            continue
        actual = resident if capacity == workload else simulate(plan, profile, workload)
        serial = simulate(plan, profile, replace(workload, requests=1))
        no_host = simulate(plan, profile, workload, host=False)
        rows.append(dict(name=name, placement=placement, compiler=compiler,
            compute_tasks=len(plan.parts), memory=footprint,
            scores=dict(throughput=actual, latency=serial, no_host=no_host)))
    if not rows:
        raise MemoryError('No measured grouped candidate fits deployment capacity')
    selected = {key: min(rows, key=lambda r: (r['scores'][key]['seconds'], r['name']))
                for key in ('throughput', 'latency', 'no_host')}
    return dict(selected=selected, alternatives=rows, rejected=rejected,
        workload=workload.__dict__, budget=budget.__dict__,
        objective='Minimize predicted outer multi-graph completion time / generated tokens at deployed N,K',
        variables='CPU/GPU placement and per-device adjacent grouping',
        invariant='Original request-age ready priority, stream FIFO, physical CPU readiness and autoregressive feedback',
        limitations='Finite measured candidate family; conditional service model; predictions require held-out validation')
