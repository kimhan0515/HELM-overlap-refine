"""Serializable task/data dependencies; device placement is an explicit input.

This pass does not optimize an objective or prescribe per-device task order.
Compute tasks within each graph/token form a chain. Transfers are explicit
nodes and replicas are shared by consumers on the same device.
"""
from dataclasses import asdict, dataclass
import itertools

from helm.compiler.lowering.stage_fx_builder import StageFXBuilder
from helm.compiler.partition.parition_plan import PartitionPlan, StageSpec


@dataclass(frozen=True)
class Value:
    """Identify one device-local replica of a request's intermediate value."""

    request: int
    step: int
    name: str
    device: str


@dataclass(frozen=True)
class Task:
    id: int
    request: int
    step: int
    kind: str
    resource: str
    deps: tuple = ()
    inputs: tuple = ()
    outputs: tuple = ()
    stage: int = -1


@dataclass
class TaskGraph:
    tasks: list
    requests: tuple

    def __post_init__(self):
        if len(set(self.requests)) != len(self.requests):
            raise ValueError('Duplicate request ID')
        producers = {}
        self.successors = [[] for _ in self.tasks]
        self.consumers = {}
        for index, task in enumerate(self.tasks):
            if task.id != index or task.request not in self.requests:
                raise ValueError('Invalid task identity')
            if task.resource not in ('cpu', 'gpu', 'h2d', 'd2h'):
                raise ValueError('Unknown task resource')
            if len(set(task.deps)) != len(task.deps) or any(d < 0 or d >= index for d in task.deps):
                raise ValueError('Task dependencies must be unique, earlier task IDs')
            for dep in task.deps:
                if self.tasks[dep].request != task.request:
                    raise ValueError('Requests must have independent dataflow')
                self.successors[dep].append(index)
            for value in task.inputs:
                if value not in producers or producers[value] not in task.deps:
                    raise ValueError('Input lacks a direct producer dependency')
                self.consumers[value] = self.consumers.get(value, 0) + 1
            for value in task.outputs:
                if value.request != task.request or value in producers:
                    raise ValueError('Invalid/duplicate output producer')
                producers[value] = index

    def to_dict(self):
        return dict(requests=self.requests, tasks=[asdict(t) for t in self.tasks],
                    dispatch='runtime oldest admitted ready request',
                    compute_chain_per_token=True)


@dataclass
class CompiledTasks:
    program: object
    stages: list
    parts: list
    placement: tuple
    resident_metadata: bool = False

    def graph(self, request_ids, steps, capture_logits=False):
        """Instantiate the stage template for a group of independent requests."""
        request_ids = tuple(request_ids)
        if steps < 1:
            raise ValueError('Positive token count required')
        tasks = []
        def add(request, step, kind, resource, deps=(), inputs=(), outputs=(), stage=-1):
            task = Task(len(tasks), request, step, kind, resource,
                        tuple(sorted(set(deps))), tuple(inputs), tuple(outputs), stage)
            tasks.append(task)
            return task.id
        external = ('input_ids', 'attention_mask', 'position_ids', 'cache_position')
        for request in request_ids:
            previous = None
            for step in range(steps):
                def ref(name, device): return Value(request, step, name, device)
                metadata = external[1:] if self.resident_metadata else ()
                # The previous finish commits the token needed to start this step.
                init = add(request, step, 'init', 'cpu', () if previous is None else (previous,),
                           outputs=[ref(n, 'cpu') for n in external]
                                   + [ref(n, 'cuda') for n in metadata])
                producers = {n: ('cpu', init) for n in external}
                replicas = {(n, 'cpu'): init for n in external}
                replicas.update({(n, 'cuda'): init for n in metadata})
                def materialize(name, device):
                    # All consumers on the destination share one copy and its dependency.
                    key = (name, device)
                    if key not in replicas:
                        src, dep = producers[name]
                        replicas[key] = add(request, step, 'copy', 'h2d' if device == 'cuda' else 'd2h',
                            (dep,), (ref(name, src),), (ref(name, device),))
                    return ref(name, device), replicas[key]
                last = init
                for part in self.parts:
                    values = [materialize(n, part['device']) for n in part['inputs']]
                    names = [n for n in part['outputs'] if n not in external]
                    if part['id'] == len(self.parts)-1:
                        names = ['@token'] + (['@logits'] if capture_logits else [])
                    last = add(request, step, 'compute', 'gpu' if part['device']=='cuda' else 'cpu',
                        [last] + [dep for _, dep in values], [v for v, _ in values],
                        [ref(n, part['device']) for n in names], part['id'])
                    for name in names:
                        producers[name] = (part['device'], last)
                        replicas[(name, part['device'])] = last
                values = [materialize(n, 'cpu') for n in ['@token'] + (['@logits'] if capture_logits else [])]
                previous = add(request, step, 'finish', 'cpu',
                    [last] + [dep for _, dep in values], [v for v, _ in values])
        return TaskGraph(tasks, tuple(request_ids))


def compile_tasks(program, placement, *, group_adjacent=False, coalesce_blocks=False,
                  max_group_units=None, max_group_units_by_device=None,
                  resident_metadata=False, lower=True):
    """Lower fixed CPU/GPU assignments through HELM's FX stage builder.

    Each region is a dispatch point by default. Optional grouping joins only
    adjacent same-device regions; complete-block fusion is independently opt-in.
    ``lower=False`` returns a graph-only compiler plan with no executable stages.
    """
    placement = tuple(placement)
    if len(placement) != len(program.units) or set(placement)-{'cpu','cuda'}:
        raise ValueError('One CPU/cuda placement required for each region')
    if max_group_units is not None and (type(max_group_units) is not int or max_group_units<1 or not group_adjacent):
        raise ValueError('A positive group cap requires adjacent grouping')
    caps = dict(max_group_units_by_device or {})
    if set(caps)-{'cpu', 'cuda'} or (caps and not group_adjacent):
        raise ValueError('Device group caps require CPU/cuda adjacent grouping')
    if any(v is not None and (type(v) is not int or v<1) for v in caps.values()):
        raise ValueError('Device group caps must be positive integers or None')
    groups=[]
    for index,unit in enumerate(program.units):
        cap = caps.get(placement[index], max_group_units)
        # Start groups at decoder boundaries so a whole block can retain its
        # native implementation. A cap of 8 may join two complete blocks.
        boundary=(unit.layer_start is not None and index>0 and
                  program.units[index-1].layer_start!=unit.layer_start)
        start=(not groups or not group_adjacent or placement[index]!=placement[groups[-1][0]] or
               (cap is not None and len(groups[-1])>=cap) or
               (cap is not None and boundary and
                (program.units[groups[-1][0]].layer_start is None or len(groups[-1])%4!=0)))
        if start:groups.append([])
        groups[-1].append(index)
    plan = PartitionPlan([StageSpec(i, placement[ids[0]], [program.units[j] for j in ids])
                          for i, ids in enumerate(groups)])
    builder = StageFXBuilder(program.gm, program.graph, program.units, plan)
    nodes, devices = builder._compute_stages()
    owner = builder.fx_to_stage
    parts = []
    for spec in plan.stages:
        inputs, outputs = [], []
        for node in nodes[spec.stage_id]:
            if node.op == 'placeholder': inputs.append(node.name)
            inputs.extend(arg.name for arg in node.all_input_nodes if owner[arg] != spec.stage_id)
            if node.op != 'output' and any(owner[user] != spec.stage_id for user in node.users):
                outputs.append(node.name)
        parts.append(dict(id=spec.stage_id, device=devices[spec.stage_id],
            inputs=list(dict.fromkeys(inputs)), outputs=list(dict.fromkeys(outputs)),
            units=[u.unit_id for u in spec.units]))
    stages = program.lower_plan(plan, coalesce=coalesce_blocks) if lower else []
    return CompiledTasks(program, stages, parts, placement, resident_metadata=resident_metadata)
