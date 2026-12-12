"""Llama/Qwen3 graph with four resident regions per decoder, using HELM lowering.

Only the attention-output region owns KV. QKV crossings move the current token,
not cached keys/values. Regions have disjoint parameters and preserve HF math.
"""
from dataclasses import dataclass
import threading

import torch
from torch import nn, fx
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, eager_attention_forward, ALL_ATTENTION_FUNCTIONS

from helm.compiler.IR.graph import HelmGraph
from helm.compiler.partition.partition_units import PartitionUnit
from helm.compiler.partition.parition_plan import PartitionPlan, StageSpec
from helm.compiler.lowering.stage_fx_builder import StageFXBuilder


class QKV(nn.Module):
    kind = 'qkv'

    def __init__(self, layer):
        super().__init__()
        self.norm = layer.input_layernorm
        attn = layer.self_attn
        self.q_proj, self.k_proj, self.v_proj = attn.q_proj, attn.k_proj, attn.v_proj
        self.head_dim = attn.head_dim
        # Qwen3 normalizes each query/key head before RoPE. These parameters
        # must stay with QKV, including when QKV and attention are split.
        self.q_norm = getattr(attn, 'q_norm', nn.Identity())
        self.k_norm = getattr(attn, 'k_norm', nn.Identity())

    def forward(self, hidden, rope):
        residual = hidden
        hidden = self.norm(hidden)
        shape = (*hidden.shape[:-1], -1, self.head_dim)
        query = self.q_norm(self.q_proj(hidden).view(shape)).transpose(1, 2)
        key = self.k_norm(self.k_proj(hidden).view(shape)).transpose(1, 2)
        value = self.v_proj(hidden).view(shape).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, *rope)
        return query, key, value, residual


class Attention(nn.Module):
    kind = 'attention'

    def __init__(self, layer, local):
        super().__init__()
        attn = layer.self_attn
        self.o_proj = attn.o_proj
        self.layer_idx = attn.layer_idx
        self.num_key_value_groups = attn.num_key_value_groups
        self.scaling = attn.scaling
        self.implementation = attn.config._attn_implementation
        self.is_causal = attn.is_causal
        self.local = local

    def forward(self, packed, mask, cache_position, rope):
        query, key, value, residual = packed
        cache = self.local.cache
        key, value = cache.update(key, value, self.layer_idx,
            {'cos': rope[0], 'sin': rope[1], 'cache_position': cache_position})
        interface = eager_attention_forward if self.implementation == 'eager' else ALL_ATTENTION_FUNCTIONS[self.implementation]
        hidden, _ = interface(self, query, key, value, mask,
            dropout=0.0, scaling=self.scaling)
        hidden = hidden.reshape(*residual.shape[:-1], -1).contiguous()
        return residual + self.o_proj(hidden)


class MLPUp(nn.Module):
    kind = 'mlp_up'

    def __init__(self, layer):
        super().__init__()
        self.norm = layer.post_attention_layernorm
        self.gate_proj, self.up_proj = layer.mlp.gate_proj, layer.mlp.up_proj
        self.act_fn = layer.mlp.act_fn

    def forward(self, hidden):
        residual = hidden
        hidden = self.norm(hidden)
        return self.act_fn(self.gate_proj(hidden)) * self.up_proj(hidden), residual


class MLPDown(nn.Module):
    kind = 'mlp_down'

    def __init__(self, layer):
        super().__init__()
        self.down_proj = layer.mlp.down_proj

    def forward(self, packed):
        hidden, residual = packed
        return residual + self.down_proj(hidden)


class Wrapper(nn.Module):
    def __init__(self, model, local):
        super().__init__()
        if model.config.model_type not in {'llama', 'qwen3'}:
            raise ValueError('Region frontend supports Llama and Qwen3 models')
        if any(getattr(layer.self_attn, 'sliding_window', None) is not None
               for layer in model.model.layers):
            raise ValueError('Region frontend requires full attention, without sliding windows')
        if model.config._attn_implementation not in {'eager','sdpa'}:
            raise ValueError('Initial region frontend supports eager and SDPA attention')
        self.embed_tokens = model.model.embed_tokens
        self.rotary_emb = model.model.rotary_emb
        self.regions = nn.ModuleList([region for layer in model.model.layers for region in
            (QKV(layer), Attention(layer, local), MLPUp(layer), MLPDown(layer))])
        self.norm, self.lm_head = model.model.norm, model.lm_head

    def forward(self, input_ids, attention_mask, position_ids, cache_position):
        hidden = self.embed_tokens(input_ids)
        rope = self.rotary_emb(hidden, position_ids=position_ids)
        for i in range(0, len(self.regions), 4):
            packed = self.regions[i](hidden, rope)
            hidden = self.regions[i + 1](packed, attention_mask, cache_position, rope)
            packed = self.regions[i + 2](hidden)
            hidden = self.regions[i + 3](packed)
        return {'logits': self.lm_head(self.norm(hidden))}


class Tracer(fx.Tracer):
    def is_leaf_module(self, module, name):
        return not isinstance(module, Wrapper)


class ResidentBlock(nn.Module):
    """Retain the original HF block when a cut does not split this block."""
    def __init__(self, layer, local):
        super().__init__()
        self.layer, self.local = layer, local

    def forward(self, hidden, mask, cache_position, rope):
        return self.layer(hidden, attention_mask=mask, cache_position=cache_position,
            position_embeddings=rope, past_key_values=self.local.cache, use_cache=True)


def tree_sizes(spec):
    if isinstance(spec, int):
        return [spec]
    return [size for child in spec for size in tree_sizes(child)]


@dataclass
class Program:
    wrapper: Wrapper
    gm: fx.GraphModule
    graph: HelmGraph
    units: list
    targets: dict
    specs: dict
    config: object
    layers: list
    local: object
    dtype_size: int

    def plan(self, cut):
        if not 1 <= cut < len(self.units):
            raise ValueError('CPU prefix and nonempty GPU suffix required')
        return PartitionPlan([StageSpec(0, 'cpu', self.units[:cut]), StageSpec(1, 'cuda', self.units[cut:])])

    def stages(self, cut, coalesce=True):
        return self.lower_plan(self.plan(cut),coalesce)

    def lower_plan(self, plan, coalesce=True):
        stages = StageFXBuilder(self.gm, self.graph, self.units, plan).build()
        if coalesce:
            for stage in stages:
                gm = stage.module
                calls = {str(n.target): n for n in gm.graph.nodes if n.op == 'call_module'}
                for index, layer in enumerate(self.layers):
                    names = [f'regions.{4*index+j}' for j in range(4)]
                    if not all(name in calls for name in names):
                        continue
                    qkv, attention, up, down = [calls[name] for name in names]
                    assert list(qkv.users) == [attention] and list(attention.users) == [up] and list(up.users) == [down]
                    name = f'resident_block_{index}'
                    gm.add_submodule(name, ResidentBlock(layer, self.local))
                    with gm.graph.inserting_before(down):
                        fused = gm.graph.call_module(name, args=(qkv.args[0], attention.args[1], attention.args[2], qkv.args[1]))
                    down.replace_all_uses_with(fused)
                    for node in [down, up, attention, qkv]:
                        gm.graph.erase_node(node)
                gm.graph.eliminate_dead_code()
                gm.delete_all_unused_submodules()
                gm.graph.lint()
                gm.recompile()
        return stages

    def boundary(self, cut, context):
        stages = self.stages(cut)
        # All externally consumed values of stage 0, plus retained original
        # placeholders, must be accounted for. Residual/QKV tuples are recursive.
        result = []
        for node in stages[1].module.graph.nodes:
            if node.op == 'placeholder':
                spec = self.specs[node.name]
                if spec == 'mask':
                    spec = self.dtype_size * context
                result.extend(tree_sizes(spec))
        return result


def build_program(model, local=None):
    local = local if local is not None else threading.local()
    wrapper = Wrapper(model, local).eval()
    gm = fx.GraphModule(wrapper, Tracer().trace(wrapper))
    graph = HelmGraph(gm.graph)
    cfg = model.config
    dsz = next(model.parameters()).element_size()
    h, inter = cfg.hidden_size * dsz, cfg.intermediate_size * dsz
    hd = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
    query_bytes = cfg.num_attention_heads * hd * dsz
    kv = cfg.num_key_value_heads * hd * dsz
    specs = {'input_ids': 8, 'attention_mask': 'mask', 'position_ids': 8, 'cache_position': 8}
    units, targets = [], {}
    seen = set()
    for node in graph.nodes:
        if node.op_type != 'call_module':
            continue
        target = str(node.target)
        module = gm.get_submodule(target)
        if target == 'rotary_emb':
            specs[node.fx_node_name] = (hd * dsz, hd * dsz)
            continue
        if target.startswith('regions.'):
            region_idx = int(target.split('.')[1])
            kind, layer = module.kind, region_idx // 4
            sizes = {'qkv': (query_bytes, kv, kv, h), 'attention': h,
                     'mlp_up': (inter, h), 'mlp_down': h}
            spec = sizes[kind]
        else:
            kind = {'embed_tokens': 'embedding', 'norm': 'norm', 'lm_head': 'output'}[target]
            layer = None
            spec = cfg.vocab_size * dsz if kind == 'output' else h
        specs[node.fx_node_name] = spec
        params = list(module.parameters())
        for parameter in params:
            shared_head = (target == 'lm_head' and parameter is wrapper.embed_tokens.weight
                           and parameter is wrapper.lm_head.weight)
            if id(parameter) in seen and not shared_head:
                raise ValueError('Region weights overlap; fixed residency would be ambiguous')
            seen.add(id(parameter))
        unit = PartitionUnit(len(units), kind, layer, layer, node_ids=[node.id],
            param_bytes=sum(p.numel() * p.element_size() for p in params),
            kv_bytes_per_token=2 * kv if kind == 'attention' else 0,
            contains_attention=kind == 'attention', contains_mlp=kind.startswith('mlp_'))
        units.append(unit)
        targets[unit.unit_id] = target
    assert len(seen) == len(list(model.parameters()))
    return Program(wrapper, gm, graph, units, targets, specs, cfg,
        list(model.model.layers), local, dsz)
