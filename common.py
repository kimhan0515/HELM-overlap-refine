"""Load a local Qwen3 checkpoint and construct deterministic example requests."""

from contextlib import ExitStack
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding


SCREEN_PROMPTS = (
    "An astronomer studies the planets and stars in the night sky. ",
    "To bake bread, combine flour, water and yeast, then let the dough rise. ",
    "A river flows from the mountains through forests toward the sea. ",
    "The library contains books about history, science, art and music. ",
    "A gardener plants vegetables and waters the young seedlings each morning. ",
    "The engineer measures the bridge and checks the strength of its supports. ",
    "A musician practices a melody slowly before performing it on stage. ",
    "The ship carries supplies between the island and the nearest coastal town. ",
)
HELD_OUT_PROMPTS = (
    "A geologist examines rock samples to understand how a mountain formed. ",
    "The museum displays ancient tools and explains how people used them. ",
    "A cyclist follows a quiet road through farms and small villages. ",
    "The computer stores documents in folders so they can be found easily. ",
    "A teacher prepares a lesson about energy and simple electrical circuits. ",
    "The ocean currents carry warm water toward the northern coastline. ",
    "An architect sketches a house with large windows and a shaded courtyard. ",
    "A researcher records observations and compares them with earlier results. ",
)


def _checkpoint_path(model_path):
    location = model_path if model_path is not None else os.environ.get("QWEN_MODEL_PATH")
    if not location:
        raise ValueError("Set QWEN_MODEL_PATH to a local Qwen3 checkpoint or pass model_path")
    path = Path(location).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Qwen3 checkpoint directory does not exist: {path}")
    return path


def load_model(model_path=None):
    """Load a sharded Qwen3 safetensors checkpoint as CPU-resident FP16 weights."""
    path = _checkpoint_path(model_path)
    config = Qwen3Config.from_pretrained(path, local_files_only=True)
    config._attn_implementation = "sdpa"
    index_path = path / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Expected a sharded safetensors index at {index_path}")
    index = json.loads(index_path.read_text())["weight_map"]

    # Construct the module skeleton without allocating initialized weights.
    # Loading on CPU leaves device assignment to place_weights().
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config).half().eval()

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ExitStack() as stack:
            readers = {
                shard: stack.enter_context(safe_open(path / shard, framework="pt", device="cpu"))
                for shard in sorted(set(index.values()))
            }
            for name, _ in list(model.named_parameters()):
                weight = readers[index[name]].get_tensor(name).to(torch.float16)
                parent, _, parameter = name.rpartition(".")
                setattr(model.get_submodule(parent), parameter,
                        torch.nn.Parameter(weight, requires_grad=False))
    finally:
        torch.set_num_threads(previous_threads)

    if config.tie_word_embeddings:
        # Reconnect the output head to the newly loaded embedding parameter.
        model.tie_weights()
    # Rotary buffers initialized on the meta device must be materialized too.
    model.model.rotary_emb = Qwen3RotaryEmbedding(config, device="cpu")
    return model


def prompts(context, count=4, model_path=None):
    """Return the first context tokens of each prompt as CPU tensors of shape [1, context]."""
    if context < 1 or count < 1:
        raise ValueError("Context length and request count must be positive")
    tokenizer = AutoTokenizer.from_pretrained(_checkpoint_path(model_path), local_files_only=True)
    texts = HELD_OUT_PROMPTS if os.environ.get("QWEN_INPUT_SET") == "heldout" else SCREEN_PROMPTS
    requests = []
    for i in range(count):
        # Repeat each prompt before truncation to match the report workload.
        # Later rounds add an ID so requests remain distinct across rounds.
        text = texts[i % len(texts)] * 100
        if i >= len(texts):
            text = f"Request {i + 1}. " + text
        ids = tokenizer(text, return_tensors="pt")["input_ids"][:, :context].clone()
        if ids.shape != (1, context):
            raise ValueError(f"Example prompt has fewer than {context} tokens")
        requests.append(ids)
    return requests
