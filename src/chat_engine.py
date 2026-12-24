"""Shared chat logic for the terminal chat (scripts/chat.py) and the web UI
(scripts/08_demo.py): model loading and multi-turn replies.

The conversation is a flat list of messages, `{"speaker": token, "text": str}`,
one per chat bubble — the same shape as a training example's context. Each
reply sees the last `max_history_turns` turns, matching the training window.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from src.dataset import SELF_TOKEN, group_turns

RELATIONSHIPS = ("best_friend", "friend", "group")
DEFAULT_ADAPTER_DIR = Path("models/lora_adapter_7b")
DEFAULT_OTHER_SPEAKER = "<person_3>"


@dataclass
class GenSettings:
    max_new_tokens: int = 60   # ceiling for the whole burst; replies normally end sooner
    temperature: float = 0.8
    top_p: float = 0.95
    repetition_penalty: float = 1.1  # keep mild: repeated fillers are part of the style


def resolve_base_model(adapter_dir: Path, base_model: str | None = None) -> str:
    """The base model the adapter was trained on, from its training_config.json."""
    if base_model:
        return base_model
    cfg_path = Path(adapter_dir) / "training_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"{cfg_path} not found. Pass --base-model, or point --adapter-dir at a "
            "trained adapter."
        )
    return json.loads(cfg_path.read_text(encoding="utf-8"))["base_model"]


def model_size_billions(base_model: str) -> float | None:
    """Parameter count from a model name such as 'Qwen/Qwen2.5-7B-Instruct' → 7.0."""
    m = re.search(r"(\d+(?:\.\d+)?)B\b", base_model, flags=re.IGNORECASE)
    return float(m.group(1)) if m else None


def needs_4bit(base_model: str, gpu_memory_gb: float) -> bool:
    """True if the model won't fit on the GPU in 16-bit (2 bytes/param + ~20% headroom)."""
    size = model_size_billions(base_model)
    if size is None:
        return False
    return size * 2 * 1.2 > gpu_memory_gb


def load_model(adapter_dir: Path, base_model: str | None = None,
               load_4bit: bool | None = None):
    """Load the base model + LoRA adapter. Returns (model, tokenizer).

    load_4bit=None picks automatically: 4-bit when the model is too big for the
    GPU in 16-bit (7B on an 8 GB laptop GPU), else 16-bit. CPU runs in fp32.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    adapter_dir = Path(adapter_dir)
    base_model = resolve_base_model(adapter_dir, base_model)

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        dtype = torch.bfloat16 if props.major >= 8 else torch.float16
        if load_4bit is None:
            load_4bit = needs_4bit(base_model, props.total_memory / 1024**3)
        print(f"GPU: {props.name} — loading {base_model} "
              f"({'4-bit' if load_4bit else str(dtype).split('.')[-1]}) …")
    else:
        if load_4bit:
            raise SystemExit("4-bit loading needs a CUDA GPU.")
        dtype = torch.float32  # half precision is slow or unsupported on CPU
        print(f"No GPU found — loading {base_model} on CPU (slow) …")

    # Load straight onto one device. device_map="auto" could offload layers as
    # meta tensors, which silently turns the adapter load into a no-op.
    if load_4bit:
        base = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=dtype, device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
            ),
        )
        model = PeftModel.from_pretrained(base, adapter_dir)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        base = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype).to(device)
        model = PeftModel.from_pretrained(base, adapter_dir).to(device)
    model.eval()

    # Scan the vocab for banned-script tokens now, not on the first message.
    from src.eval import manglish_bad_word_ids
    manglish_bad_word_ids(tokenizer)
    return model, tokenizer


def build_example(history: list[dict], relationship: str,
                  max_history_turns: int = 8) -> dict:
    """A prompt-shaped example from the conversation so far (last N turns)."""
    if relationship not in RELATIONSHIPS:
        raise ValueError(f"relationship must be one of {RELATIONSHIPS}, got {relationship!r}")
    turns = group_turns(history)[-max_history_turns:] if history else []
    return {
        "relationship_token": f"<{relationship}>",
        "context": [m for turn in turns for m in turn],
    }


def chat_reply(model, tokenizer, history: list[dict], user_text: str,
               relationship: str, settings: GenSettings | None = None,
               other_speaker: str = DEFAULT_OTHER_SPEAKER,
               max_history_turns: int = 8) -> list[str]:
    """Add the user's message to `history`, generate my reply, add it too.

    Returns the reply as chat bubbles (one per line of the generated burst).
    `history` is updated in place.
    """
    from src.eval import generate_response
    from src.prompting import split_bubbles

    settings = settings or GenSettings()
    history.append({"speaker": other_speaker, "text": user_text.strip()})
    example = build_example(history, relationship, max_history_turns)
    reply = generate_response(
        model, tokenizer, example,
        max_new_tokens=settings.max_new_tokens,
        temperature=settings.temperature,
        top_p=settings.top_p,
        repetition_penalty=settings.repetition_penalty,
    )
    bubbles = split_bubbles(reply)
    history.extend({"speaker": SELF_TOKEN, "text": b} for b in bubbles)
    return bubbles
