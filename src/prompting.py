"""Turn Phase-3 examples into token sequences — one definition for training,
perplexity, eval generation and the chat demo, so they can't drift apart.

Layout (Qwen2.5 chat template shown; works with any template):

    <|im_start|>system\\n<best_friend><|im_end|>\\n
    <|im_start|>user\\n<person_3>: evide aano<|im_end|>\\n
    <|im_start|>assistant\\n<self>:            ← prompt ends here (never scored)
     veetil aanu\\nippo varam<|im_end|>         ← completion (scored)

Why the `<self>:` speaker prefix sits in the prompt (ADR-013): it is identical
in every example, so scoring it taught the model nothing and made up ~half of
all supervised tokens — diluting the loss and flattering base-vs-tuned
perplexity. At inference we prefill it, exactly as in training.

The completion ends with the template's end-of-turn marker (`<|im_end|>` for
Qwen). Base Qwen2.5's generation config only stops on `<|endoftext|>`, so
generation must pass `stop_token_ids(...)` or it runs on into the next turn.

Prompt and completion are tokenized separately and concatenated. The split
point is right after `:`, and the completion starts with a space, which is
also where BPE splits the jointly-tokenized text — so training ids match what
the model sees when it continues a prefilled prompt at inference.
"""
from __future__ import annotations

import re

from src.dataset import SELF_TOKEN, example_to_prompt_messages, group_turns

SELF_PREFIX = f"{SELF_TOKEN}:"
# A speaker marker in generated text means the model has started a new turn.
SPEAKER_MARKER_RE = re.compile(r"<self>\s*:|<person_\d+>\s*:")
_SENTINEL = "QZXJ_SENTINEL_QZXJ"


def end_of_turn_text(tokenizer) -> str:
    """What the chat template appends after an assistant message, minus trailing whitespace."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "u"}, {"role": "assistant", "content": _SENTINEL}],
        tokenize=False,
    )
    after = rendered[rendered.rindex(_SENTINEL) + len(_SENTINEL):].rstrip()
    return after or (tokenizer.eos_token or "")


def stop_token_ids(tokenizer) -> list[int]:
    """Token ids generation should stop on: the end-of-turn marker plus the tokenizer's EOS."""
    ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    eot_ids = tokenizer(end_of_turn_text(tokenizer), add_special_tokens=False)["input_ids"]
    if len(eot_ids) == 1:
        ids.add(eot_ids[0])
    return sorted(ids)


def build_prompt_text(tokenizer, example: dict) -> str:
    """Chat-templated context + generation prompt + prefilled `<self>:`."""
    messages = example_to_prompt_messages(example)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    return prompt + SELF_PREFIX


def build_features(
    tokenizer,
    example: dict,
    max_seq_length: int,
    eot: str | None = None,
    score_end_of_turn: bool = True,
) -> dict | None:
    """Tokenize one example into input_ids / attention_mask / labels.

    - Labels are -100 everywhere except the completion (" " + target + EOT).
      With `score_end_of_turn=False` the EOT is masked too (used for perplexity,
      so base-vs-tuned compares only the actual text).
    - If too long, the OLDEST context turns are dropped until it fits (at least
      one context turn is kept). The target is never truncated: returns None if
      it can't fit with a single context turn.
    """
    if eot is None:
        eot = end_of_turn_text(tokenizer)
    target_ids = tokenizer(" " + example["target"], add_special_tokens=False)["input_ids"]
    eot_ids = tokenizer(eot, add_special_tokens=False)["input_ids"]
    completion = target_ids + eot_ids
    completion_labels = completion if score_end_of_turn else target_ids + [-100] * len(eot_ids)

    turns = group_turns(example["context"])
    for drop in range(len(turns)):
        ex = {**example, "context": [m for t in turns[drop:] for m in t]}
        prompt_ids = tokenizer(build_prompt_text(tokenizer, ex), add_special_tokens=False)["input_ids"]
        if len(prompt_ids) + len(completion) <= max_seq_length:
            ids = prompt_ids + completion
            return {
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "labels": [-100] * len(prompt_ids) + completion_labels,
            }
    return None


def _strip_self_prefix(text: str) -> str:
    text = text.strip()
    if text.lower().startswith(SELF_PREFIX.lower()):
        text = text[len(SELF_PREFIX):].strip()
    return text


def clean_generation(text: str) -> str:
    """Decoded model output → the reply alone.

    Strips a repeated leading `<self>:` and cuts everything from the first
    later speaker marker (the model writing the next person's turn).
    """
    text = _strip_self_prefix(text)
    m = SPEAKER_MARKER_RE.search(text)
    if m:
        text = text[:m.start()]
    return text.strip()


def hit_turn_boundary(text: str, max_lines: int) -> bool:
    """True once generated text starts another turn or exceeds `max_lines` lines."""
    if SPEAKER_MARKER_RE.search(_strip_self_prefix(text)):
        return True
    return text.count("\n") >= max_lines


def split_bubbles(text: str) -> list[str]:
    """A generated burst → individual chat messages (one per non-empty line)."""
    return [line.strip() for line in text.split("\n") if line.strip()]
