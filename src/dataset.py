"""Session segmentation and training-example construction.

Phase 3. Reads anonymized JSON, produces train.jsonl / val.jsonl.

Pipeline:
1. Per chat: chronologically sort messages, split into sessions on >gap-hours.
2. Group each session into *turns*: runs of consecutive messages by the same
   speaker. I text in bursts ("hmm" / "ok" / "nale varam"), so one reply is
   usually several WhatsApp messages in a row (ADR-012).
3. For each <self> turn with at least one prior turn: build a training example
   whose target is the whole burst (messages joined with "\n") and whose
   context is the previous K turns. `[media]` / empty messages are dropped from
   the target; a burst with nothing left is skipped.
4. Tag each example with a relationship token (`<best_friend>` / `<friend>` / `<group>`,
   per ADR-001 option C: collapsed relationship token, per-person speaker IDs
   preserved inside the context).
5. Split sessions 90/10 train/val (deterministic with `--seed`).

See `.docs/DATA_SCHEMA.md` for the example schema.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Literal

Relationship = Literal["best_friend", "friend", "group"]

SELF_TOKEN = "<self>"


def segment_into_sessions(
    messages: list[dict],
    gap_hours: float,
) -> list[list[dict]]:
    """Group chronologically-sorted messages into sessions on gaps > gap_hours."""
    if not messages:
        return []
    sorted_msgs = sorted(messages, key=lambda m: m["timestamp"])
    gap = timedelta(hours=gap_hours)
    sessions: list[list[dict]] = []
    current: list[dict] = []
    prev_ts: datetime | None = None
    for m in sorted_msgs:
        ts = datetime.fromisoformat(m["timestamp"])
        if prev_ts is not None and ts - prev_ts > gap:
            sessions.append(current)
            current = []
        current.append(m)
        prev_ts = ts
    if current:
        sessions.append(current)
    return sessions


def make_session_id(chat_name: str, session: list[dict]) -> str:
    """Stable session id: chat name + first-message date and hour."""
    first_ts = datetime.fromisoformat(session[0]["timestamp"])
    return f"{chat_name}_{first_ts.strftime('%Y-%m-%d_%H')}"


def group_turns(messages: list[dict]) -> list[list[dict]]:
    """Split messages into turns: maximal runs of consecutive same-speaker messages."""
    turns: list[list[dict]] = []
    for m in messages:
        if turns and turns[-1][0]["speaker"] == m["speaker"]:
            turns[-1].append(m)
        else:
            turns.append([m])
    return turns


def _is_trainable_text(text: str) -> bool:
    return bool(text and text.strip()) and text.strip() != "[media]"


def build_examples_from_session(
    session: list[dict],
    session_id: str,
    relationship: Relationship,
    context_turns: int,
) -> list[dict]:
    """For every <self> turn (burst) with prior context, emit one training example.

    The target is the whole burst joined with "\n". Context is the previous
    `context_turns` turns, flattened back into individual messages.
    """
    examples: list[dict] = []
    relationship_token = f"<{relationship}>"
    turns = group_turns(session)
    for i, turn in enumerate(turns):
        if turn[0]["speaker"] != SELF_TOKEN or i == 0:
            continue
        texts = [m["text"] for m in turn if _is_trainable_text(m["text"])]
        if not texts:
            continue
        ctx_turns = turns[max(0, i - context_turns):i]
        context = [
            {"speaker": m["speaker"], "text": m["text"]}
            for t in ctx_turns for m in t
        ]
        examples.append({
            "session_id": session_id,
            "relationship": relationship,
            "relationship_token": relationship_token,
            "context": context,
            "target": "\n".join(texts),
            "target_msg_count": len(texts),
            "context_msg_count": len(context),
            "context_turn_count": len(ctx_turns),
        })
    return examples


def detect_relationship(
    chat_name: str,
    messages: list[dict],
    best_friend_chat: str | None = None,
) -> Relationship:
    """Heuristic: caller's best_friend_chat → 'best_friend'; >1 non-self speaker → 'group'; else 'friend'."""
    if best_friend_chat is not None and chat_name == best_friend_chat:
        return "best_friend"
    non_self_speakers = {m["speaker"] for m in messages if m["speaker"] != SELF_TOKEN}
    if len(non_self_speakers) > 1:
        return "group"
    return "friend"


def build_examples_from_chat(
    chat_name: str,
    messages: list[dict],
    relationship: Relationship,
    gap_hours: float,
    context_turns: int,
) -> list[dict]:
    sessions = segment_into_sessions(messages, gap_hours=gap_hours)
    out: list[dict] = []
    for session in sessions:
        sid = make_session_id(chat_name, session)
        out.extend(build_examples_from_session(
            session, sid, relationship, context_turns,
        ))
    return out


def split_train_val(
    examples: list[dict],
    val_fraction: float,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Split BY session_id. Same seed → same split."""
    session_ids = sorted({ex["session_id"] for ex in examples})
    rng = random.Random(seed)
    rng.shuffle(session_ids)
    n_val = max(1, int(round(len(session_ids) * val_fraction)))
    val_set = set(session_ids[:n_val])
    train: list[dict] = []
    val: list[dict] = []
    for ex in examples:
        (val if ex["session_id"] in val_set else train).append(ex)
    return train, val


def write_jsonl(examples: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def read_jsonl(path: Path | str) -> list[dict]:
    path = Path(path)
    out: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------- Chat template formatting ----------

def example_to_chat_messages(example: dict) -> list[dict]:
    """Convert a Phase-3 example into a chat-template messages list.

    Format:
        [
          {"role": "system",    "content": "<best_friend>"},
          {"role": "user",      "content": "<person_3>: evide aano"},
          {"role": "assistant", "content": "<self>: veetil aanu"},
          {"role": "user",      "content": "<person_3>: ennu varum"},
          {"role": "assistant", "content": "<self>: ariyilla, oru manikoor maybe"},  # target
        ]

    - System turn carries the relationship token (`<best_friend>` / `<friend>` / `<group>`).
    - Consecutive same-speaker messages are merged into one turn (joined with \\n).
    - Each non-system turn is prefixed with the speaker token so the model can
      disambiguate who's talking in group chats and self-vs-other in 1:1.
    - The FINAL message is always assistant = the target. Loss is computed on
      the target text only — see `src/prompting.py`, which owns the exact
      prompt/completion split used by training, eval and inference.
    """
    return example_to_prompt_messages(example) + [{
        "role": "assistant",
        "content": f"{SELF_TOKEN}: {example['target']}",
    }]


def example_to_prompt_messages(example: dict) -> list[dict]:
    """Same as example_to_chat_messages but WITHOUT the final assistant turn.

    Only needs `relationship_token` and `context` — no `target` — so chat and
    the demo can build prompts from live input. Use `src/prompting.py`
    (`build_prompt_text`) to render the exact prompt the model continues.
    """
    messages: list[dict] = [{"role": "system", "content": example["relationship_token"]}]
    for turn in group_turns(example["context"]):
        speaker = turn[0]["speaker"]
        role = "assistant" if speaker == SELF_TOKEN else "user"
        text = "\n".join(m["text"] for m in turn)
        messages.append({"role": role, "content": f"{speaker}: {text}"})
    return messages


def chat_stop_token_ids(tokenizer) -> list[int]:
    """EOS ids that should stop `model.generate()` for chat-template text.

    Qwen2.5's chat template terminates every turn with `<|im_end|>`, and
    training labels include that token (it's part of the target text), so the
    model learns to emit it right after a reply. But the base checkpoint's
    generation_config.json only lists `<|endoftext|>` as eos_token_id — it does
    NOT know `<|im_end|>` means "stop". Without passing this explicitly,
    generate() ignores `<|im_end|>` and keeps sampling past it for the full
    max_new_tokens budget, producing unconditioned filler that (on Qwen's
    ~152k-token multilingual vocab) surfaces as random foreign-script noise.
    """
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end_id is not None and im_end_id != tokenizer.unk_token_id:
        ids.add(im_end_id)
    return sorted(ids)
