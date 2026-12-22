"""Tests for src/dataset.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.dataset import (
    build_examples_from_chat,
    build_examples_from_session,
    chat_stop_token_ids,
    detect_relationship,
    example_to_chat_messages,
    example_to_prompt_messages,
    group_turns,
    make_session_id,
    read_jsonl,
    segment_into_sessions,
    split_train_val,
    write_jsonl,
)


def _msg(ts: str, speaker: str, text: str) -> dict:
    return {"timestamp": ts, "speaker": speaker, "text": text}


# ----- Session segmentation -----

def test_segment_empty():
    assert segment_into_sessions([], gap_hours=2.0) == []


def test_segment_single_message():
    msgs = [_msg("2024-01-01T10:00:00", "<self>", "hi")]
    assert segment_into_sessions(msgs, gap_hours=2.0) == [msgs]


def test_segment_no_gap_one_session():
    msgs = [
        _msg("2024-01-01T10:00:00", "<self>", "a"),
        _msg("2024-01-01T10:30:00", "<person_1>", "b"),
        _msg("2024-01-01T11:00:00", "<self>", "c"),
    ]
    sessions = segment_into_sessions(msgs, gap_hours=2.0)
    assert len(sessions) == 1
    assert sessions[0] == msgs


def test_segment_gap_creates_new_session():
    msgs = [
        _msg("2024-01-01T10:00:00", "<self>", "a"),
        _msg("2024-01-01T10:30:00", "<person_1>", "b"),
        # 3h gap → new session
        _msg("2024-01-01T13:31:00", "<self>", "c"),
    ]
    sessions = segment_into_sessions(msgs, gap_hours=2.0)
    assert len(sessions) == 2
    assert sessions[0][-1]["text"] == "b"
    assert sessions[1][0]["text"] == "c"


def test_segment_gap_exactly_at_threshold_not_split():
    """Threshold uses strict >, so gap exactly at threshold stays in same session."""
    msgs = [
        _msg("2024-01-01T10:00:00", "<self>", "a"),
        _msg("2024-01-01T12:00:00", "<person_1>", "b"),
    ]
    sessions = segment_into_sessions(msgs, gap_hours=2.0)
    assert len(sessions) == 1


def test_segment_unsorted_input_gets_sorted():
    msgs = [
        _msg("2024-01-01T12:00:00", "<self>", "c"),
        _msg("2024-01-01T10:00:00", "<self>", "a"),
        _msg("2024-01-01T11:00:00", "<person_1>", "b"),
    ]
    sessions = segment_into_sessions(msgs, gap_hours=2.0)
    assert [m["text"] for m in sessions[0]] == ["a", "b", "c"]


# ----- Session ID -----

def test_session_id_uses_first_message_date_and_hour():
    session = [_msg("2024-08-14T22:31:07", "<self>", "x")]
    assert make_session_id("alex", session) == "alex_2024-08-14_22"


# ----- Turn grouping -----

def test_group_turns_merges_consecutive_same_speaker():
    msgs = [
        _msg("t", "<person_1>", "a"),
        _msg("t", "<person_1>", "b"),
        _msg("t", "<self>", "c"),
        _msg("t", "<person_1>", "d"),
    ]
    turns = group_turns(msgs)
    assert [[m["text"] for m in t] for t in turns] == [["a", "b"], ["c"], ["d"]]


def test_group_turns_empty():
    assert group_turns([]) == []


# ----- Example construction -----

def test_build_examples_from_session_basic():
    session = [
        _msg("2024-01-01T10:00:00", "<person_1>", "where are you"),
        _msg("2024-01-01T10:01:00", "<self>", "at home"),
        _msg("2024-01-01T10:02:00", "<person_1>", "when coming"),
        _msg("2024-01-01T10:03:00", "<self>", "soon"),
    ]
    examples = build_examples_from_session(
        session, session_id="s1", relationship="best_friend", context_turns=8,
    )
    assert len(examples) == 2
    assert examples[0]["target"] == "at home"
    assert examples[0]["relationship_token"] == "<best_friend>"
    assert examples[0]["context_msg_count"] == 1
    assert examples[1]["target"] == "soon"
    assert examples[1]["context_msg_count"] == 3  # 3 prior messages incl. earlier <self>
    assert examples[1]["context_turn_count"] == 3


def test_build_examples_merges_self_burst_into_one_target():
    """Consecutive <self> messages are one reply — one example, joined with newlines."""
    session = [
        _msg("2024-01-01T10:00:00", "<person_1>", "evide"),
        _msg("2024-01-01T10:01:00", "<self>", "veetil"),
        _msg("2024-01-01T10:01:10", "<self>", "ippo varam"),
        _msg("2024-01-01T10:01:20", "<self>", "wait"),
    ]
    examples = build_examples_from_session(session, "s1", "best_friend", 8)
    assert len(examples) == 1
    assert examples[0]["target"] == "veetil\nippo varam\nwait"
    assert examples[0]["target_msg_count"] == 3
    assert [c["text"] for c in examples[0]["context"]] == ["evide"]


def test_build_examples_never_has_self_as_last_context_turn():
    """After burst merging, the turn right before a target is always someone else."""
    session = [
        _msg("2024-01-01T10:00:00", "<person_1>", "a"),
        _msg("2024-01-01T10:01:00", "<self>", "b"),
        _msg("2024-01-01T10:02:00", "<self>", "c"),
        _msg("2024-01-01T10:03:00", "<person_1>", "d"),
        _msg("2024-01-01T10:04:00", "<self>", "e"),
    ]
    examples = build_examples_from_session(session, "s1", "best_friend", 8)
    assert [e["target"] for e in examples] == ["b\nc", "e"]
    assert all(e["context"][-1]["speaker"] != "<self>" for e in examples)


def test_build_examples_drops_media_inside_burst():
    session = [
        _msg("2024-01-01T10:00:00", "<person_1>", "send pic"),
        _msg("2024-01-01T10:01:00", "<self>", "[media]"),
        _msg("2024-01-01T10:01:30", "<self>", "ithu nokku"),
    ]
    examples = build_examples_from_session(session, "s1", "best_friend", 8)
    assert [e["target"] for e in examples] == ["ithu nokku"]
    assert examples[0]["target_msg_count"] == 1


def test_build_examples_skips_self_with_no_prior_context():
    """If session starts with <self>, no context → drop that example."""
    session = [
        _msg("2024-01-01T10:00:00", "<self>", "yo"),
        _msg("2024-01-01T10:01:00", "<person_1>", "hi"),
        _msg("2024-01-01T10:02:00", "<self>", "how are you"),
    ]
    examples = build_examples_from_session(session, "s1", "friend", 8)
    assert len(examples) == 1
    assert examples[0]["target"] == "how are you"


def test_build_examples_skips_media_only_burst():
    session = [
        _msg("2024-01-01T10:00:00", "<person_1>", "send pic"),
        _msg("2024-01-01T10:01:00", "<self>", "[media]"),
        _msg("2024-01-01T10:02:00", "<person_1>", "nice"),
        _msg("2024-01-01T10:03:00", "<self>", "ty"),
    ]
    examples = build_examples_from_session(session, "s1", "best_friend", 8)
    assert [e["target"] for e in examples] == ["ty"]
    # The media-only burst still appears as context for the later reply.
    assert {"speaker": "<self>", "text": "[media]"} in examples[0]["context"]


def test_build_examples_context_window_counts_turns():
    """Context window caps the lookback in turns, keeping whole turns."""
    session = []
    for i in range(6):
        speaker = "<person_1>" if i % 2 == 0 else "<person_2>"
        session.append(_msg(f"2024-01-01T10:{2*i:02d}:00", speaker, f"m{i}a"))
        session.append(_msg(f"2024-01-01T10:{2*i+1:02d}:00", speaker, f"m{i}b"))
    session.append(_msg("2024-01-01T10:30:00", "<self>", "target"))
    examples = build_examples_from_session(session, "s1", "group", context_turns=2)
    assert len(examples) == 1
    assert examples[0]["context_turn_count"] == 2
    assert examples[0]["context_msg_count"] == 4
    assert [c["text"] for c in examples[0]["context"]] == ["m4a", "m4b", "m5a", "m5b"]


def test_build_examples_context_preserves_speaker():
    session = [
        _msg("2024-01-01T10:00:00", "<person_1>", "a"),
        _msg("2024-01-01T10:01:00", "<self>", "b"),
        _msg("2024-01-01T10:02:00", "<person_1>", "c"),
        _msg("2024-01-01T10:03:00", "<self>", "d"),
    ]
    examples = build_examples_from_session(session, "s1", "best_friend", 8)
    assert examples[-1]["context"] == [
        {"speaker": "<person_1>", "text": "a"},
        {"speaker": "<self>", "text": "b"},
        {"speaker": "<person_1>", "text": "c"},
    ]


# ----- Relationship detection -----

def test_detect_relationship_best_friend():
    msgs = [_msg("x", "<self>", "h"), _msg("x", "<person_1>", "h")]
    assert detect_relationship("alex", msgs, best_friend_chat="alex") == "best_friend"


def test_detect_relationship_friend_when_one_other_speaker():
    msgs = [_msg("x", "<self>", "h"), _msg("x", "<person_2>", "h")]
    assert detect_relationship("aaron", msgs, best_friend_chat="alex") == "friend"


def test_detect_relationship_group_when_multiple_others():
    msgs = [
        _msg("x", "<self>", "h"),
        _msg("x", "<person_2>", "h"),
        _msg("x", "<person_5>", "h"),
    ]
    assert detect_relationship("musketeers", msgs, best_friend_chat="alex") == "group"


# ----- End-to-end per chat -----

def test_build_examples_from_chat_segments_and_emits():
    msgs = [
        _msg("2024-01-01T10:00:00", "<person_1>", "hi"),
        _msg("2024-01-01T10:01:00", "<self>", "hi back"),
        # 3h gap → new session
        _msg("2024-01-01T14:00:00", "<person_1>", "you up"),
        _msg("2024-01-01T14:01:00", "<self>", "yes"),
    ]
    examples = build_examples_from_chat(
        "alex", msgs, relationship="best_friend", gap_hours=2.0, context_turns=8,
    )
    # Two sessions, each contributing one example.
    assert len(examples) == 2
    sids = {e["session_id"] for e in examples}
    assert sids == {"alex_2024-01-01_10", "alex_2024-01-01_14"}


# ----- Train/val split -----

def test_split_is_session_disjoint():
    examples = [
        {"session_id": f"s_{i}", "target": f"m{i}", "relationship": "best_friend",
         "relationship_token": "<best_friend>", "context": [{"speaker": "x", "text": "x"}],
         "context_msg_count": 1}
        for i in range(20)
    ]
    train, val = split_train_val(examples, val_fraction=0.1, seed=42)
    train_sids = {e["session_id"] for e in train}
    val_sids = {e["session_id"] for e in val}
    assert train_sids & val_sids == set()  # disjoint
    assert len(val_sids) == 2  # 10% of 20


def test_split_examples_in_same_session_stay_together():
    examples = (
        [{"session_id": "s_a", "target": "x", "relationship": "best_friend",
          "relationship_token": "<best_friend>", "context": [], "context_msg_count": 0}
         for _ in range(5)]
        + [{"session_id": "s_b", "target": "y", "relationship": "best_friend",
            "relationship_token": "<best_friend>", "context": [], "context_msg_count": 0}
           for _ in range(5)]
    )
    train, val = split_train_val(examples, val_fraction=0.5, seed=0)
    # Each session is entirely in one bucket.
    for bucket in (train, val):
        sids = {e["session_id"] for e in bucket}
        assert len(sids) == 1


def test_split_is_deterministic_with_seed():
    examples = [
        {"session_id": f"s_{i}", "target": "x", "relationship": "best_friend",
         "relationship_token": "<best_friend>", "context": [], "context_msg_count": 0}
        for i in range(50)
    ]
    train_a, val_a = split_train_val(examples, val_fraction=0.2, seed=42)
    train_b, val_b = split_train_val(examples, val_fraction=0.2, seed=42)
    assert [e["session_id"] for e in train_a] == [e["session_id"] for e in train_b]
    assert [e["session_id"] for e in val_a] == [e["session_id"] for e in val_b]


def test_split_minimum_one_val_session():
    # 5 sessions × 1% fraction should still allocate at least 1 to val.
    examples = [
        {"session_id": f"s_{i}", "target": "x", "relationship": "best_friend",
         "relationship_token": "<best_friend>", "context": [], "context_msg_count": 0}
        for i in range(5)
    ]
    train, val = split_train_val(examples, val_fraction=0.01, seed=0)
    assert len({e["session_id"] for e in val}) >= 1


# ----- JSONL IO -----

def test_jsonl_roundtrip(tmp_path: Path):
    path = tmp_path / "out.jsonl"
    examples = [
        {"session_id": "s1", "target": "hi", "relationship": "best_friend",
         "relationship_token": "<best_friend>", "context": [{"speaker": "<person_1>", "text": "yo"}],
         "context_msg_count": 1},
        {"session_id": "s2", "target": "ok", "relationship": "friend",
         "relationship_token": "<friend>", "context": [{"speaker": "<person_2>", "text": "x"}],
         "context_msg_count": 1},
    ]
    write_jsonl(examples, path)
    loaded = read_jsonl(path)
    assert loaded == examples


def _example(context, target, relationship="best_friend"):
    return {
        "session_id": "s1",
        "relationship": relationship,
        "relationship_token": f"<{relationship}>",
        "context": context,
        "target": target,
        "context_msg_count": len(context),
    }


# ----- Chat template formatting -----

def test_chat_messages_have_system_relationship_token():
    ex = _example([{"speaker": "<person_3>", "text": "hi"}], "ok")
    msgs = example_to_chat_messages(ex)
    assert msgs[0] == {"role": "system", "content": "<best_friend>"}


def test_chat_messages_assign_assistant_to_self():
    ex = _example(
        [
            {"speaker": "<person_3>", "text": "where"},
            {"speaker": "<self>", "text": "home"},
        ],
        "soon",
    )
    msgs = example_to_chat_messages(ex)
    # system + user + assistant + assistant(target) = 4
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "assistant"]


def test_chat_messages_merge_consecutive_same_speaker():
    ex = _example(
        [
            {"speaker": "<person_3>", "text": "a"},
            {"speaker": "<person_3>", "text": "b"},
            {"speaker": "<self>", "text": "c"},
        ],
        "d",
    )
    msgs = example_to_chat_messages(ex)
    # Consecutive person_3 turns merged into one user turn.
    user_turns = [m["content"] for m in msgs if m["role"] == "user"]
    assert user_turns == ["<person_3>: a\nb"]


def test_chat_messages_prefix_each_turn_with_speaker():
    ex = _example(
        [{"speaker": "<person_3>", "text": "hi"}],
        "yo",
    )
    msgs = example_to_chat_messages(ex)
    assert msgs[1]["content"] == "<person_3>: hi"
    assert msgs[-1]["content"] == "<self>: yo"


def test_chat_messages_group_chat_distinct_speakers():
    ex = _example(
        [
            {"speaker": "<person_2>", "text": "yo"},
            {"speaker": "<person_5>", "text": "what"},
            {"speaker": "<person_2>", "text": "lol"},
        ],
        "lmao",
        relationship="group",
    )
    msgs = example_to_chat_messages(ex)
    # All three non-self speakers stay separate (different speakers => different turns).
    user_turns = [m["content"] for m in msgs if m["role"] == "user"]
    assert user_turns == ["<person_2>: yo", "<person_5>: what", "<person_2>: lol"]
    assert msgs[0]["content"] == "<group>"


def test_prompt_messages_omits_final_assistant():
    ex = _example(
        [{"speaker": "<person_3>", "text": "hi"}],
        "yo",
    )
    full = example_to_chat_messages(ex)
    prompt = example_to_prompt_messages(ex)
    assert prompt == full[:-1]
    assert prompt[-1]["role"] == "user"


def test_prompt_messages_do_not_need_a_target():
    """chat.py / 08_demo.py build prompts from live input, with no target yet."""
    ex = {"relationship_token": "<best_friend>",
          "context": [{"speaker": "<person_3>", "text": "hi"}]}
    assert example_to_prompt_messages(ex) == [
        {"role": "system", "content": "<best_friend>"},
        {"role": "user", "content": "<person_3>: hi"},
    ]


# ----- Generation stop tokens -----

class _FakeTokenizer:
    """Minimal stand-in for a HF tokenizer's id/token surface."""

    def __init__(self, eos_token_id, im_end_id, unk_token_id=0):
        self.eos_token_id = eos_token_id
        self._im_end_id = im_end_id
        self.unk_token_id = unk_token_id

    def convert_tokens_to_ids(self, token: str):
        return self._im_end_id if token == "<|im_end|>" else self.unk_token_id


def test_chat_stop_token_ids_includes_eos_and_im_end():
    tok = _FakeTokenizer(eos_token_id=151643, im_end_id=151645)
    assert chat_stop_token_ids(tok) == [151643, 151645]


def test_chat_stop_token_ids_dedupes_when_equal():
    tok = _FakeTokenizer(eos_token_id=151645, im_end_id=151645)
    assert chat_stop_token_ids(tok) == [151645]


def test_chat_stop_token_ids_skips_im_end_when_unknown():
    # Tokenizer has no <|im_end|> token — convert_tokens_to_ids falls back to unk.
    tok = _FakeTokenizer(eos_token_id=151643, im_end_id=0, unk_token_id=0)
    assert chat_stop_token_ids(tok) == [151643]


def test_jsonl_handles_unicode(tmp_path: Path):
    path = tmp_path / "out.jsonl"
    examples = [{"session_id": "s1", "target": "ariyilla 😀", "relationship": "best_friend",
                 "relationship_token": "<best_friend>", "context": [], "context_msg_count": 0}]
    write_jsonl(examples, path)
    text = path.read_text(encoding="utf-8")
    assert "ariyilla 😀" in text
    assert read_jsonl(path)[0]["target"] == "ariyilla 😀"
