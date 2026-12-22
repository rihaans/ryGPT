"""Tests for src/prompting.py — the prompt/completion split and label masking.

Most tests use a tiny fake tokenizer with a Qwen-style ChatML template (char
level, special tokens atomic) so they run without transformers. One test checks
the real Qwen2.5 tokenizer if it's in the local HF cache, and skips otherwise.
"""
from __future__ import annotations

import pytest

from src.dataset import example_to_chat_messages
from src.prompting import (
    SELF_PREFIX,
    build_features,
    build_prompt_text,
    clean_generation,
    hit_turn_boundary,
    end_of_turn_text,
    split_bubbles,
    stop_token_ids,
)


class FakeChatTokenizer:
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    eos_token = "<|endoftext|>"
    pad_token = "<|endoftext|>"

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {t: i for i, t in enumerate(self.SPECIALS)}

    def _id(self, piece: str) -> int:
        if piece not in self.vocab:
            self.vocab[piece] = len(self.vocab)
        return self.vocab[piece]

    @property
    def eos_token_id(self) -> int:
        return self.vocab[self.eos_token]

    @property
    def pad_token_id(self) -> int:
        return self.vocab[self.pad_token]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        ids: list[int] = []
        i = 0
        while i < len(text):
            for sp in self.SPECIALS:
                if text.startswith(sp, i):
                    ids.append(self._id(sp))
                    i += len(sp)
                    break
            else:
                ids.append(self._id(text[i]))
                i += 1
        return {"input_ids": ids}

    def decode(self, ids: list[int]) -> str:
        inverse = {v: k for k, v in self.vocab.items()}
        return "".join(inverse[i] for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        out = "".join(
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
        )
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out


@pytest.fixture
def tok() -> FakeChatTokenizer:
    return FakeChatTokenizer()


def _example(context: list[tuple[str, str]], target: str, relationship: str = "best_friend") -> dict:
    return {
        "session_id": "s1",
        "relationship": relationship,
        "relationship_token": f"<{relationship}>",
        "context": [{"speaker": sp, "text": t} for sp, t in context],
        "target": target,
    }


def _scored(tok, feats) -> str:
    return tok.decode([t for t, l in zip(feats["input_ids"], feats["labels"]) if l != -100])


# ----- Template probing -----

def test_end_of_turn_text_is_im_end(tok):
    assert end_of_turn_text(tok) == "<|im_end|>"


def test_stop_token_ids_include_end_of_turn_and_eos(tok):
    ids = stop_token_ids(tok)
    assert tok.vocab["<|im_end|>"] in ids
    assert tok.eos_token_id in ids


# ----- Prompt -----

def test_prompt_ends_with_generation_prompt_and_self_prefix(tok):
    ex = _example([("<person_3>", "evide aano")], "veetil")
    prompt = build_prompt_text(tok, ex)
    assert prompt.endswith("<|im_start|>assistant\n" + SELF_PREFIX)
    assert "<person_3>: evide aano" in prompt
    assert prompt.startswith("<|im_start|>system\n<best_friend><|im_end|>")


def test_prompt_builds_without_target(tok):
    """Live chat input has no target yet."""
    ex = {"relationship_token": "<best_friend>", "context": [{"speaker": "<person_3>", "text": "hi"}]}
    assert build_prompt_text(tok, ex).endswith("<|im_start|>assistant\n" + SELF_PREFIX)


def test_prompt_plus_completion_matches_full_chat_template(tok):
    """Training text must equal the rendered conversation (minus the trailing newline)."""
    ex = _example([("<person_3>", "a"), ("<self>", "b"), ("<person_3>", "c")], "d\ne")
    feats = build_features(tok, ex, max_seq_length=10_000)
    full = tok.apply_chat_template(example_to_chat_messages(ex))
    assert tok.decode(feats["input_ids"]) == full.rstrip("\n")


# ----- Labels -----

def test_only_target_and_end_of_turn_are_scored(tok):
    ex = _example([("<person_3>", "evide aano")], "veetil aanu")
    feats = build_features(tok, ex, max_seq_length=10_000)
    assert _scored(tok, feats) == " veetil aanu<|im_end|>"
    # The speaker prefix is NOT scored.
    assert SELF_PREFIX not in _scored(tok, feats)


def test_prompt_tokens_are_all_masked_and_contiguous(tok):
    ex = _example([("<person_3>", "x")], "y")
    feats = build_features(tok, ex, max_seq_length=10_000)
    labels = feats["labels"]
    first_scored = next(i for i, l in enumerate(labels) if l != -100)
    assert all(l == -100 for l in labels[:first_scored])
    assert all(l != -100 for l in labels[first_scored:])
    assert labels[first_scored:] == feats["input_ids"][first_scored:]


def test_lengths_align(tok):
    ex = _example([("<person_3>", "x")], "y")
    feats = build_features(tok, ex, max_seq_length=10_000)
    assert len(feats["input_ids"]) == len(feats["labels"]) == len(feats["attention_mask"])
    assert set(feats["attention_mask"]) == {1}


def test_score_end_of_turn_false_scores_text_only(tok):
    ex = _example([("<person_3>", "x")], "veetil")
    feats = build_features(tok, ex, max_seq_length=10_000, score_end_of_turn=False)
    assert _scored(tok, feats) == " veetil"
    # The EOT is still in the input, just not scored.
    assert tok.decode(feats["input_ids"]).endswith("<|im_end|>")


def test_multiline_burst_target_is_fully_scored(tok):
    ex = _example([("<person_3>", "x")], "hmm\nok\nnale varam")
    feats = build_features(tok, ex, max_seq_length=10_000)
    assert _scored(tok, feats) == " hmm\nok\nnale varam<|im_end|>"


# ----- Truncation -----

def test_too_long_drops_oldest_context_turn_not_target(tok):
    ex = _example(
        [("<person_3>", "OLDEST " * 10), ("<self>", "middle"), ("<person_3>", "newest")],
        "target text",
    )
    full_len = len(build_features(tok, ex, max_seq_length=10_000)["input_ids"])
    feats = build_features(tok, ex, max_seq_length=full_len - 1)
    assert feats is not None
    text = tok.decode(feats["input_ids"])
    assert "OLDEST" not in text
    assert "middle" in text and "newest" in text
    assert _scored(tok, feats) == " target text<|im_end|>"
    assert len(feats["input_ids"]) <= full_len - 1


def test_returns_none_when_target_cannot_fit(tok):
    ex = _example([("<person_3>", "x")], "a very long target " * 20)
    assert build_features(tok, ex, max_seq_length=50) is None


def test_keeps_at_least_one_context_turn(tok):
    """If even the last context turn doesn't fit, the example is dropped, not left contextless."""
    ex = _example([("<person_3>", "y" * 200)], "short")
    assert build_features(tok, ex, max_seq_length=100) is None


# ----- Output cleanup -----

def test_clean_generation_strips_repeated_prefix():
    assert clean_generation(" <self>: hi da ") == "hi da"
    assert clean_generation("hi da") == "hi da"


def test_clean_generation_cuts_at_next_speaker_turn():
    assert clean_generation("ok da\nvaram\n<person_3>: sheri") == "ok da\nvaram"
    assert clean_generation("ok <self>: again") == "ok"
    assert clean_generation("<self>: hmm\n<self> : more") == "hmm"


def test_hit_turn_boundary_allows_multi_line_bursts():
    # Bursts are several lines — a newline alone must NOT end the reply.
    assert not hit_turn_boundary("hmm\nok\nnale varam", max_lines=8)
    assert not hit_turn_boundary(" <self>: hmm", max_lines=8)  # repeated own prefix


def test_hit_turn_boundary_stops_on_other_speaker_or_line_cap():
    assert hit_turn_boundary("ok\n<person_2>:", max_lines=8)
    assert hit_turn_boundary("ok <self>:", max_lines=8)
    assert hit_turn_boundary("a\nb\nc\n", max_lines=3)


def test_split_bubbles():
    assert split_bubbles("hmm\n\n ok \nnale varam") == ["hmm", "ok", "nale varam"]
    assert split_bubbles("") == []


# ----- Real tokenizer (skipped if not cached) -----

def _qwen_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-1.5B", local_files_only=True,
        )
    except Exception as e:  # not cached / offline
        pytest.skip(f"Qwen2.5 tokenizer not in local cache: {e}")


def test_real_qwen_split_matches_joint_tokenization():
    """Separately-tokenized prompt + completion == tokenizing the whole text at once,
    so training ids match what the model sees when continuing a prefilled prompt."""
    qtok = _qwen_tokenizer()
    assert end_of_turn_text(qtok) == "<|im_end|>"
    assert set(stop_token_ids(qtok)) == {
        qtok.convert_tokens_to_ids("<|im_end|>"), qtok.eos_token_id,
    }
    examples = [
        _example([("<person_3>", "evide aano?")], "veetil aanu"),
        _example([("<person_3>", "ok"), ("<self>", "hmm")], "nale varam\nok da 😀"),
        _example([("<person_2>", "lol"), ("<person_5>", "what")], "[media] ayakkam", "group"),
        _example([("<person_3>", "x")], "  leading spaces"),
    ]
    for ex in examples:
        feats = build_features(qtok, ex, max_seq_length=10_000)
        full = qtok.apply_chat_template(example_to_chat_messages(ex), tokenize=False)
        joint = qtok(full.rstrip("\n"), add_special_tokens=False)["input_ids"]
        assert feats["input_ids"] == joint, ex["target"]
