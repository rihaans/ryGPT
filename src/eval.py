"""Evaluation: perplexity, style classifier, generation samples, memorization audit.

Phase 7. See `.docs/EVAL_PLAN.md` for full methodology.

This module deliberately has *no* hard dependency on torch/transformers at
import time — heavy deps are imported lazily inside the functions that need
them, so unit tests and pipeline-only environments don't need a GPU stack.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable


# ---------- Memorization audit ----------

def _tokenize_words(text: str) -> list[str]:
    return text.lower().split()


def jaccard_tokens(a: str, b: str) -> float:
    """Jaccard similarity over whitespace-split token *sets*."""
    sa = set(_tokenize_words(a))
    sb = set(_tokenize_words(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def lcs_ratio(a: str, b: str) -> float:
    """Longest common subsequence length / max(len(a_tokens), len(b_tokens))."""
    ta, tb = _tokenize_words(a), _tokenize_words(b)
    if not ta or not tb:
        return 1.0 if (not ta and not tb) else 0.0
    n, m = len(ta), len(tb)
    # Rolling 1D DP for memory efficiency.
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        curr = [0] * (m + 1)
        for j in range(1, m + 1):
            if ta[i - 1] == tb[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[m] / max(n, m)


def memorization_flag(
    target: str,
    generation: str,
    jaccard_threshold: float = 0.8,
    lcs_threshold: float = 0.8,
) -> dict:
    j = jaccard_tokens(target, generation)
    l = lcs_ratio(target, generation)
    return {
        "jaccard": j,
        "lcs": l,
        "flagged": (j >= jaccard_threshold) or (l >= lcs_threshold),
    }


def memorization_candidates(
    examples: list[dict],
    min_words: int,
    exclude_targets: set[str] | None = None,
) -> list[dict]:
    """Examples worth auditing: target has >= min_words words and isn't excluded.

    Short targets ("ok", "hmm da") match by chance, and a target that occurs
    more than once in training is a stock phrase, not a memorized message —
    pass those normalized targets in `exclude_targets`.
    """
    exclude_targets = exclude_targets or set()
    return [
        ex for ex in examples
        if len(ex["target"].split()) >= min_words
        and normalize_target(ex["target"]) not in exclude_targets
    ]


def normalize_target(text: str) -> str:
    return " ".join(text.lower().split())


def memorization_gate(
    train_flag_rate: float, val_flag_rate: float, max_excess: float = 0.05,
) -> tuple[bool, float]:
    """Pass if train reproductions exceed the unseen-val baseline by <= max_excess.

    The val rate is what the model "reproduces" without ever training on it
    (shared phrasing, predictable replies). Only the excess over that is
    attributable to memorization. Returns (passed, excess).
    """
    excess = train_flag_rate - val_flag_rate
    return excess <= max_excess, excess


# ---------- Perplexity ----------

def compute_perplexity(
    model,
    tokenizer,
    examples: list[dict],
    max_seq_length: int = 1024,
):
    """Cross-entropy averaged over TARGET TEXT tokens only, per relationship.

    Uses the training token layout (src/prompting.py) with the `<self>:` prefix
    and the end-of-turn marker unscored, so base and tuned are compared only on
    the words I actually wrote — not on chat-format boilerplate.
    """
    import torch
    from src.prompting import build_features, end_of_turn_text

    model.eval()
    device = next(model.parameters()).device
    eot = end_of_turn_text(tokenizer)
    sum_nll = Counter()
    n_tokens = Counter()
    sum_nll_all = 0.0
    n_tokens_all = 0

    with torch.no_grad():
        for ex in examples:
            feats = build_features(
                tokenizer, ex, max_seq_length, eot=eot, score_end_of_turn=False,
            )
            if feats is None:
                continue  # target alone exceeds max_seq_length
            input_ids = torch.tensor([feats["input_ids"]], device=device)
            labels = torch.tensor([feats["labels"]], device=device)
            out = model(input_ids=input_ids, labels=labels)
            # transformers loss is the mean over non-ignored (shifted) tokens.
            n_t = (labels[:, 1:] != -100).sum().item()
            nll = out.loss.item() * n_t

            rel = ex["relationship"]
            sum_nll[rel] += nll
            n_tokens[rel] += n_t
            sum_nll_all += nll
            n_tokens_all += n_t

    result = {
        "overall": {
            "nll_per_token": sum_nll_all / max(n_tokens_all, 1),
            "perplexity": math.exp(sum_nll_all / max(n_tokens_all, 1)) if n_tokens_all else float("inf"),
            "n_tokens": n_tokens_all,
        }
    }
    for rel in sum_nll:
        nll_per = sum_nll[rel] / max(n_tokens[rel], 1)
        result[rel] = {
            "nll_per_token": nll_per,
            "perplexity": math.exp(nll_per),
            "n_tokens": n_tokens[rel],
        }
    return result


# ---------- Generation ----------

# Longest reply (in lines/messages) we let a generation run to.
MAX_REPLY_LINES = 8

def structural_stopping_criteria(tokenizer, prompt_len: int, max_lines: int = MAX_REPLY_LINES):
    """Stop generation once the model starts writing someone else's turn.

    Backstop for `<|im_end|>`: the July base-1.5B run (old prompt format)
    rarely emitted it, so generations ran on into invented turns and noise.
    Replies are bursts now (ADR-012) — several lines are legitimate — so we no
    longer stop at the first newline. Instead we stop when a speaker marker
    (`<self>:` / `<person_N>:`) appears in the generated text (the prompt
    already ends with `<self>:`, so any marker means a new turn) or the reply
    passes `max_lines` lines. `clean_generation` then trims the marker off.
    """
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    from src.prompting import hit_turn_boundary

    class _StopOnTurnBoundary(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            done = [
                hit_turn_boundary(
                    tokenizer.decode(row[prompt_len:], skip_special_tokens=True), max_lines,
                )
                for row in input_ids
            ]
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([_StopOnTurnBoundary()])


# Unicode blocks that never legitimately appear in Manglish (Malayalam
# written in Latin script) — if the model ever emits one of these, it's
# always a mistake, not a stylistic choice. Covers every script actually
# observed leaking into generations, plus a few defensive neighbors.
_BAD_SCRIPT_RANGES = [
    (0x0370, 0x03FF),  # Greek
    (0x0400, 0x04FF),  # Cyrillic
    (0x0530, 0x058F),  # Armenian
    (0x0590, 0x05FF),  # Hebrew
    (0x0600, 0x06FF),  # Arabic
    (0x0900, 0x097F),  # Devanagari
    (0x0D00, 0x0D7F),  # Malayalam native script (Manglish is Latin-script by definition)
    (0x0E00, 0x0E7F),  # Thai
    (0x10A0, 0x10FF),  # Georgian
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x3040, 0x30FF),  # Hiragana / Katakana
    (0x3400, 0x4DBF),  # CJK extension A
    (0x4E00, 0x9FFF),  # CJK unified ideographs
    (0xAC00, 0xD7AF),  # Hangul syllables
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
]

_bad_word_ids_cache: dict[int, list[list[int]]] = {}


def manglish_bad_word_ids(tokenizer) -> list[list[int]]:
    """Token ids to ban outright: any token whose decoded text contains a
    character from a script that never belongs in this dataset (see
    _BAD_SCRIPT_RANGES). The base model's ~152k-token multilingual vocab
    otherwise leaks these in — the model's stop signal is unreliable (see
    structural_stopping_criteria's docstring), and by the time a newline
    finally ends generation, one stray off-script token can already have
    slipped out right where the reply should have ended. Banning them
    outright is more robust than only reacting after the fact.

    Computed once per tokenizer (scans the whole vocab) and cached by
    identity — cheap on every call after the first.
    """
    cache_key = id(tokenizer)
    if cache_key in _bad_word_ids_cache:
        return _bad_word_ids_cache[cache_key]

    vocab_size = len(tokenizer)
    pieces = tokenizer.convert_ids_to_tokens(list(range(vocab_size)))
    bad_ids = []
    for token_id, piece in enumerate(pieces):
        if piece is None:
            continue
        text = tokenizer.convert_tokens_to_string([piece])
        if any(lo <= ord(ch) <= hi for ch in text for lo, hi in _BAD_SCRIPT_RANGES):
            bad_ids.append([token_id])

    _bad_word_ids_cache[cache_key] = bad_ids
    return bad_ids


def generate_response(
    model,
    tokenizer,
    example: dict,
    max_new_tokens: int = 40,
    temperature: float = 0.8,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    seed: int | None = None,
    do_sample: bool = True,
) -> str:
    """Generate one reply (possibly a multi-line burst) for a prompt-shaped example.

    Prefills `<self>:` like training does, and stops on the chat end-of-turn
    marker (base Qwen2.5 would otherwise only stop on <|endoftext|>).
    """
    import torch
    from src.prompting import build_prompt_text, clean_generation, stop_token_ids

    if seed is not None:
        torch.manual_seed(seed)

    prompt = build_prompt_text(tokenizer, example)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
        next(model.parameters()).device
    )
    prompt_len = inputs["input_ids"].shape[1]
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        eos_token_id=stop_token_ids(tokenizer),
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id,
        stopping_criteria=structural_stopping_criteria(tokenizer, prompt_len),
        bad_words_ids=manglish_bad_word_ids(tokenizer),
    )
    if do_sample:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    new_tokens = out[0, prompt_len:]
    return clean_generation(tokenizer.decode(new_tokens, skip_special_tokens=True))


# ---------- Style classifier ----------

def train_style_classifier(positive_texts: Iterable[str], negative_texts: Iterable[str]):
    """TF-IDF + LogisticRegression. Returns (classifier, vectorizer, holdout_accuracy)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    pos = list(positive_texts)
    neg = list(negative_texts)
    X = pos + neg
    y = [1] * len(pos) + [0] * len(neg)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xtr, y_train)
    holdout_acc = clf.score(Xte, y_test)
    return clf, vec, holdout_acc


def classify_as_me(classifier, vectorizer, texts: list[str]) -> float:
    """Returns the fraction of texts the classifier labels as positive (=me)."""
    if not texts:
        return 0.0
    X = vectorizer.transform(texts)
    preds = classifier.predict(X)
    return float(sum(preds)) / len(preds)


def truncate_to_tokens(text: str, n: int) -> str:
    """Length-controlled variant: keep only the first n whitespace-tokens."""
    return " ".join(text.split()[:n])
