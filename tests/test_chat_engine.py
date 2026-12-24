"""Chat engine (src/chat_engine.py) and the chat UI's pure helpers — no model needed."""
import importlib.util
import sys
from pathlib import Path

import pytest

from src import chat_engine
from src.chat_engine import (
    GenSettings,
    build_example,
    chat_reply,
    model_size_billions,
    needs_4bit,
    resolve_base_model,
)

ROOT = Path(__file__).resolve().parent.parent


def _load_demo_module():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("demo_08", ROOT / "scripts" / "08_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------- model loading helpers ----------

@pytest.mark.parametrize("name,size", [
    ("Qwen/Qwen2.5-7B-Instruct", 7.0),
    ("Qwen/Qwen2.5-1.5B-Instruct", 1.5),
    ("some/model-without-size", None),
])
def test_model_size_billions(name, size):
    assert model_size_billions(name) == size


def test_needs_4bit_for_7b_on_8gb_but_not_1_5b():
    assert needs_4bit("Qwen/Qwen2.5-7B-Instruct", gpu_memory_gb=8.0)
    assert not needs_4bit("Qwen/Qwen2.5-7B-Instruct", gpu_memory_gb=24.0)
    assert not needs_4bit("Qwen/Qwen2.5-1.5B-Instruct", gpu_memory_gb=8.0)
    assert not needs_4bit("unknown-model", gpu_memory_gb=8.0)


def test_resolve_base_model(tmp_path):
    assert resolve_base_model(tmp_path, "given/model") == "given/model"
    (tmp_path / "training_config.json").write_text('{"base_model": "from/config"}',
                                                   encoding="utf-8")
    assert resolve_base_model(tmp_path) == "from/config"
    with pytest.raises(FileNotFoundError):
        resolve_base_model(tmp_path / "missing")


# ---------- conversation → prompt ----------

def _msg(speaker, text):
    return {"speaker": speaker, "text": text}


def test_build_example_keeps_last_n_turns_whole():
    history = [_msg("<person_3>", "a"), _msg("<self>", "b"), _msg("<self>", "c"),
               _msg("<person_3>", "d"), _msg("<self>", "e"), _msg("<person_3>", "f")]
    ex = build_example(history, "friend", max_history_turns=3)
    assert ex["relationship_token"] == "<friend>"
    # last 3 turns: [d], [e], [f] — a multi-message turn is never split
    assert [m["text"] for m in ex["context"]] == ["d", "e", "f"]
    ex = build_example(history, "friend", max_history_turns=4)
    assert [m["text"] for m in ex["context"]] == ["b", "c", "d", "e", "f"]


def test_build_example_rejects_unknown_relationship():
    with pytest.raises(ValueError):
        build_example([], "partner")


def test_chat_reply_updates_history_and_splits_bubbles(monkeypatch):
    seen = {}

    def fake_generate(model, tokenizer, example, **kwargs):
        seen["example"], seen["kwargs"] = example, kwargs
        return "aah\n\nippo varam"

    monkeypatch.setattr("src.eval.generate_response", fake_generate)
    history = [_msg("<person_3>", "hi"), _msg("<self>", "hey")]
    bubbles = chat_reply(None, None, history, "  evide aanu ", "best_friend",
                         GenSettings(max_new_tokens=30, temperature=0.5))

    assert bubbles == ["aah", "ippo varam"]
    assert seen["example"]["relationship_token"] == "<best_friend>"
    assert seen["example"]["context"][-1] == _msg("<person_3>", "evide aanu")
    assert seen["kwargs"]["max_new_tokens"] == 30
    assert seen["kwargs"]["temperature"] == 0.5
    assert history[-3:] == [_msg("<person_3>", "evide aanu"),
                            _msg("<self>", "aah"), _msg("<self>", "ippo varam")]


def test_chat_reply_custom_speaker(monkeypatch):
    monkeypatch.setattr("src.eval.generate_response", lambda *a, **k: "ok")
    history = []
    chat_reply(None, None, history, "yo", "group", other_speaker="<person_2>")
    assert history[0] == _msg("<person_2>", "yo")


def test_relationships_match_dataset():
    from typing import get_args

    from src.dataset import Relationship
    assert set(chat_engine.RELATIONSHIPS) == set(get_args(Relationship))


# ---------- chat UI helpers ----------

def test_ui_message_roles():
    demo = _load_demo_module()
    history = [_msg("<person_3>", "hi"), _msg("<self>", "hey"), _msg("<self>", "sugam?")]
    assert demo.to_chat_messages(history) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hey"},
        {"role": "assistant", "content": "sugam?"},
    ]


def test_ui_memorization_gate(tmp_path):
    demo = _load_demo_module()
    md = tmp_path / "memorization.md"
    assert not demo.check_memorization_gate(md)[0]
    md.write_text("**Phase 8 gate: PASSED — demo OK**", encoding="utf-8")
    assert demo.check_memorization_gate(md)[0]
    md.write_text("**Phase 8 gate: FAILED — do not deploy demo**", encoding="utf-8")
    assert not demo.check_memorization_gate(md)[0]
