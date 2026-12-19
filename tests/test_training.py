"""Tests for src/training.py (pure helpers for the training script)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.training import (
    file_sha256,
    length_grouping_kwargs,
    make_time_limit_callback,
    total_optimizer_steps,
    warmup_steps,
)


def test_total_optimizer_steps_basic():
    # 1000 examples / batch 10 = 100 batches; accum 4 → 25 steps per epoch.
    assert total_optimizer_steps(1000, 10, 4, epochs=1) == 25
    assert total_optimizer_steps(1000, 10, 4, epochs=2) == 50


def test_total_optimizer_steps_partial_batches_and_epochs():
    # 1001 examples → 101 batches → 25 steps/epoch (floor on accumulation).
    assert total_optimizer_steps(1001, 10, 4, epochs=1) == 25
    assert total_optimizer_steps(1000, 10, 4, epochs=0.5) == 13


def test_total_optimizer_steps_never_zero():
    assert total_optimizer_steps(3, 16, 8, epochs=1) == 1


def test_warmup_steps():
    assert warmup_steps(1000, 0.03) == 30
    assert warmup_steps(10, 0.03) == 1
    assert warmup_steps(1000, 0.0) == 0


def test_length_grouping_kwargs_transformers_5():
    fields = {"train_sampling_strategy", "output_dir"}
    assert length_grouping_kwargs(fields, True) == {"train_sampling_strategy": "group_by_length"}


def test_length_grouping_kwargs_transformers_4():
    fields = {"group_by_length", "output_dir"}
    assert length_grouping_kwargs(fields, True) == {"group_by_length": True}


def test_length_grouping_kwargs_disabled():
    assert length_grouping_kwargs({"group_by_length"}, False) == {}


def test_length_grouping_kwargs_matches_installed_transformers():
    transformers = pytest.importorskip("transformers")
    import dataclasses

    fields = {f.name for f in dataclasses.fields(transformers.TrainingArguments)}
    kwargs = length_grouping_kwargs(fields, True)
    assert kwargs, "installed transformers has neither length-grouping option"
    assert set(kwargs) <= fields


def test_file_sha256(tmp_path: Path):
    p = tmp_path / "x.jsonl"
    p.write_bytes(b'{"a": 1}\n')
    assert file_sha256(p) == hashlib.sha256(b'{"a": 1}\n').hexdigest()


# ----- Time-limit callback -----

def _trainer_objects():
    transformers = pytest.importorskip("transformers")
    from transformers import TrainerControl, TrainerState

    return transformers, TrainerState(), TrainerControl()


def test_time_limit_callback_stops_and_saves_after_limit():
    _, state, control = _trainer_objects()
    now = [0.0]
    cb = make_time_limit_callback(max_hours=1.0, clock=lambda: now[0])
    cb.on_train_begin(None, state, control)

    now[0] = 3599.0
    cb.on_step_end(None, state, control)
    assert not control.should_training_stop

    now[0] = 3600.0
    state.global_step = 42
    cb.on_step_end(None, state, control)
    assert control.should_training_stop
    assert control.should_save
    assert control.should_evaluate


def test_time_limit_callback_triggers_once():
    _, state, control = _trainer_objects()
    now = [0.0]
    cb = make_time_limit_callback(max_hours=0.5, clock=lambda: now[0])
    cb.on_train_begin(None, state, control)
    now[0] = 7200.0
    cb.on_step_end(None, state, control)
    control.should_save = False  # Trainer resets flags after acting on them
    cb.on_step_end(None, state, control)
    assert control.should_save is False


def test_time_limit_callback_follows_other_ranks():
    """Under DDP, a rank whose own clock is under the limit must still stop
    when another rank has hit it — otherwise it hangs in the next all-reduce."""
    _, state, control = _trainer_objects()
    cb = make_time_limit_callback(max_hours=1.0, clock=lambda: 0.0, sync=lambda flag: True)
    cb.on_train_begin(None, state, control)
    cb.on_step_end(None, state, control)
    assert control.should_training_stop and control.should_save


def test_any_rank_is_identity_when_not_distributed():
    from src.training import any_rank
    assert any_rank(True) is True
    assert any_rank(False) is False
