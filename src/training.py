"""Helpers for scripts/06_train_model.py that don't need a GPU (and are unit-tested).

transformers is imported lazily so the pure helpers work in a pipeline-only env.
"""
from __future__ import annotations

import hashlib
import math
import subprocess
import time
from pathlib import Path


def total_optimizer_steps(
    n_examples: int, batch_size: int, grad_accum: int, epochs: float, world_size: int = 1,
) -> int:
    """Optimizer steps the Trainer will run (mirrors its per-epoch ceil logic)."""
    batches_per_epoch = math.ceil(n_examples / (batch_size * world_size))
    steps_per_epoch = max(batches_per_epoch // grad_accum, 1)
    return max(math.ceil(steps_per_epoch * epochs), 1)


def warmup_steps(total_steps: int, warmup_ratio: float) -> int:
    """Integer warmup steps. Passed instead of `warmup_ratio`, whose meaning
    changed between transformers 4.x and 5.x (deprecated there)."""
    return int(math.ceil(total_steps * warmup_ratio))


def length_grouping_kwargs(training_arg_fields: set[str], enabled: bool) -> dict:
    """TrainingArguments kwargs for length-grouped batching, across transformers versions.

    4.x: `group_by_length=True`. 5.x: `train_sampling_strategy="group_by_length"`.
    """
    if not enabled:
        return {}
    if "train_sampling_strategy" in training_arg_fields:
        return {"train_sampling_strategy": "group_by_length"}
    if "group_by_length" in training_arg_fields:
        return {"group_by_length": True}
    return {}


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo_dir: Path | None = None) -> str | None:
    """Current commit hash (with '-dirty' if the tree has changes), or None outside git."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True,
            text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_dir, capture_output=True,
            text=True, check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def any_rank(flag: bool) -> bool:
    """True if `flag` is True on any process (identity when not distributed).

    Multi-GPU (DDP) ranks each read their own clock; if one stopped a step
    before the others, the others would hang waiting for it in the next
    gradient all-reduce. Every rank must take the same decision.
    """
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        return flag
    if not (dist.is_available() and dist.is_initialized()):
        return flag
    device = (torch.device("cuda", torch.cuda.current_device())
              if torch.cuda.is_available() else torch.device("cpu"))
    t = torch.tensor([1 if flag else 0], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def make_time_limit_callback(max_hours: float, clock=time.monotonic, sync=any_rank):
    """A TrainerCallback that evaluates, saves a checkpoint and stops after `max_hours`.

    Lets a run end cleanly inside a hard session limit (Kaggle: 12 h) with a
    resumable checkpoint, instead of being killed and losing everything.
    `sync` makes all processes agree on the decision (see `any_rank`).
    """
    from transformers import TrainerCallback

    class TimeLimitCallback(TrainerCallback):
        def __init__(self) -> None:
            self.start: float | None = None
            self.triggered = False

        def on_train_begin(self, args, state, control, **kwargs):
            self.start = clock()

        def on_step_end(self, args, state, control, **kwargs):
            if self.start is None or self.triggered:
                return control
            if sync((clock() - self.start) / 3600 >= max_hours):
                self.triggered = True
                if state.is_world_process_zero:
                    print(f"\n[time limit] {max_hours:g} h reached at step "
                          f"{state.global_step} — evaluating, saving and stopping.")
                control.should_evaluate = True
                control.should_save = True
                control.should_training_stop = True
            return control

    return TimeLimitCallback()
