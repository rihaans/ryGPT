"""Phase 6 (7B) — QLoRA fine-tuning of Qwen2.5-7B-Instruct on the Manglish corpus.

Runs the shared trainer (06_train_model.py) with 7B defaults, so both model
sizes get the same prompt format, label masking, time limit, cross-session
resume and multi-GPU handling. Every flag of 06_train_model.py works here.

WHY Qwen2.5-7B-*Instruct* (not the base model used in 06_train_model.py):
  1. The base Qwen2.5 checkpoint never learned that conversation turns *end* —
     its only prior is "text keeps going." A rank-16 LoRA over 2 epochs could
     not override that, so generations ran on forever and drifted into
     foreign-script noise. See .docs/DECISIONS.md ADR-011.
  2. The Instruct variant is chat-tuned: its generation_config.json already
     lists `<|im_end|>` (151645) as a stop token AND it was trained to emit
     `<|im_end|>` after every turn.
  3. 7B has materially better contextual coherence than 1.5B — the actual
     lever for reply quality, which is this project's remaining weak point.

Run on a GPU box (bitsandbytes is Linux+CUDA-first). For Kaggle T4x2:
    accelerate launch --multi_gpu --num_processes 2 scripts/train_7b.py

Reads:  data/processed/{train,val}.jsonl
Writes: models/lora_adapter_7b/  (adapter + tokenizer + training_config.json)
        models/lora_adapter_7b/checkpoint-<step>/  (resume points)
"""
import _bootstrap  # noqa: F401

import importlib

SEVEN_B_DEFAULTS = {
    "base_model": "Qwen/Qwen2.5-7B-Instruct",
    "out_dir": "models/lora_adapter_7b",
    # Lower than 1.5B's 2e-4: bigger model, already instruct-tuned.
    "lr": 1e-4,
    # Per GPU, for a 16 GB T4 running 7B in 4-bit: 2 x 8 x 2 GPUs = effective
    # batch 32. On CUDA OOM use --batch-size 1 --grad-accum 16 (same effective batch).
    "batch_size": 2,
    "grad_accum": 8,
    # 1 epoch: the 1.5B eval_loss bottomed near epoch 1.5; a 7B instruct model
    # needs even less to adapt style.
    "epochs": 1.0,
    "eval_steps": 1000,
    "save_steps": 1000,
    "wandb_project": "ryGPT-7b",
}


def main() -> None:
    from pathlib import Path

    defaults = {**SEVEN_B_DEFAULTS, "out_dir": Path(SEVEN_B_DEFAULTS["out_dir"])}
    # The module name starts with a digit, so it can't be a plain `import`.
    importlib.import_module("06_train_model").main(defaults=defaults)


if __name__ == "__main__":
    main()
