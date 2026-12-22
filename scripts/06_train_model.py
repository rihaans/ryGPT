"""Phase 6 — QLoRA fine-tuning of a small base model on the Manglish corpus.

Needs CUDA + bitsandbytes (Linux GPU box, Kaggle, or a recent bitsandbytes on Windows).

Setup on the GPU box:
    pip install torch --index-url https://download.pytorch.org/whl/cu121
    pip install -r requirements.txt
    pip install bitsandbytes

Reads:  data/processed/{train,val}.jsonl
Writes: models/lora_adapter/ (HF adapter + tokenizer + generation_config),
        models/lora_adapter/training_config.json (run metadata + final metrics)

Run:
    python scripts/06_train_model.py --base-model Qwen/Qwen2.5-1.5B
Both T4s on Kaggle (data parallel — a full model copy per GPU):
    accelerate launch --multi_gpu --num_processes 2 scripts/06_train_model.py ...
If --out-dir already holds a checkpoint-* (e.g. from an earlier Kaggle session
that hit its time limit), training resumes from it. --no-resume starts over.
scripts/train_7b.py runs this same trainer with Qwen2.5-7B-Instruct defaults.
"""
import _bootstrap  # noqa: F401

import argparse
import dataclasses
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

# Loading a quantized (4-bit) model with a per-process single-device device_map
# (device_map={"": local_rank}, used below for multi-GPU DDP) makes transformers
# expand that into one hf_device_map entry *per submodule* — all pointing at the
# same device, but accelerate's verify_device_map() only counts dict entries, so
# it mistakes this for `device_map="auto"` naive model-parallelism and refuses to
# wrap the model in DDP. This is accelerate's own documented escape hatch for
# exactly this case. Must be set before Trainer builds its Accelerator.
os.environ.setdefault("ACCELERATE_BYPASS_DEVICE_MAP", "true")


def _step_of(checkpoint_dir: str) -> int:
    return int(Path(checkpoint_dir).name.split("checkpoint-")[-1])


def main(defaults: dict | None = None) -> None:
    """`defaults` overrides argparse defaults (used by train_7b.py)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/lora_adapter"))
    # Too-long examples drop their OLDEST context turns until they fit; the
    # target itself is never truncated (src/prompting.py::build_features).
    # Burst-level examples: mean 194 tokens, p95 320, p99 479. At 384 ~2% lose some
    # old context and ~0.1% are dropped.
    parser.add_argument("--max-seq-length", type=int, default=384)
    parser.add_argument("--max-train-examples", type=int, default=0,
                        help="Cap on training examples (0 = all). E.g. 1000 for a smoke test.")
    parser.add_argument("--max-val-examples", type=int, default=2000,
                        help="Val examples used for in-training eval (0 = all). The full "
                             "val set is for 07_evaluate.py; evaluating all of it every "
                             "eval step costs ~1/3 of the run.")

    # LoRA
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)

    # Optimization. Defaults suit a 24 GB GPU (RTX 4090 / A40).
    # T4 (16 GB): --batch-size 8 --grad-accum 2. 8 GB laptop: --batch-size 2 --grad-accum 8.
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    # 1 epoch: ~130k burst-level examples is plenty, and more passes mainly
    # raise memorization risk (ADR-006).
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--group-by-length", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Batch similar-length examples together to cut padding.")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Needed on 16 GB cards; --no-gradient-checkpointing is ~30%% "
                             "faster where memory allows (24 GB+).")

    # Eval / save / log
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--early-stopping-patience", type=int, default=3)

    # Session-limit safety
    parser.add_argument("--max-train-hours", type=float, default=0.0,
                        help="If > 0, evaluate + save + stop cleanly after this many hours "
                             "(e.g. 10 on Kaggle's 12 h sessions, leaving time for "
                             "eval + packaging). 0 = no limit.")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="Resume from the latest checkpoint-* in --out-dir if there "
                             "is one (default). --no-resume starts a fresh run.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", type=str, default="ryGPT")
    parser.add_argument("--wandb-disabled", action="store_true")
    if defaults:
        parser.set_defaults(**defaults)
    args = parser.parse_args()
    # Windows consoles default to cp1252 and crash on "≥", "—", emoji in samples.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Imports are local so the script remains importable without GPU deps installed.
    try:
        import peft
        import torch
        import transformers
        from accelerate import PartialState
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForSeq2Seq,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
        )
        from transformers.trainer_utils import get_last_checkpoint
    except ImportError as e:
        raise SystemExit(
            f"Missing GPU training deps ({e.name}). On the training box run:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu121\n"
            "  pip install -r requirements.txt\n"
            "  pip install bitsandbytes\n"
        )

    from src.dataset import read_jsonl
    from src.prompting import build_features, end_of_turn_text, stop_token_ids
    from src.training import (
        file_sha256,
        git_commit,
        length_grouping_kwargs,
        make_time_limit_callback,
        total_optimizer_steps,
        warmup_steps,
    )

    if not args.wandb_disabled:
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)

    # Under `accelerate launch --multi_gpu` this script runs once per GPU.
    state = PartialState()
    is_main = state.is_main_process

    def log(msg: str = "") -> None:
        if is_main:
            print(msg, flush=True)

    # Resume automatically when --out-dir already has a checkpoint (a previous
    # Kaggle session that hit its time limit). Hyperparameters, data and seed
    # must match the original run.
    resume_from = None
    if args.resume and args.out_dir.exists():
        resume_from = get_last_checkpoint(str(args.out_dir))
    if resume_from:
        from packaging.version import Version
        if Version(torch.__version__.split("+")[0]) < Version("2.6"):
            raise SystemExit(
                f"Found {resume_from} but resuming needs torch >= 2.6 (found "
                f"{torch.__version__}): transformers refuses to torch.load optimizer/RNG "
                "state on older torch. Upgrade torch, or pass --no-resume to start over."
            )

    # ---- Tokenizer ----
    # Project tokens (<self>, <person_N>, <best_friend>, [media]) are NOT added as special
    # tokens — new embedding rows stay random under LoRA (ADR-010).
    log(f"Loading tokenizer: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eot = end_of_turn_text(tokenizer)
    stop_ids = stop_token_ids(tokenizer)
    log(f"  end-of-turn marker: {eot!r}  stop ids: {stop_ids}")

    # ---- Precision: bf16 (Ampere ≥ 8.0) or fp16 (Turing, e.g. T4) ----
    # torch.cuda.is_bf16_supported() returns True on T4 via emulation — check capability.
    if torch.cuda.is_available():
        use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
        gpu_name = torch.cuda.get_device_name(0)
    else:
        use_bf16 = False
        gpu_name = "CPU"
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    log(f"GPU: {gpu_name}; precision: {'bf16' if use_bf16 else 'fp16'}")

    # ---- Data (before the model, so tokenization errors surface fast) ----
    log(f"Loading training data from {args.train_file}")
    train_examples = read_jsonl(args.train_file)
    val_examples = read_jsonl(args.val_file)
    n_train_total, n_val_total = len(train_examples), len(val_examples)
    log(f"  train={n_train_total:,}  val={n_val_total:,}")
    if 0 < args.max_train_examples < len(train_examples):
        train_examples = random.Random(args.seed).sample(train_examples, args.max_train_examples)
        log(f"  --max-train-examples: subsampled train to {len(train_examples):,}")
    if 0 < args.max_val_examples < len(val_examples):
        val_examples = random.Random(args.seed).sample(val_examples, args.max_val_examples)
        log(f"  --max-val-examples: subsampled val to {len(val_examples):,}")

    def tokenize(example: dict) -> dict:
        feats = build_features(tokenizer, example, args.max_seq_length, eot=eot)
        if feats is None:  # target alone doesn't fit → filtered below
            return {"input_ids": [], "attention_mask": [], "labels": []}
        return feats

    def to_dataset(examples: list[dict], desc: str):
        ds = Dataset.from_list(examples)
        ds = ds.map(tokenize, remove_columns=ds.column_names, desc=desc)
        before = len(ds)
        ds = ds.filter(lambda r: len(r["input_ids"]) > 0, desc=f"{desc} (filter)")
        log(f"  {desc}: {len(ds):,} kept, {before - len(ds):,} dropped (target > max length)")
        return ds

    train_ds = to_dataset(train_examples, "Tokenizing train")
    val_ds = to_dataset(val_examples, "Tokenizing val")

    # ---- Model ----
    # device_map="auto" would split the model's layers *across* GPUs (naive
    # model parallelism) — only one GPU computes at a time, the rest sit idle.
    # For multi-GPU we instead want data parallelism: a full model copy per
    # process, each chewing through a different batch concurrently. When
    # launched via `accelerate launch --multi_gpu`, PartialState().process_index
    # gives each process its own GPU index; under a single process it's just 0.
    device_map = {"": state.process_index}
    log(f"Loading base model in 4-bit: {args.base_model}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=False,
    )
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # Base Qwen2.5 stops only on <|endoftext|>; make the saved generation config
    # also stop on the chat end-of-turn marker so downstream generate() calls end
    # after one reply.
    model.generation_config.eos_token_id = stop_ids
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    peft_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, peft_config)
    if is_main:
        model.print_trainable_parameters()

    # ---- Trainer ----
    args.out_dir.mkdir(parents=True, exist_ok=True)
    total_steps = total_optimizer_steps(
        len(train_ds), args.batch_size, args.grad_accum, args.epochs,
        world_size=state.num_processes,
    )
    n_warmup = warmup_steps(total_steps, args.warmup_ratio)
    log(f"  ~{total_steps:,} optimizer steps, {n_warmup:,} warmup "
        f"({state.num_processes} GPU process(es))")

    # load_best_model_at_end needs save_steps to be a multiple of eval_steps.
    # Allow "eval rarely, checkpoint often" by turning best-model reload off
    # then (the final adapter is the last checkpoint instead of the best).
    load_best = args.save_steps % args.eval_steps == 0
    if not load_best:
        log(f"  save-steps={args.save_steps} is not a multiple of eval-steps="
            f"{args.eval_steps}: load_best_model_at_end is OFF.")

    ta_fields = {f.name for f in dataclasses.fields(TrainingArguments)}
    training_args = TrainingArguments(
        output_dir=str(args.out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=n_warmup,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type="cosine",
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=load_best,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=args.seed,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        report_to="none" if args.wandb_disabled else "wandb",
        run_name=f"qlora-{args.base_model.split('/')[-1]}",
        **length_grouping_kwargs(ta_fields, args.group_by_length),
    )

    # Pads input_ids/attention_mask AND labels (labels with -100).
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding="longest",
        label_pad_token_id=-100,
        return_tensors="pt",
    )
    callbacks = []
    if load_best:  # EarlyStoppingCallback requires load_best_model_at_end
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))
    time_limit_cb = None
    if args.max_train_hours > 0:
        time_limit_cb = make_time_limit_callback(args.max_train_hours)
        callbacks.append(time_limit_cb)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    run_config = {
        "base_model": args.base_model,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(Path(__file__).resolve().parent.parent),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "gpu": gpu_name,
        "num_processes": state.num_processes,
        "precision": "bf16" if use_bf16 else "fp16",
        "data": {
            "train_file": str(args.train_file),
            "train_sha256": file_sha256(args.train_file),
            "val_file": str(args.val_file),
            "val_sha256": file_sha256(args.val_file),
            "train_examples_total": n_train_total,
            "val_examples_total": n_val_total,
            "train_examples_used": len(train_ds),
            "val_examples_used": len(val_ds),
        },
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "epochs": args.epochs,
        "warmup_steps": n_warmup,
        "max_seq_length": args.max_seq_length,
        "group_by_length": args.group_by_length,
        "gradient_checkpointing": args.gradient_checkpointing,
        "seed": args.seed,
        "resumed_from": resume_from,
        "prompt_format": "v2: <self>: prefilled in prompt; loss on ' target' + end-of-turn",
    }
    config_path = args.out_dir / "training_config.json"
    if is_main:
        config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    if resume_from:
        log(f"\n=== RESUMING from {resume_from} (step {_step_of(resume_from)} of "
            f"~{total_steps:,}) ===\n")
    else:
        log(f"\n=== STARTING FRESH — ~{total_steps:,} optimizer steps ===\n")
    train_result = trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(str(args.out_dir))
    if not is_main:
        return
    tokenizer.save_pretrained(args.out_dir)
    model.generation_config.save_pretrained(args.out_dir)

    tstate = trainer.state
    run_config["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    run_config["results"] = {
        "global_step": tstate.global_step,
        "planned_steps": tstate.max_steps,
        "stopped_by_time_limit": bool(time_limit_cb and time_limit_cb.triggered),
        "stopped_early": tstate.global_step < tstate.max_steps,
        "best_eval_loss": tstate.best_metric,
        "best_checkpoint": tstate.best_model_checkpoint,
        "train_loss": train_result.training_loss,
        "train_runtime_s": train_result.metrics.get("train_runtime"),
    }
    config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    log(f"\nSaved adapter + tokenizer + generation config to {args.out_dir}")
    log(f"Best eval_loss: {tstate.best_metric}  (step {tstate.global_step}/{tstate.max_steps})")
    if run_config["results"]["stopped_by_time_limit"]:
        log("Training is NOT finished (time limit). To continue, run again with the "
            "same --out-dir and arguments; it resumes from the last checkpoint.")
    elif tstate.global_step < tstate.max_steps:
        log("Stopped early: eval_loss stopped improving (early stopping).")


if __name__ == "__main__":
    main()
