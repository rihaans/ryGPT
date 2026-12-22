"""Phase 7 — perplexity, generation samples, style classifier, memorization audit.

Run on the GPU box (same env as training). See `.docs/EVAL_PLAN.md` for the methodology
and pass criteria.

Reads:
  data/processed/{train,val}.jsonl
  models/lora_adapter/  (output of Phase 6)
  data/eval_negatives/*.txt  (one negative-class corpus per file, optional)

Writes:
  eval/perplexity.md
  eval/samples.md
  eval/samples.json          (same samples, machine-readable; feeds 09_blind_eval.py)
  eval/style_classifier.md   (only if negative-class data is present)
  eval/memorization.md       (unless --skip-memorization)

Run:
    python scripts/07_evaluate.py
"""
import _bootstrap  # noqa: F401

import argparse
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-model", type=str, default=None,
                        help="Override; defaults to value from training_config.json")
    parser.add_argument("--adapter-dir", type=Path, default=Path("models/lora_adapter"))
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--negatives-dir", type=Path, default=Path("data/eval_negatives"),
                        help="Directory of .txt files, one negative-class corpus each "
                             "(e.g. reddit_kerala.txt, telegram_manglish.txt)")
    parser.add_argument("--out-dir", type=Path, default=Path("eval"))
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--ppl-sample", type=int, default=2000,
                        help="Cap on val examples for perplexity (use 0 for full val)")
    parser.add_argument("--gen-per-relationship", type=int, default=10)
    parser.add_argument("--gen-temperature", type=float, default=0.8)
    parser.add_argument("--gen-top-p", type=float, default=0.95)
    # Mild: Manglish leans on repeated fillers ("da", "alle", "aahh") that are
    # part of the style; a strong penalty suppresses them.
    parser.add_argument("--gen-repetition-penalty", type=float, default=1.1)
    parser.add_argument("--gen-max-new-tokens", type=int, default=60)
    parser.add_argument("--memorization-sample", type=int, default=200,
                        help="Examples audited from train, and again from val as baseline")
    parser.add_argument("--memorization-min-words", type=int, default=6,
                        help="Only audit targets at least this long (short replies "
                             "match by chance)")
    parser.add_argument("--memorization-max-excess", type=float, default=0.05,
                        help="Gate: max (train flag rate - val flag rate)")
    parser.add_argument("--memorization-jaccard-threshold", type=float, default=0.8)
    parser.add_argument("--memorization-lcs-threshold", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--load-4bit", action="store_true",
                        help="Load the base model in 4-bit (nf4). Needed for 7B on a "
                             "16 GB T4 or an 8 GB laptop GPU.")
    parser.add_argument("--skip-base", action="store_true",
                        help="Skip the untuned-base perplexity/generation comparison "
                             "(roughly halves eval time).")
    parser.add_argument("--skip-memorization", action="store_true",
                        help="Skip the memorization audit (e.g. re-running other evals "
                             "for an adapter whose audit already passed). Leaves any "
                             "existing memorization.md untouched.")
    args = parser.parse_args()
    # Windows consoles default to cp1252 and crash on "≥", "—", emoji in samples.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as e:
        raise SystemExit(
            f"Missing deps ({e.name}). Install training stack on the eval box first."
        )

    from src.dataset import read_jsonl
    from collections import Counter

    from src.eval import (
        classify_as_me,
        compute_perplexity,
        generate_response,
        memorization_candidates,
        memorization_flag,
        memorization_gate,
        normalize_target,
        train_style_classifier,
        truncate_to_tokens,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # ---- Base model name comes from training_config.json by default ----
    cfg_path = args.adapter_dir / "training_config.json"
    if args.base_model is None:
        if not cfg_path.exists():
            raise SystemExit(
                f"--base-model not given and {cfg_path} not found. "
                "Specify --base-model explicitly."
            )
        with cfg_path.open(encoding="utf-8") as f:
            cfg = json.load(f)
        args.base_model = cfg["base_model"]
    print(f"Base model: {args.base_model}")
    print(f"Adapter:    {args.adapter_dir}")

    # ---- Load tokenizer + base + tuned (LoRA-on-base) ----
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Use compute capability, not is_bf16_supported() (which lies for T4).
    if torch.cuda.is_available():
        use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    else:
        use_bf16 = False
    load_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Precision: {'bf16' if use_bf16 else 'fp16'}"
          f"{' (4-bit nf4 weights)' if args.load_4bit else ''}")

    quant_config = None
    if args.load_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=load_dtype,
            bnb_4bit_use_double_quant=True,
        )

    # One copy of the weights: "base" numbers come from the same PeftModel with
    # the adapter disabled (`tuned.disable_adapter()`), so the comparison costs
    # no extra memory — only time, which --skip-base saves.
    # Single-device placement, not device_map="auto": "auto" can offload layers
    # as meta tensors, and the adapter then silently fails to apply.
    # Note: training ran on a 4-bit NF4 base; without --load-4bit the base here
    # is fp16/bf16. The adapter transfers fine, but numbers can differ slightly
    # from the training eval_loss.
    print("Loading base model + adapter …")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=load_dtype,
        device_map={"": 0} if torch.cuda.is_available() else None,
        quantization_config=quant_config,
    )
    tuned = PeftModel.from_pretrained(base_model, args.adapter_dir)
    run_base = not args.skip_base
    tuned.eval()

    # ---- Data ----
    val = read_jsonl(args.val_file)
    train = read_jsonl(args.train_file)
    if args.ppl_sample > 0 and len(val) > args.ppl_sample:
        ppl_subset = rng.sample(val, args.ppl_sample)
    else:
        ppl_subset = val

    # ---- 1. Perplexity (tuned, and base if loaded) ----
    print(f"\nPerplexity on {len(ppl_subset):,} val examples …")
    ppl_base = {}
    if run_base:
        with tuned.disable_adapter():
            ppl_base = compute_perplexity(
                tuned, tokenizer, ppl_subset, max_seq_length=args.max_seq_length,
            )
    ppl_tuned = compute_perplexity(
        tuned, tokenizer, ppl_subset, max_seq_length=args.max_seq_length,
    )

    ppl_md = [
        "# Phase 7 — Perplexity",
        "",
        f"_Generated: {datetime.now().isoformat(timespec='seconds')}_",
        f"_Sample size: {len(ppl_subset):,} val examples. Scored on target text "
        f"tokens only (speaker prefix and end-of-turn excluded)._",
        "",
    ]
    if run_base:
        ppl_md += ["| slice | base | tuned | Δ |", "|-------|-----:|------:|--:|"]
        for slice_name in ["overall"] + sorted([k for k in ppl_tuned if k != "overall"]):
            b = ppl_base.get(slice_name, {}).get("perplexity", float("nan"))
            t = ppl_tuned.get(slice_name, {}).get("perplexity", float("nan"))
            delta = (t - b) / b * 100 if b and not math.isnan(b) else float("nan")
            ppl_md.append(f"| {slice_name} | {b:.2f} | {t:.2f} | {delta:+.1f}% |")
        ppl_md += [
            "",
            "_Pass criterion (EVAL_PLAN.md): tuned ≥ 25% lower than base on overall, "
            "no relationship slice worse than base._",
            "",
        ]
    else:
        ppl_md += ["_(--skip-base: untuned comparison omitted)_", "",
                   "| slice | tuned |", "|-------|------:|"]
        for slice_name in ["overall"] + sorted([k for k in ppl_tuned if k != "overall"]):
            t = ppl_tuned.get(slice_name, {}).get("perplexity", float("nan"))
            ppl_md.append(f"| {slice_name} | {t:.2f} |")
        ppl_md.append("")
    (args.out_dir / "perplexity.md").write_text("\n".join(ppl_md), encoding="utf-8")
    print("  -> eval/perplexity.md")

    # ---- 2. Generation samples (base vs tuned, side by side) ----
    print(f"\nGeneration samples …")
    # Pick fixed contexts per relationship from val.
    samples_md = [
        "# Phase 7 — Generation samples",
        "",
        f"_Generated: {datetime.now().isoformat(timespec='seconds')}_",
        f"_temperature={args.gen_temperature}, top_p={args.gen_top_p}, "
        f"max_new_tokens={args.gen_max_new_tokens}_",
        "",
        "_For each fixed context, BASE = untuned model, TUNED = with LoRA adapter._",
        "_Manual annotation: mark each TUNED row with `me: yes/no/maybe`._",
        "",
    ]
    relationships = sorted({e["relationship"] for e in val})
    chosen_examples = []
    for rel in relationships:
        rel_pool = [e for e in val if e["relationship"] == rel]
        n = min(args.gen_per_relationship, len(rel_pool))
        chosen = rng.sample(rel_pool, n)
        chosen_examples.extend((rel, ex) for ex in chosen)

    # One record per context; reused by the style classifier and written to
    # samples.json for scripts/09_blind_eval.py.
    sample_records: list[dict] = []
    for rel in relationships:
        samples_md.append(f"## {rel}")
        samples_md.append("")
        for i, (r, ex) in enumerate([t for t in chosen_examples if t[0] == rel], 1):
            tuned_gen = generate_response(
                tuned, tokenizer, ex,
                max_new_tokens=args.gen_max_new_tokens,
                temperature=args.gen_temperature,
                top_p=args.gen_top_p,
                repetition_penalty=args.gen_repetition_penalty,
                seed=args.seed + i,
            )
            base_gen = None
            if run_base:
                with tuned.disable_adapter():
                    base_gen = generate_response(
                        tuned, tokenizer, ex,
                        max_new_tokens=args.gen_max_new_tokens,
                        temperature=args.gen_temperature,
                        top_p=args.gen_top_p,
                        repetition_penalty=args.gen_repetition_penalty,
                        seed=args.seed + i,
                    )
            samples_md.append(f"### {rel}/{i}")
            samples_md.append("")
            samples_md.append("**Context:**")
            for c in ex["context"]:
                samples_md.append(f"- {c['speaker']}: {c['text']}")
            samples_md.append("")
            samples_md.append(f"**Ground truth target:** {ex['target']}")
            samples_md.append("")
            if base_gen is not None:
                samples_md.append(f"**BASE  →** {base_gen}")
                samples_md.append("")
            samples_md.append(f"**TUNED →** {tuned_gen}")
            samples_md.append("")
            samples_md.append("`me: ` (yes/no/maybe — fill in manually)")
            samples_md.append("")
            sample_records.append({
                "id": f"{rel}/{i}",
                "relationship": rel,
                "relationship_token": ex.get("relationship_token", f"<{rel}>"),
                "context": ex["context"],
                "target": ex["target"],
                "tuned": tuned_gen,
                "base": base_gen,
            })
    (args.out_dir / "samples.md").write_text("\n".join(samples_md), encoding="utf-8")
    (args.out_dir / "samples.json").write_text(
        json.dumps(sample_records, ensure_ascii=False, indent=1), encoding="utf-8",
    )
    print("  -> eval/samples.md, eval/samples.json")

    # ---- 3. Style classifier (only if negative-class data is available) ----
    classifier_md = ["# Phase 7 — Style classifier", "",
                     f"_Generated: {datetime.now().isoformat(timespec='seconds')}_", ""]
    neg_files = sorted(args.negatives_dir.glob("*.txt")) if args.negatives_dir.exists() else []
    if not neg_files:
        classifier_md.append(
            f"_No negative-class corpora found in `{args.negatives_dir}`. "
            f"Skipping classifier eval. Drop `.txt` files (one Manglish snippet per line) "
            f"into that directory and re-run — recommended sources: r/Kerala posts, "
            f"public Telegram Manglish channels._"
        )
    else:
        # Positive class: self messages from train (not val) to avoid leakage.
        positive_texts = [
            ex["target"] for ex in train if ex["target"] and ex["target"] != "[media]"
        ]
        # Use a manageable subset.
        rng.shuffle(positive_texts)
        positive_texts = positive_texts[:5000]

        # Texts to score, all for the same fixed val contexts as samples.md:
        # the real held-out reply (the ceiling), the tuned model, and the base.
        scored = {"real reply (ceiling)": [r["target"] for r in sample_records],
                  "tuned": [r["tuned"] for r in sample_records]}
        if run_base:
            scored["base"] = [r["base"] for r in sample_records]

        pos_lc = [truncate_to_tokens(t, 8) for t in positive_texts]
        n_gen = len(sample_records)
        classifier_md.append(
            f"_Positive class: {len(positive_texts):,} of my train replies. Scored: "
            f"{n_gen} val contexts — the real reply, the tuned generation"
            f"{', the base generation' if run_base else ''}. "
            f"'me' rate = share the classifier labels as mine._"
        )
        classifier_md.append("")
        for nf in neg_files:
            with nf.open(encoding="utf-8") as f:
                neg_texts = [line.strip() for line in f if line.strip()]
            classifier_md.append(f"### Negative class: `{nf.stem}` ({len(neg_texts):,} texts)")
            classifier_md.append("")
            if len(neg_texts) < 50:
                classifier_md += ["_Too few samples — skipped._", ""]
                continue
            clf, vec, acc = train_style_classifier(positive_texts, neg_texts)
            # Length-controlled: truncate everything to 8 tokens and retrain, so
            # the classifier can't win on length alone.
            clf_lc, vec_lc, acc_lc = train_style_classifier(
                pos_lc, [truncate_to_tokens(t, 8) for t in neg_texts],
            )
            classifier_md += [
                "| scored | 'me' rate | 'me' rate (length-controlled, 8 tokens) |",
                "|--------|----------:|---------------------------------------:|",
            ]
            for name, texts in scored.items():
                me = classify_as_me(clf, vec, texts)
                me_lc = classify_as_me(
                    clf_lc, vec_lc, [truncate_to_tokens(t, 8) for t in texts],
                )
                classifier_md.append(f"| {name} | {me:.1%} | {me_lc:.1%} |")
            classifier_md += [
                "",
                f"_Classifier holdout accuracy: {acc:.1%} "
                f"(length-controlled: {acc_lc:.1%})._",
                "",
            ]
        classifier_md.append(
            "_Pass criterion (EVAL_PLAN.md): tuned ≥ 70% 'me' rate against the "
            "length-controlled negative class. The real-reply row is the ceiling._"
        )
    (args.out_dir / "style_classifier.md").write_text(
        "\n".join(classifier_md), encoding="utf-8",
    )
    print("  -> eval/style_classifier.md")

    # ---- 4. Memorization audit ----
    if args.skip_memorization:
        print("\nMemorization audit skipped (--skip-memorization).")
        print("\nDone. Review eval/*.md before launching Phase 8 (demo).")
        return
    # Greedy decoding (the model's single most likely reply) on long, unique
    # train targets, and the same on unseen val targets as a baseline. Only the
    # excess of train over val counts as memorization (ADR-006).
    train_target_counts = Counter(normalize_target(ex["target"]) for ex in train)
    repeated_in_train = {t for t, c in train_target_counts.items() if c > 1}
    train_pool = memorization_candidates(
        train, args.memorization_min_words, exclude_targets=repeated_in_train,
    )
    # Val targets that also occur in train aren't "unseen" — exclude them.
    val_pool = memorization_candidates(
        val, args.memorization_min_words, exclude_targets=set(train_target_counts),
    )
    mem_train = rng.sample(train_pool, min(args.memorization_sample, len(train_pool)))
    mem_val = rng.sample(val_pool, min(args.memorization_sample, len(val_pool)))
    print(f"\nMemorization audit: {len(mem_train)} train + {len(mem_val)} val examples "
          f"(targets ≥ {args.memorization_min_words} words) …")

    def audit(examples: list[dict], split: str) -> list[dict]:
        rows = []
        for ex in examples:
            gen = generate_response(
                tuned, tokenizer, ex,
                max_new_tokens=args.gen_max_new_tokens,
                repetition_penalty=1.0,
                do_sample=False,
            )
            flag = memorization_flag(
                ex["target"], gen,
                jaccard_threshold=args.memorization_jaccard_threshold,
                lcs_threshold=args.memorization_lcs_threshold,
            )
            rows.append({
                "split": split,
                "session_id": ex["session_id"],
                "relationship": ex["relationship"],
                "target": ex["target"],
                "generation": gen,
                **flag,
            })
        return rows

    train_rows = audit(mem_train, "train")
    val_rows = audit(mem_val, "val")
    train_rate = sum(r["flagged"] for r in train_rows) / max(len(train_rows), 1)
    val_rate = sum(r["flagged"] for r in val_rows) / max(len(val_rows), 1)
    gate_passes, excess = memorization_gate(
        train_rate, val_rate, max_excess=args.memorization_max_excess,
    )
    if not mem_train or not mem_val:
        gate_passes = False  # can't establish a baseline → don't green-light

    mem_md = [
        "# Phase 7 — Memorization audit",
        "",
        f"_Generated: {datetime.now().isoformat(timespec='seconds')}_",
        f"_Greedy decoding. Targets ≥ {args.memorization_min_words} words; train "
        f"targets that repeat in train and val targets that occur in train are excluded._",
        f"_Flag: Jaccard ≥ {args.memorization_jaccard_threshold} or "
        f"LCS ≥ {args.memorization_lcs_threshold}_",
        "",
        "| split | audited | flagged | rate |",
        "|-------|--------:|--------:|-----:|",
        f"| train (seen) | {len(train_rows)} | {sum(r['flagged'] for r in train_rows)} "
        f"| {train_rate:.1%} |",
        f"| val (unseen baseline) | {len(val_rows)} | "
        f"{sum(r['flagged'] for r in val_rows)} | {val_rate:.1%} |",
        "",
        f"**Excess (train − val): {excess:+.1%}  (gate: ≤ {args.memorization_max_excess:.0%})**",
        "",
        f"**Phase 8 gate: {'PASSED — demo OK' if gate_passes else 'FAILED — do not deploy demo'}**",
        "",
        "_Review the flagged train examples below even if the gate passes._",
        "",
        "## Flagged examples",
        "",
    ]
    for i, r in enumerate([r for r in train_rows + val_rows if r["flagged"]], 1):
        mem_md.append(f"### {i}. {r['split']} | {r['relationship']} | "
                      f"jaccard={r['jaccard']:.2f} | lcs={r['lcs']:.2f}")
        mem_md.append(f"- target: {r['target']}")
        mem_md.append(f"- gen:    {r['generation']}")
        mem_md.append("")
    (args.out_dir / "memorization.md").write_text("\n".join(mem_md), encoding="utf-8")
    print(f"  train flag rate {train_rate:.1%}, val baseline {val_rate:.1%}, "
          f"excess {excess:+.1%}")
    print(f"  gate: {'PASSED' if gate_passes else 'FAILED'}")
    print("  -> eval/memorization.md")

    print("\nDone. Review eval/*.md before launching Phase 8 (demo).")


if __name__ == "__main__":
    main()
