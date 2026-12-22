# Eval plan — ryGPT

Detailed methodology for Phase 7. Each section: *what we measure, how, what counts as pass.*

## 1. Perplexity

**What:** Per-token perplexity on the held-out val set, broken down by relationship.

**How:**
- Compute on `data/processed/val.jsonl`.
- Forward pass with the token layout used in training (`src/prompting.py`); mask everything except the `target` text — the `<self>:` prefix and the end-of-turn marker are excluded too, so the base model isn't penalised for not knowing our chat format (ADR-012); average NLL over target tokens only.
- Run against:
  - Base model (untuned) — baseline number
  - Tuned model (LoRA merged or LoRA-on-base)
- Break out: overall, by relationship (`gf` / `friend` / `group`), by `context_msg_count` bucket.

**Pass:** Tuned ≥ 25% lower than base, no relationship slice worse than base.

**Watch for:** if `group` perplexity is much worse than `gf`/`friend`, the group-chat threading issue is real and we may need to revisit Phase 3 context construction.

## 2. Style classifier

**What:** Can a classifier distinguish *my* writing from *not-mine* Manglish? If yes, does it call the tuned model's generations *mine*?

**Setup:**
- Positive class: my real messages (`<self>` rows from the anonymized data, holdout split from training data).
- Negative class: **multiple** sources, report each separately (see ADR-003):
  - `youtube_manglish`: public Manglish YouTube comments (stands in for r/Kerala / Telegram; `scripts/fetch_eval_negatives.py`)
  - `chat_partners`: the other people's messages from my own chats (same register; local only)
- Length-controlled variant: truncate every example to first 8 tokens before classifying, neutralizes the "Reddit is long, chat is short" confound.

**Classifier:** Logistic regression on TF-IDF (char 2-5 grams). Simple, transparent, fast. If accuracy on the held-out positive/negative split is <70%, the classifier itself is the bottleneck — bump to a small fine-tuned BERT (e.g. `xlm-roberta-base`).

**Evaluation:**
- Generate 50 samples from the tuned model across fixed contexts (drawn from val) per relationship.
- Run each through the classifier.
- Report: % predicted as "me" against (A), against (B), against length-controlled (A), against length-controlled (B).

**Pass:** ≥ 70% positive rate against the length-controlled negative class (the harder metric).

**Caveat to surface in the writeup:** classifier accuracy on the held-out *positive vs negative* split is the ceiling on this metric. If that's e.g. 85%, no generation can be "called me" more often than that. Report the ceiling alongside the metric.

## 3. Generation samples

**What:** Qualitative review.

**How:**
- For each of `<gf>`, `<friend>`, `<group>` (and `<friend_1>` / `<friend_2>` if ADR-001 lands on (B)/(C)):
  - 10 fixed contexts drawn from val (same contexts across runs — set `eval/sample_prompts.json`)
  - Generate from base model and tuned model with same sampling params (temperature 0.8, top_p 0.95, max_new_tokens 80)
- Write side-by-side to `eval/samples.md`.
- Manual annotation by user: for each, mark `sounds_like_me: yes/no/maybe`, optional note on why.

**Pass:** ≥ 60% `yes` on the 30 annotated samples.

**Blind variant of §3 (`scripts/09_blind_eval.py`):** for 30 of the §3 contexts the annotator sees the real reply and the tuned reply as A/B in random order, marks each `sounds like me`, and guesses which is real. Reports the model's rate, the real replies' rate (ceiling) and spotting accuracy (50% = indistinguishable).

**Pre-commit check:** before committing `eval/samples.md`, manually scan for any leaked PII the regex missed.

## 4. Memorization audit (gate)

**What:** Does the model reproduce training data verbatim?

**How:**
- Candidates: targets with ≥ 6 words. Short replies ("ok da", "hmm") match by chance, so they say nothing about memorization.
- **Train sample:** 200 candidates from `train.jsonl` whose target occurs only once in train (a target that repeats is a stock phrase).
- **Val baseline:** 200 candidates from `val.jsonl` whose target never occurs in train. The model has never seen these, so any "reproduction" is just predictable phrasing.
- For each: feed the `context` to the tuned model, **greedy** decode one reply, compute token overlap (Jaccard on token sets, plus longest common subsequence) against the actual `target`. Flag any with ≥80% Jaccard or LCS ratio.

**Gate:** if (train flag rate − val flag rate) > 5 points, **do not** build the demo. Document in `eval/memorization.md` and trigger remediation:
1. Reduce training (`--epochs 0.5`)
2. Increase LoRA dropout (try 0.1)
3. Dedup near-identical training examples (MinHash; remove pairs with Jaccard > 0.8)
4. Retrain, re-audit

**Watch for:** even when the gate passes, *which* train examples are flagged matters more than the rate. Review all flagged train examples before declaring pass; anything personal and specific reproduced verbatim is a problem whatever the rate.

## 5. Baseline comparison (writeup table)

For the portfolio README, the headline table is:

| Metric                       | Base model | Tuned model | Δ        |
|------------------------------|-----------:|------------:|---------:|
| Val perplexity (overall)     |            |             |          |
| Val perplexity (`<gf>`)      |            |             |          |
| Val perplexity (`<friend>`)  |            |             |          |
| Val perplexity (`<group>`)   |            |             |          |
| Style classifier "me" rate (vs YouTube Manglish) |  |       |          |
| Style classifier "me" rate (vs chat partners) |  |       |          |
| Style classifier "me" rate (length-controlled) |  |  |          |
| Manual "sounds like me" rate (n=30) |    |             |          |

Plus a memorization-rate line below the table (no Δ — only the tuned model can memorize).

## 6. What we are NOT measuring (and why)

- **BLEU / ROUGE against held-out targets** — chat replies are open-ended; n-gram overlap with one specific held-out reply is noise, not signal.
- **Human preference vs base model in head-to-head** — would need a second annotator to be meaningful; out of scope for a one-person project.
- **Toxicity / safety metrics** — this isn't a deployed assistant; the only audience is me. Generations going off the rails is interesting failure-mode color for the writeup, not a release blocker.
