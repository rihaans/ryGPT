# Decisions log — ryGPT

Lightweight ADR-style log. Each entry: *what was decided, why, what alternatives were rejected, what would force a re-decision*. Open items at top.

---

## Open — to decide before relevant phase starts

### ADR-001 — Relationship token granularity (decide before Phase 3)
**Question:** Use a single `<friend>` token for both individual-friend chats, or distinct `<friend_1>` / `<friend_2>`?

**Options:**
- **(A) Collapse to `<friend>`** — matches PROJECT.md literal spec, fewer tokens, more data per token.
- **(B) Distinct `<friend_1>` / `<friend_2>`** — preserves per-person register signal. Anonymization still holds (the token doesn't identify the friend to anyone reading the model).
- **(C) Collapse but keep `<person_N>` speaker IDs in context** — relationship token says "friend," but the context still shows which `<person_N>` is talking. The model can learn person-specific style from context alone, without it leaking into the top-level conditioning.

**Currently leaning toward (C)** — best of both, doesn't multiply rare tokens, preserves signal that's already in `context[].speaker`.

**Forces re-decision:** if Phase 4 stats show per-friend message counts are very lopsided, may want (B) so the underrepresented friend doesn't get drowned.

### ADR-002 — Session gap threshold (decide before Phase 3)
**Question:** PROJECT.md says >2h. Reasonable?

**Default:** 2h.
**Concern:** WhatsApp chat often resumes after 6–12h with continuous topic. Cutting at 2h fragments coherent conversations and inflates session count.
**Plan:** Implement as a CLI arg with default 2h. In Phase 4 stats, print the session-count distribution at multiple thresholds (1h, 2h, 4h, 6h, 8h). Pick the elbow.

**Forces re-decision:** if 2h produces >10× more sessions than 6h with similar avg length, the longer threshold is probably right.

### ADR-003 — Style classifier negative class (decide before Phase 7)
**Question:** What's the "not-me" data for the style classifier?

**PROJECT.md suggests:** scraped Manglish from r/Kerala.

**Problem:** r/Kerala is long-form, political/cultural posts. My chats are short, conversational, code-switched. Classifier may learn "short vs long" not "me vs not-me."

**Options:**
- **(A) r/Kerala only** — fastest, but confounded.
- **(B) Public Telegram Manglish channels** (closer to chat register).
- **(C) Multiple negative classes, report each separately** (recommended).
- **(D) Self-vs-self holdout** — train classifier on (me-train, not-me) where "not-me" is a friend's messages from the same chats. Cleanest but anonymized data complicates this — `<self>` is the only label, friends' lines lose their identity.

**Currently leaning toward (C) with (A) + (B)** — report both numbers. Plus a "length-controlled" classifier that only sees the first 8 tokens to neutralize the length confound.

**Forces re-decision:** if accuracy varies wildly across (A) and (B), domain confound is real and the eval needs to be reported with that caveat.

**Decided 2026-12-22: (C) with two negative classes, reported separately, each also length-controlled.**
- **`youtube_manglish`** stands in for (A)/(B): 6,721 public Malayalam–English code-mixed YouTube comments (`community-datasets/offenseval_dravidian`, `malayalam`, CC-BY-4.0), Latin-script and Not_offensive only, deduplicated. It is public and reproducible (`scripts/fetch_eval_negatives.py`), unlike a Reddit/Telegram scrape, and its median of 7 words is closer to chat than r/Kerala posts. It is still comment register, not chat.
- **`chat_partners`** is (D), which turned out to be possible: the context turns keep their `<person_N>` speakers, so every non-`<self>` message is "not me" in the same chats, register and topics. 6,721 unique messages sampled from train contexts (97% from the best friend chat, matching the data). It stays local in gitignored `data/eval_negatives/`. This is the harder and more meaningful test: me versus the people I talk to.
- Each table also scores the real held-out replies for the same contexts (the ceiling) and, when run without `--skip-base`, the base model's replies.

### ADR-004 — Base model (decide after Phase 5)
**Question:** Qwen2.5-1.5B vs Llama-3.2-1B.

**Plan:** Run a quick perplexity check on a held-out anonymized sample with each. Pick the lower-perplexity base. If they're within 5%, prefer Qwen2.5-1.5B (better multilingual baseline historically).

**Forces re-decision:** GPU memory headroom on the rented box, or licensing constraints from Llama if the model is ever shared.

---

## Decided

### ADR-011 — Switch to Qwen2.5-7B-Instruct for the v2 run (decided 2026-07-20)
**Decision:** Retrain on **`Qwen/Qwen2.5-7B-Instruct`** instead of the base `Qwen/Qwen2.5-1.5B`. New self-contained trainer `scripts/train_7b.py`, new notebook `kaggle/ryGPT_train_7b.ipynb`, adapter written to `models/lora_adapter_7b/`. Same dataset and example format — no data changes.

**Why (two independent reasons):**
1. **Fixes the "never stops" failure at the source.** The base 1.5B checkpoint has no pretraining exposure to conversation turns that *end*; its prior is "text keeps going." A rank-16 LoRA over 2 epochs could not override that — direct logit inspection showed `<|im_end|>` probability stayed ~0.0004 right where a reply should end, at every checkpoint (including the last), in both fp16 and 4-bit inference. Generations ran to the token cap and drifted into foreign-script noise. The **Instruct** variant is chat-tuned: its `generation_config.json` already lists `<|im_end|>` (151645) as a stop id, and it was trained to emit it after every turn. So it stops on its own — the whole class of "never stops" bugs disappears rather than being patched at inference (the structural-stopping / bad-words-ban / lowered-max-tokens workarounds in `src/eval.py` stay as belt-and-suspenders but should rarely fire).
2. **Coherence.** 1.5B replies were often locally-styled but semantically thin — the remaining quality complaint. 7B has materially more capacity for contextual reasoning, which is the actual lever (perplexity was already excellent and is not the bottleneck).

**Alternatives rejected:**
- **Patch the 1.5B base further** (higher rank, `modules_to_save=["embed_tokens","lm_head"]`, more epochs): more GPU for a smaller ceiling, and doesn't address coherence.
- **3B-Instruct:** the sweet spot for training time, but the user prioritized reply quality over turnaround.
- **Keep base, rely on inference workarounds:** they suppress the *symptom* (garbage tail) but the model still doesn't know when it's done — brittle, and leaves coherence untouched.

**Cost accepted:** 7B is ~4-5x the FLOPs/step of 1.5B. Even at 1 epoch (`train_7b.py` default — the 1.5B eval_loss bottomed near epoch 1.5, so >1 epoch overfits) this is several Kaggle sessions. `train_7b.py` + notebook §6b handle cross-session checkpoint/resume; `save_steps=1000` caps lost work on a crash.

**Amended 2026-12-21:** `train_7b.py` is now a thin wrapper that runs `06_train_model.py` with 7B defaults, so both sizes share the prompt format, masking, time limit and resume logic. The "same dataset, no data changes" note above no longer holds: the data is now burst-level (ADR-012), and `--max-seq-length` is 384 for both sizes.

**Forces re-decision:** if 7B won't fit the T4 memory budget even at `--batch-size 1 --grad-accum 16`, fall back to 3B-Instruct (same script, `--base-model Qwen/Qwen2.5-3B-Instruct`). If eval_loss is still falling at the end of epoch 1, bump to 2.

### ADR-009 — Class imbalance across relationships (decided 2026-05-18)
**Decision:** Train on the full dataset as-is. No downsampling, no stratification, no per-relationship loss weighting. Accept that ~97% of messages are from the Alex chat (`<best_friend>`).

**Why:** The user's intended primary use of the model is best-friend-style generation. Equalizing relationships would dilute the target style. Per-relationship eval numbers will show `<best_friend>` strongest; that's intentional bias, not a failure.

**Forces re-decision:** if Phase 7 shows `<friend>` / `<group>` perplexity is *worse than the untuned base* (i.e. negative transfer from best-friend-dominant data), revisit.

### ADR-005 — Custom tokenizer extension threshold
**Decision:** Extend base vocab only if custom BPE compresses Manglish ≥ 1.5× better than base tokenizer.

**Why:** Below 1.5×, the embedding-resize + retraining cost isn't worth the marginal compression. Above 1.5×, longer sequences are eating real budget.

**Source:** PROJECT.md Phase 5.

**Outcome (2026-05-19):** Custom BPE measured **1.41×** on targets, **1.28×** on full sequences. Below threshold → **skipped**. Base Qwen2.5 tokenizer used as-is.

### ADR-010 — Don't add `<self>` / `<best_friend>` / `<person_N>` / `[media]` etc. as atomic tokens
**Decision:** Let the base Qwen2.5 tokenizer fragment our project tokens naturally (`<self>` → 3 subword pieces, `<person_N>` → 5). Do NOT call `tokenizer.add_special_tokens` or `model.resize_token_embeddings` anywhere in the pipeline.

**Why:** First smoke run (1000 examples, 1 epoch) produced **Thai script** at every speaker prefix. Root cause: adding 15 new tokens inserted random rows into the embedding + lm_head matrices. The LoRA config only trains attention/MLP — it does NOT train the embedding or lm_head. So the new rows stayed randomly initialized and the model emitted random nearby tokens at those positions.

The alternatives were (a) `modules_to_save=["embed_tokens", "lm_head"]` which roughly doubles VRAM and was risky on a 24 GB box, or (b) smart embedding init (mean-of-existing) which still leaves the rows mostly stale. Fragmenting is the simplest path: the model just learns the multi-token sequence pattern from repetition. (Since ADR-012 the `<self>:` before the reply is prefilled in the prompt; the model still sees the pattern throughout the context.)

**How to apply:** In `scripts/06_train_model.py`, `07_evaluate.py`, `08_demo.py`, `chat.py`: do NOT modify the tokenizer or model vocab size. The chat-template formatter in `src/dataset.py` puts the tokens in as plain text and that's correct.

**Forces re-decision:** if Phase 7 generations show the model consistently failing to emit the speaker prefix (rather than learning the pattern), revisit by trying `modules_to_save` with reduced batch size.

### ADR-006 — Memorization gate on demo release
**Decision:** No demo (even local Gradio) if the model reproduces training targets (≥80% token overlap) more than 5 points more often than it "reproduces" unseen val targets.

**Why:** Memorization at this corpus size is plausible. Personal chat content reproduced verbatim is the worst-case failure for this project.

**Amended 2026-12-18:** the original gate was a raw >5% of 200 sampled train targets, with sampled decoding. 51% of per-message targets were exact duplicates of other targets ("ok", "hmm") and the median target was 2 words, so the raw rate mostly measured stock phrases. Now: targets ≥ 6 words only; train targets that repeat in train are excluded; greedy decoding; and the same audit on val targets that never appear in train gives a baseline. The gate is on train rate − val rate.

**Mitigations if gate trips:** more regularization (higher LoRA dropout), fewer epochs, more aggressive dedup of near-duplicate training examples.

### ADR-007 — Train/val split granularity
**Decision:** Split by `session_id`, not by message.

**Why:** Messages within a session are conditionally dependent. Splitting by message leaks future context into val and inflates eval numbers.

**Source:** PROJECT.md Phase 3.

### ADR-008 — Privacy posture
**Decision:**
- Raw chat data and `name_mapping.json` never enter version control.
- Anonymized derivatives also gitignored (still personal content, just de-identified).
- Model not released publicly without explicit decision + passed memorization audit.
- Eval markdown files in `eval/` may contain generated samples; review before commit.

**Why:** This is non-public personal data. The audit cost of accidentally committing it is real. Default-deny via `.gitignore`.

---

### ADR-012 — One training example per burst, not per message (decided 2026-12-18)
**Decision:** Consecutive `<self>` messages form one target (joined with `\n`). Context is counted in turns (runs of one speaker), default 8, not raw messages. Chat output is split back into bubbles on `\n`.

**Why:** I text in bursts. With one example per message, 57% of targets followed one of my own messages, so the model was trained on assistant→assistant turns, which never happen at inference, and mostly learned to emit the first fragment of a burst (median target: 2 words, 49% single-word). Merging matches how the chat demo is used.

**Effect:** 301,612 → 130,102 train examples. Median target 2 → 3 words, mean 4.8; mean 2.3 messages per burst. Sequences got longer (8 turns ≈ 16 messages): mean 194 tokens, p95 320, so `--max-seq-length` went 256 → 384, with oldest context turns dropped for the ~2% that are longer. Default epochs → 1.

**Forces re-decision:** if generations run on far too long (bursts merging unrelated thoughts), split bursts on an intra-burst time gap (e.g. > 10 min).

### ADR-013 — `<self>:` prefix in the prompt; loss only on the reply text (decided 2026-12-18)
**Decision:** The prompt ends `<|im_start|>assistant\n<self>:` (prefilled at inference too). Labels cover only `" " + target + <|im_end|>`. Perplexity in Phase 7 excludes the `<|im_end|>` too. Generation stops on `<|im_end|>` as well as `<|endoftext|>`. All of this lives in `src/prompting.py`, used by training, eval, chat and demo.

**Why:** Under per-message examples, ~51% of supervised tokens were the identical `<`, `self`, `>:` prefix plus `<|im_end|>\n`. That diluted the loss and inflated the base-vs-tuned perplexity gap (base has never seen `<self>:`; tuned predicts it perfectly). Separately, base Qwen2.5's generation config stops only on `<|endoftext|>` (151643), not `<|im_end|>` (151645), so generation ran past the reply.

**Inference backstops (from the July 1.5B run, kept):** besides the stop ids, generation bans tokens from scripts that never appear in Manglish and stops once the model starts another speaker's turn (`<self>:` / `<person_N>:`) or passes 8 lines. The July version stopped at the first newline, which would cut every multi-message burst short.

**Note:** prompt and completion are tokenized separately; a test checks this equals joint tokenization with the real Qwen2.5 tokenizer, so training matches what the model sees at inference.

## Template for new entries
```
### ADR-NNN — short title
**Question / Decision:** ...
**Why:** ...
**Alternatives:** ...
**Forces re-decision:** ...
```
