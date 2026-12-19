# Kaggle deployment — full training run (free)

Training on Kaggle's free GPU tier (**GPU T4 ×2**, 16 GB each). Cost: **$0**. Both notebooks clone this repo from GitHub, so whatever is on `main` is what trains.

| Notebook | Model | Adapter written to | Notes |
|---|---|---|---|
| `kaggle/ryGPT_train_7b.ipynb` | Qwen2.5-7B-Instruct | `models/lora_adapter_7b/` | Current plan (ADR-011). Slower; may take more than one session. |
| `kaggle/ryGPT_train.ipynb` | Qwen2.5-1.5B (base) | `models/lora_adapter/` | Faster fallback. |

Both use `accelerate launch --multi_gpu` (one full model copy per GPU), stop cleanly after `--max-train-hours 10`, and resume from the last checkpoint in a later session. Run times are not measured yet on the burst-level dataset.

> **About bf16:** T4 does not support bf16. The scripts check compute capability and use fp16 on T4 automatically.

## 1. One-time account setup
1. Sign in at **kaggle.com**.
2. Profile picture (top right) → **Settings** → **Phone verification**. Kaggle won't give a notebook a GPU or internet access until the phone number is verified.

## 2. Upload the data as a private dataset
The files are produced locally by `scripts/03_build_dataset.py`:

- `data/processed/train.jsonl` (~136 MB)
- `data/processed/val.jsonl` (~13 MB)

Do **not** upload `data/anonymized/name_mapping.json`: it maps the anonymized tokens back to real names, and training never reads it.

1. On kaggle.com, click **Datasets** in the left sidebar → **+ New Dataset**.
2. Drag in the two files (or **Browse Files**).
3. **Title:** `rygpt-data`.
4. **Visibility:** **Private** — the files contain your messages.
5. **Create**, and wait until processing finishes.

To replace the data later: open the dataset → **New Version** → upload the new files.

## 3. Create the notebook
1. On kaggle.com: **+ Create** (top left) → **New Notebook**.
2. Notebook menu: **File → Import Notebook** → upload `kaggle/ryGPT_train_7b.ipynb` (or `ryGPT_train.ipynb` for 1.5B).
3. Right sidebar → **Session options**:
   - **Accelerator:** GPU T4 ×2
   - **Internet:** On
4. Right sidebar → **Input** → **+ Add Input** → **Datasets** → **Your Work** → `rygpt-data` → **+**.

## 4. Run
**Save Version** (top right) → **Save & Run All (Commit)** → **Save**. This runs headless, so you can close the tab (an interactive **Run All** dies after ~20 min idle).

What to check in the log (open the running version → **Logs**):
- §1: two Tesla T4 GPUs, `fp16`.
- §4: `Environment OK` (transformers 4.x, peft 0.17.x).
- §5: both files copied, no `name_mapping.json` warning.
- §6: `train: 130,102 | val: 13,046`.
- §7: kept/dropped counts (a handful dropped), `~4.1k optimizer steps … (2 GPU process(es))`, a log line every 50 steps.

Losses are not comparable with runs before 2026-12 — only the reply text is scored now (ADR-013).

## 5. If it stopped on the time limit
The log ends training with `[time limit] 10 h reached at step N` and §8 says eval was skipped. The version's output keeps the checkpoint.

1. Open the notebook in the editor again.
2. Right sidebar → **Input** → **+ Add Input** → **Notebooks** → **Your Work** → this notebook (its latest version) → **+**.
3. **Save Version → Save & Run All (Commit)** again. §6b copies the checkpoint in and training continues where it stopped.

Repeat until §8 runs the evaluation.

## 6. Download and use the adapter
1. **Your Work → Notebooks →** this notebook → the finished version → **Output** tab.
2. Download `rygpt_lora_adapter_7b.tar.gz` (or `rygpt_lora_adapter.tar.gz`) into the project folder.
3. Locally:
   ```powershell
   cd C:\Users\rihaa\Development\Projects\ryGPT
   tar -xzf rygpt_lora_adapter_7b.tar.gz
   python scripts/chat.py --adapter-dir models/lora_adapter_7b --load-4bit
   ```
   (1.5B: `python scripts/chat.py --adapter-dir models/lora_adapter`; it fits without `--load-4bit`.)
4. Read `eval/memorization.md`. If it says **FAILED — do not deploy demo**, don't share the model or run the public demo (ADR-006).

## Kaggle quirks
- **30 GPU hours/week** quota. Click **Stop** on interactive sessions you aren't using.
- **12 h session limit** — `--max-train-hours 10` leaves ~2 h for eval and packaging.
- **Out of memory (7B):** change the training cell to `--batch-size 1 --grad-accum 16` (same effective batch).
- **Hugging Face rate limits:** add a read token as a Kaggle Secret named `HF_TOKEN` (**Add-ons → Secrets**).
- The notebook output contains a copy of the repo including `data/processed/` — keep the notebook **private**.
