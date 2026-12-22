# eval/

Eval outputs land here. Everything except this README and `.gitkeep` is gitignored: these files can contain chat text, so un-ignore one only after checking it by hand.

What the scripts write:
- `data_stats.md` / `data_stats.json`: dataset summary (`04_data_stats.py`)
- `tokenizer_compression.md`: tokenizer check (`05_train_tokenizer.py`)
- `perplexity.md`: base vs fine-tuned perplexity (`07_evaluate.py`)
- `style_classifier.md`: "does it sound like me" classifier (`07_evaluate.py`, needs `fetch_eval_negatives.py` first)
- `samples.md` / `samples.json`: generated replies next to the real ones (`07_evaluate.py`; contains chat text)
- `memorization.md`: the memorization audit that gates any demo (`07_evaluate.py`)

See [.docs/EVAL_PLAN.md](../.docs/EVAL_PLAN.md) for the methodology.
