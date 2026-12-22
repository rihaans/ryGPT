"""Fetch the style classifier's negative class: public Manglish that isn't me.

Source: community-datasets/offenseval_dravidian, `malayalam` config (train +
validation) — Malayalam–English code-mixed YouTube comments from the
DravidianCodeMix / Offenseval-Dravidian shared task (CC-BY-4.0).

Kept: comments with no Malayalam-script characters (Manglish is Latin script)
and label Not_offensive; whitespace normalised; deduplicated.

    python scripts/fetch_eval_negatives.py
    -> data/eval_negatives/youtube_manglish.txt  (gitignored; one comment per line)
"""
import _bootstrap  # noqa: F401

import argparse
import re
import sys
from pathlib import Path

REPO = "community-datasets/offenseval_dravidian"
FILES = [
    "malayalam/train-00000-of-00001.parquet",
    "malayalam/validation-00000-of-00001.parquet",
]
MALAYALAM_SCRIPT = re.compile("[ഀ-ൿ]")
NOT_OFFENSIVE = 0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("data/eval_negatives/youtube_manglish.txt"))
    args = p.parse_args()

    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.concat(
        pd.read_parquet(hf_hub_download(REPO, f, repo_type="dataset")) for f in FILES
    )
    keep = df[(df["label"] == NOT_OFFENSIVE) & ~df["text"].str.contains(MALAYALAM_SCRIPT)]
    lines = sorted({" ".join(t.split()) for t in keep["text"] if t.split()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(df):,} comments -> {len(lines):,} Latin-script, not-offensive, unique "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
