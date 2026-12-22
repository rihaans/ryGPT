"""Build the style classifier's negative classes: Manglish that isn't me.

Two files, one per negative class (07_evaluate.py reports each separately):

1. youtube_manglish.txt — public Manglish from strangers.
   Source: community-datasets/offenseval_dravidian, `malayalam` config (train +
   validation): Malayalam–English code-mixed YouTube comments (CC-BY-4.0).
   Kept: no Malayalam-script characters (Manglish is Latin script), label
   Not_offensive; whitespace normalised; deduplicated.

2. chat_partners.txt — the other people in my own chats (same slang and topics,
   so the classifier has to pick up on me, not on the register). Every non-<self>
   context message in data/processed/train.jsonl, deduplicated, then a seeded
   sample of the same size as (1). Local only — never leaves the machine.

    python scripts/fetch_eval_negatives.py
    -> data/eval_negatives/{youtube_manglish,chat_partners}.txt  (gitignored)
"""
import _bootstrap  # noqa: F401

import argparse
import json
import random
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
SELF_TOKEN = "<self>"


def youtube_manglish() -> tuple[int, list[str]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.concat(
        pd.read_parquet(hf_hub_download(REPO, f, repo_type="dataset")) for f in FILES
    )
    keep = df[(df["label"] == NOT_OFFENSIVE) & ~df["text"].str.contains(MALAYALAM_SCRIPT)]
    return len(df), sorted({" ".join(t.split()) for t in keep["text"] if t.split()})


def chat_partner_messages(train_file: Path) -> set[str]:
    seen: set[str] = set()
    with train_file.open(encoding="utf-8") as f:
        for line in f:
            for m in json.loads(line)["context"]:
                text = " ".join(m["text"].split())
                if m["speaker"] != SELF_TOKEN and text and text != "[media]":
                    seen.add(text)
    return seen


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, default=Path("data/eval_negatives"))
    p.add_argument("--train-file", type=Path, default=Path("data/processed/train.jsonl"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    total, yt = youtube_manglish()
    (args.out_dir / "youtube_manglish.txt").write_text("\n".join(yt) + "\n", encoding="utf-8")
    print(f"youtube_manglish: {total:,} comments -> {len(yt):,} Latin-script, "
          f"not-offensive, unique")

    if not args.train_file.exists():
        print(f"chat_partners: skipped ({args.train_file} not found — run Phase 3 first)")
        return
    partners = sorted(chat_partner_messages(args.train_file))
    random.Random(args.seed).shuffle(partners)
    partners = partners[:len(yt)]  # same size as the public class
    (args.out_dir / "chat_partners.txt").write_text(
        "\n".join(partners) + "\n", encoding="utf-8",
    )
    print(f"chat_partners: {len(partners):,} messages from the other people in my chats")
    print(f"-> {args.out_dir}")


if __name__ == "__main__":
    main()
