"""Blind "does this sound like me?" eval — build the sheet, then score it.

Reads eval/<run>/samples.json written by 07_evaluate.py (no GPU needed).

    python scripts/09_blind_eval.py build --samples eval/local7b/samples.json
    # fill in eval/blind_eval.md, then:
    python scripts/09_blind_eval.py score

Outputs (all under gitignored eval/):
    eval/blind_eval.md          the sheet to fill in (contains chat context)
    eval/blind_key.json         which slot holds the model — don't open before scoring
    eval/blind_eval_results.md  the scores
"""
import _bootstrap  # noqa: F401

import argparse
import json
import sys
from pathlib import Path

from src.blind_eval import (
    has_answers,
    make_key,
    parse_sheet,
    render_results,
    render_sheet,
    score,
    select_items,
)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Create the blind sheet and its key.")
    b.add_argument("--samples", type=Path, default=Path("eval/local7b/samples.json"))
    b.add_argument("--sheet", type=Path, default=Path("eval/blind_eval.md"))
    b.add_argument("--key", type=Path, default=Path("eval/blind_key.json"))
    b.add_argument("--per-relationship", type=int, default=10)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--force", action="store_true",
                   help="Overwrite a sheet that already has answers in it.")

    s = sub.add_parser("score", help="Score a filled-in sheet.")
    s.add_argument("--sheet", type=Path, default=Path("eval/blind_eval.md"))
    s.add_argument("--key", type=Path, default=Path("eval/blind_key.json"))
    s.add_argument("--out", type=Path, default=Path("eval/blind_eval_results.md"))
    s.add_argument("--pass-threshold", type=float, default=0.6)

    args = p.parse_args()

    if args.cmd == "build":
        if (args.sheet.exists() and not args.force
                and has_answers(args.sheet.read_text(encoding="utf-8"))):
            raise SystemExit(f"{args.sheet} already has answers — pass --force to overwrite.")
        records = json.loads(args.samples.read_text(encoding="utf-8"))
        items = select_items(records, args.per_relationship, args.seed)
        args.sheet.parent.mkdir(parents=True, exist_ok=True)
        args.sheet.write_text(render_sheet(items), encoding="utf-8")
        args.key.write_text(json.dumps(make_key(items, args.seed), indent=1), encoding="utf-8")
        print(f"{len(items)} items -> {args.sheet}  (key: {args.key})")
    else:
        key = json.loads(args.key.read_text(encoding="utf-8"))
        answers = parse_sheet(args.sheet.read_text(encoding="utf-8"))
        md = render_results(score(answers, key), pass_threshold=args.pass_threshold)
        args.out.write_text(md, encoding="utf-8")
        print(md)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
