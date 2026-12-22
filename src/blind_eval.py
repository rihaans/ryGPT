"""Blind "does this sound like me?" eval (EVAL_PLAN.md §3, PRD success criterion #4).

For each fixed val context the annotator sees two replies, A and B, in random
order: one is the real held-out reply, the other the tuned model's generation.
They mark each "sounds like me: yes/no/maybe" and guess which one is real.

That yields three numbers:
  - model "sounds like me" rate  (the PRD metric, pass ≥ 60% yes)
  - real-reply "sounds like me" rate (the ceiling: how often real-me passes)
  - real-vs-model spotting accuracy (50% = indistinguishable)

The sheet is plain Markdown so it can be filled in any editor. The key (which
slot holds the model) lives in a separate JSON file.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict

ME_ANSWERS = {"y": "yes", "yes": "yes", "n": "no", "no": "no", "m": "maybe", "maybe": "maybe"}
REAL_ANSWERS = {"a": "A", "b": "B"}

_ITEM_RE = re.compile(r"^## (\d+)\b", re.MULTILINE)
_FIELD_RE = {
    "A": re.compile(r"^A sounds like me:[ \t]*(.*)$", re.MULTILINE),
    "B": re.compile(r"^B sounds like me:[ \t]*(.*)$", re.MULTILINE),
    "real": re.compile(r"^Real one is:[ \t]*(.*)$", re.MULTILINE),
}


def select_items(records: list[dict], per_relationship: int, seed: int) -> list[dict]:
    """Pick up to `per_relationship` records per relationship, shuffle across
    relationships, and assign the model's reply to slot A or B at random."""
    rng = random.Random(seed)
    by_rel: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_rel[r["relationship"]].append(r)
    picked = []
    for rel in sorted(by_rel):
        pool = by_rel[rel]
        picked.extend(rng.sample(pool, min(per_relationship, len(pool))))
    rng.shuffle(picked)
    items = []
    for n, r in enumerate(picked, 1):
        model_slot = rng.choice("AB")
        real_slot = "B" if model_slot == "A" else "A"
        items.append({
            "n": n,
            "id": r["id"],
            "relationship": r["relationship"],
            "context": r["context"],
            model_slot: r["tuned"],
            real_slot: r["target"],
            "model_slot": model_slot,
        })
    return items


def _reply_lines(text: str) -> list[str]:
    bubbles = [b.strip() for b in (text or "").split("\n") if b.strip()]
    return [f"> {b}" for b in bubbles] or ["> _(empty reply)_"]


def render_sheet(items: list[dict]) -> str:
    out = [
        "# Blind eval — does this sound like me?",
        "",
        "For each conversation there are two replies, **A** and **B**. One is what I",
        "actually sent; the other was written by the model. Read the context, then fill in:",
        "",
        "- `A sounds like me:` and `B sounds like me:` → `yes` / `no` / `maybe`",
        "- `Real one is:` → `A` or `B` (your best guess)",
        "",
        "Lines inside a reply are separate WhatsApp messages sent in a row.",
        "Don't open `blind_key.json` until you're done. Score with:",
        "`python scripts/09_blind_eval.py score`",
        "",
    ]
    for it in items:
        out += ["---", "", f"## {it['n']} · {it['relationship']}", "", "**Context**", ""]
        out += [f"- {c['speaker']}: {c['text']}" for c in it["context"]]
        out += ["", "**A**", ""] + _reply_lines(it["A"])
        out += ["", "**B**", ""] + _reply_lines(it["B"])
        out += ["", "A sounds like me: ", "B sounds like me: ", "Real one is: ", ""]
    return "\n".join(out)


def make_key(items: list[dict], seed: int) -> dict:
    return {
        "seed": seed,
        "items": [
            {"n": it["n"], "id": it["id"], "relationship": it["relationship"],
             "model_slot": it["model_slot"]}
            for it in items
        ],
    }


def parse_sheet(text: str) -> dict[int, dict]:
    """Return {item number: {"A": ..., "B": ..., "real": ...}}; unanswered or
    unrecognised answers come back as None."""
    answers: dict[int, dict] = {}
    starts = list(_ITEM_RE.finditer(text))
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        block = text[m.end():end]
        row = {}
        for field, rx in _FIELD_RE.items():
            fm = rx.search(block)
            raw = fm.group(1).strip().strip("`*_").lower() if fm else ""
            table = REAL_ANSWERS if field == "real" else ME_ANSWERS
            row[field] = table.get(raw)
        answers[int(m.group(1))] = row
    return answers


def has_answers(text: str) -> bool:
    return any(v is not None for row in parse_sheet(text).values() for v in row.values())


def _rates(values: list[str]) -> dict:
    n = len(values)
    return {
        "n": n,
        **{k: (values.count(k) / n if n else float("nan")) for k in ("yes", "maybe", "no")},
    }


def score(answers: dict[int, dict], key: dict) -> dict:
    """Aggregate answers against the key: overall and per relationship."""
    groups: dict[str, dict[str, list]] = defaultdict(
        lambda: {"model": [], "real": [], "spot": []}
    )
    unanswered = 0
    for k in key["items"]:
        row = answers.get(k["n"])
        if row is None or all(v is None for v in row.values()):
            unanswered += 1
            continue
        model_slot = k["model_slot"]
        real_slot = "B" if model_slot == "A" else "A"
        for g in ("overall", k["relationship"]):
            if row[model_slot] is not None:
                groups[g]["model"].append(row[model_slot])
            if row[real_slot] is not None:
                groups[g]["real"].append(row[real_slot])
            if row["real"] is not None:
                groups[g]["spot"].append(row["real"] == real_slot)
    result = {"unanswered": unanswered, "groups": {}}
    for g, v in groups.items():
        spot = v["spot"]
        result["groups"][g] = {
            "model": _rates(v["model"]),
            "real": _rates(v["real"]),
            "spot_n": len(spot),
            "spot_accuracy": sum(spot) / len(spot) if spot else float("nan"),
        }
    return result


def render_results(result: dict, pass_threshold: float = 0.6) -> str:
    groups = result["groups"]
    if not groups:
        return ("# Blind eval — results\n\n_No answers yet: fill in the sheet "
                "(yes / no / maybe and A / B), then score again._\n")
    order = ["overall"] + sorted(g for g in groups if g != "overall")
    out = [
        "# Blind eval — results",
        "",
        "| slice | n | model 'yes' | model 'maybe' | real 'yes' | spotted the real one |",
        "|-------|--:|------------:|--------------:|-----------:|---------------------:|",
    ]
    for g in order:
        s = groups[g]
        out.append(
            f"| {g} | {s['model']['n']} | {s['model']['yes']:.0%} | "
            f"{s['model']['maybe']:.0%} | {s['real']['yes']:.0%} | "
            f"{s['spot_accuracy']:.0%} ({s['spot_n']}) |"
        )
    if "overall" in groups:
        model_yes = groups["overall"]["model"]["yes"]
        verdict = "PASS" if model_yes >= pass_threshold else "FAIL"
        out += [
            "",
            f"**PRD criterion #4 (model 'yes' ≥ {pass_threshold:.0%}): {verdict}**",
        ]
    out += [
        "",
        "_'real yes' is the ceiling: how often my actual replies pass the same test._",
        "_'spotted the real one': 50% means real and model replies are "
        "indistinguishable. Caveat: the annotator lived these conversations and may "
        "recognise their own messages, so this overstates how distinguishable they are._",
    ]
    if result["unanswered"]:
        out += ["", f"_{result['unanswered']} item(s) left blank and excluded._"]
    return "\n".join(out) + "\n"
