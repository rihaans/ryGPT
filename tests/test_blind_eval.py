"""Tests for src/blind_eval.py — sheet building, parsing and scoring (synthetic data)."""
import re

from src.blind_eval import (
    has_answers,
    make_key,
    parse_sheet,
    render_results,
    render_sheet,
    score,
    select_items,
)


def _records(per_rel: int = 4) -> list[dict]:
    recs = []
    for rel in ("friend", "best_friend", "group"):
        for i in range(1, per_rel + 1):
            recs.append({
                "id": f"{rel}/{i}",
                "relationship": rel,
                "context": [{"speaker": "<person_1>", "text": f"ctx {rel} {i}"}],
                "target": f"REAL {rel} {i}",
                "tuned": f"MODEL {rel} {i}\nsecond bubble",
                "base": None,
            })
    return recs


def _fill(sheet: str, fills: dict[int, tuple[str, str, str]]) -> str:
    """Write answers into the sheet the way a person would in an editor."""
    parts = re.split(r"(?m)^(?=## \d+)", sheet)
    out = [parts[0]]
    for part in parts[1:]:
        n = int(re.match(r"## (\d+)", part).group(1))
        if n in fills:
            a, b, real = fills[n]
            part = (part.replace("A sounds like me: ", f"A sounds like me: {a}")
                        .replace("B sounds like me: ", f"B sounds like me: {b}")
                        .replace("Real one is: ", f"Real one is: {real}"))
        out.append(part)
    return "".join(out)


def test_select_items_balances_relationships_and_hides_slot():
    items = select_items(_records(per_rel=5), per_relationship=3, seed=1)
    assert len(items) == 9
    assert sorted({it["relationship"] for it in items}) == ["best_friend", "friend", "group"]
    assert all(sum(it["relationship"] == r for it in items) == 3
               for r in ("friend", "best_friend", "group"))
    for it in items:
        model, real = it[it["model_slot"]], it["B" if it["model_slot"] == "A" else "A"]
        assert model.startswith("MODEL") and real.startswith("REAL")
    # Both slots get used, so the model isn't always A.
    assert {it["model_slot"] for it in items} == {"A", "B"}


def test_select_items_is_deterministic():
    a = select_items(_records(), 2, seed=3)
    b = select_items(_records(), 2, seed=3)
    assert [(i["id"], i["model_slot"]) for i in a] == [(i["id"], i["model_slot"]) for i in b]


def test_sheet_has_no_key_and_shows_bubbles_separately():
    items = select_items(_records(), 2, seed=1)
    sheet = render_sheet(items)
    assert "model_slot" not in sheet and "MODEL" in sheet and "REAL" in sheet
    assert "> second bubble" in sheet
    assert not has_answers(sheet)
    assert parse_sheet(sheet)[1] == {"A": None, "B": None, "real": None}


def test_parse_accepts_short_and_formatted_answers():
    items = select_items(_records(), 1, seed=1)
    sheet = _fill(render_sheet(items), {1: ("Y", "`maybe`", "b"), 2: ("no", "m", "**A**")})
    got = parse_sheet(sheet)
    assert got[1] == {"A": "yes", "B": "maybe", "real": "B"}
    assert got[2] == {"A": "no", "B": "maybe", "real": "A"}
    assert got[3] == {"A": None, "B": None, "real": None}
    assert has_answers(sheet)


def test_parse_ignores_unrecognised_answers():
    items = select_items(_records(), 1, seed=1)
    got = parse_sheet(_fill(render_sheet(items), {1: ("sure", "no", "C")}))
    assert got[1] == {"A": None, "B": "no", "real": None}


def test_score_maps_slots_back_to_model_and_real():
    items = select_items(_records(), 2, seed=5)
    key = make_key(items, seed=5)
    # Annotator: real reply always "yes", model always "no", always spots the real one.
    fills = {}
    for it in items:
        real_slot = "B" if it["model_slot"] == "A" else "A"
        a = "yes" if real_slot == "A" else "no"
        b = "yes" if real_slot == "B" else "no"
        fills[it["n"]] = (a, b, real_slot)
    result = score(parse_sheet(_fill(render_sheet(items), fills)), key)
    overall = result["groups"]["overall"]
    assert overall["model"]["n"] == 6 and overall["model"]["no"] == 1.0
    assert overall["real"]["yes"] == 1.0
    assert overall["spot_accuracy"] == 1.0
    assert result["groups"]["best_friend"]["model"]["n"] == 2
    assert result["unanswered"] == 0


def test_score_counts_blank_items_as_unanswered():
    items = select_items(_records(), 2, seed=5)
    key = make_key(items, seed=5)
    result = score(parse_sheet(_fill(render_sheet(items), {1: ("yes", "yes", "A")})), key)
    assert result["unanswered"] == 5
    assert result["groups"]["overall"]["model"]["n"] == 1


def test_render_results_on_blank_sheet_says_no_answers():
    items = select_items(_records(), 1, seed=2)
    result = score(parse_sheet(render_sheet(items)), make_key(items, seed=2))
    assert result["unanswered"] == 3
    assert "No answers yet" in render_results(result)


def test_render_results_reports_pass_and_fail():
    items = select_items(_records(), 1, seed=2)
    key = make_key(items, seed=2)
    all_yes = {it["n"]: ("yes", "yes", "A") for it in items}
    all_no = {it["n"]: ("no", "no", "A") for it in items}
    sheet = render_sheet(items)
    assert "PASS" in render_results(score(parse_sheet(_fill(sheet, all_yes)), key))
    assert "FAIL" in render_results(score(parse_sheet(_fill(sheet, all_no)), key))
