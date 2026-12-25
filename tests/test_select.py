import pytest

from eval_lab.select import adaptive_repeats, clearly_worse, paired_evidence, pick_winner, run_selection


def _summary(agent, pairs, price=0):
    return {
        "agent": agent,
        "price": price,
        "pair_consistency": sum(pairs.values()) / len(pairs),
        "pairs": [{"pair": k, "consistent": v} for k, v in pairs.items()],
        "arm": "direct",
    }


def test_paired_evidence_counts_only_differing_pairs():
    a = _summary("a", {"p1": True, "p2": True, "p3": False})
    b = _summary("b", {"p1": True, "p2": False, "p3": False})
    ev = paired_evidence(a, b)
    assert ev["wins"] == 1 and ev["losses"] == 0 and ev["ties"] == 2
    assert ev["outcome"] == "win"


def test_tied_is_valid():
    a = _summary("a", {"p1": True, "p2": False})
    b = _summary("b", {"p1": False, "p2": True})
    ev = paired_evidence(a, b)
    assert ev["outcome"] == "tied"
    assert ev["decided"] is False


def test_pick_cheapest_not_clearly_worse():
    best = _summary("top", {f"p{i}": True for i in range(6)}, price=4)
    cheap = _summary("cheap", {f"p{i}": True for i in range(6)}, price=0.1)
    bad = _summary("bad", {f"p{i}": False for i in range(6)}, price=0.1)
    pick = pick_winner([best, cheap, bad], {"metric": "pair_consistency", "pair_margin": 2})
    assert pick["winner"]["agent"] == "cheap"
    worse, ev = clearly_worse(bad, best, 2)
    assert worse and ev["wins"] >= 3


def _repeat(answers, tokens=10):
    """One run over a flip pair where item i-a should be X and i-b should be Y."""
    gold = {"i-a": {"q": "X"}, "i-b": {"q": "Y"}}
    results = [
        {"item": k, "pair": "i", "gen": "g", "answer": {"q": v}, "correct": {"q": v} == gold[k]}
        for k, v in zip(gold, answers)
    ]
    ok = all(r["correct"] for r in results)
    return {
        "agent": "m", "arm": "direct", "results": results, "accuracy": sum(r["correct"] for r in results) / 2,
        "pair_consistency": float(ok), "tokens_in": tokens, "tokens_out": 0,
        "pairs": [{"pair": "i", "relation": "flip", "consistent": ok, "edit": "e", "gen": "g"}],
    }


@pytest.mark.parametrize("runs, repeats, correct", [
    (["XY", "XY"], 2, True),
    (["XY", "XX", "XY"], 3, True),
    (["XX", "XY", "XX"], 3, False),
    # The last run is wrong on item a, but the majority is right on both.
    (["XY", "XX", "YY"], 3, True),
    (["YY", "XX", "XY", "XY"], 3, True),
])
def test_repeats_take_the_majority_answer(runs, repeats, correct):
    merged = adaptive_repeats(lambda i: _repeat(runs[i]), max_repeats=4)
    assert merged["repeats"] == repeats
    assert merged["pair_consistency"] == float(correct)
    assert merged["pairs"][0]["consistent"] is correct
    assert merged["pairs"][0]["edit"] == "e"
    assert merged["accuracy"] == (1.0 if correct else 0.5)


def test_repeat_tie_goes_to_the_first_answer():
    merged = adaptive_repeats(lambda i: _repeat(["XX", "XY"][i]), max_repeats=2)
    assert merged["pair_consistency"] == 0.0


def _select(scores, *, arms=("fixed_plan",), framing_screen=0.0, tokens=10):
    calls = []

    def run_fn(agent, arm, settings):
        calls.append((agent, arm))
        n = {"scripted:oracle": 6, "scripted:bait": 0}.get(agent, scores.get((agent, arm)))
        return {**_summary(agent, {f"p{i}": i < n for i in range(6)}), "arm": arm,
                "tokens_in": tokens, "tokens_out": 0, "results": []}

    rule = {"pair_margin": 2, "plan_arms": list(arms), "framing_screen": framing_screen}
    record = run_selection(candidates=[{"id": "m", "price": 1}], rule=rule, run_fn=run_fn)
    return record, calls


def test_direct_is_picked_when_it_beats_the_plan():
    record, _ = _select({("m", "direct"): 6, ("m", "fixed_plan"): 5})
    assert (record["pick"]["agent"], record["pick"]["arm"]) == ("m", "direct")
    assert record["pick"]["pair_consistency"] == 1.0


def test_plan_is_picked_when_it_beats_direct():
    record, _ = _select({("m", "direct"): 5, ("m", "fixed_plan"): 6})
    assert record["pick"]["arm"] == "fixed_plan"


def test_direct_wins_an_exact_tie_with_a_plan():
    record, _ = _select({("m", "direct"): 6, ("m", "fixed_plan"): 6})
    assert record["pick"]["arm"] == "direct"
    assert record["pick"]["tied"] == ["m / direct", "m / fixed_plan"]


def test_every_plan_arm_competes_not_only_the_last():
    record, _ = _select({("m", "direct"): 3, ("m", "p1"): 6, ("m", "p2"): 4}, arms=("p1", "p2"))
    assert record["pick"]["arm"] == "p1"


def test_failed_plan_screen_keeps_the_direct_result():
    record, _ = _select({("m", "direct"): 6, ("m", "fixed_plan"): 1}, framing_screen=0.5)
    assert record["pick"]["arm"] == "direct"
    assert record["stage2"] == []


def test_spend_counts_every_run():
    record, calls = _select({("m", "direct"): 6, ("m", "fixed_plan"): 6}, tokens=10)
    # Oracle, bait, two direct repeats, one plan run.
    assert len(calls) == 5
    assert record["spend"]["tokens"] == 50
    assert record["spend"]["if_ran_everything"] == 60
