from eval_lab.select import adaptive_repeats, clearly_worse, paired_evidence, pick_winner


def _summary(agent, pairs, price=0):
    return {
        "agent": agent,
        "price": price,
        "pair_consistency": sum(pairs.values()) / len(pairs),
        "pairs": [{"pair": k, "consistent": v, "matter": k} for k, v in pairs.items()],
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
    pick = pick_winner([best, cheap, bad], {"metric": "pair_consistency", "significance_alpha": 0.05})
    assert pick["winner"]["agent"] == "cheap"
    worse, ev = clearly_worse(bad, best, 0.05)
    assert worse and ev["wins"] >= 3
    assert ev["p_value"] < 0.05
    assert ev["test"]["clustered"] is True


def test_adaptive_repeats_majority_vote():
    runs = {
        0: {"agent": "m", "results": [
            {"item": "a", "pair": "p", "answer": "yes", "correct": True, "expected": "yes", "matter": "m1"},
            {"item": "b", "pair": "p", "answer": "no", "correct": True, "expected": "no", "matter": "m1"},
        ], "tokens_in": 1, "tokens_out": 1},
        1: {"agent": "m", "results": [
            {"item": "a", "pair": "p", "answer": "yes", "correct": True, "expected": "yes", "matter": "m1"},
            {"item": "b", "pair": "p", "answer": "yes", "correct": False, "expected": "no", "matter": "m1"},
        ], "tokens_in": 1, "tokens_out": 1},
        2: {"agent": "m", "results": [
            {"item": "a", "pair": "p", "answer": "yes", "correct": True, "expected": "yes", "matter": "m1"},
            {"item": "b", "pair": "p", "answer": "no", "correct": True, "expected": "no", "matter": "m1"},
        ], "tokens_in": 1, "tokens_out": 1},
    }

    def run_once(rep):
        return dict(runs[rep])

    voted = adaptive_repeats(run_once, max_repeats=3)
    answers = {r["item"]: r["answer"] for r in voted["results"]}
    assert answers["b"] == "no"
    assert voted["majority_vote"] is True
    assert voted["pair_consistency"] == 1.0
    assert voted["repeats"] >= 2
