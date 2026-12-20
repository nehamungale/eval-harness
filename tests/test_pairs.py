from eval_lab.pairs import expected_relation, pair_consistency, pair_success


def test_flip_and_hold_relations():
    flip = [{"id": "a", "pair": "p", "expected": "yes"}, {"id": "b", "pair": "p", "expected": "no"}]
    hold = [{"id": "a", "pair": "q", "expected": "blue"}, {"id": "b", "pair": "q", "expected": "blue"}]
    assert expected_relation(flip) == "flip"
    assert expected_relation(hold) == "hold"


def test_pair_consistency_requires_both_right_and_relation():
    items = [
        {"id": "a", "pair": "p", "expected": "yes"},
        {"id": "b", "pair": "p", "expected": "no"},
    ]
    both = [{"item": "a", "correct": True, "answer": "yes"}, {"item": "b", "correct": True, "answer": "no"}]
    half = [{"item": "a", "correct": True, "answer": "yes"}, {"item": "b", "correct": False, "answer": "yes"}]
    assert pair_consistency(items, both) == 1.0
    assert pair_consistency(items, half) == 0.0
    assert pair_success(items, {r["item"]: r for r in both})["consistent"] is True
    half_row = pair_success(items, {r["item"]: r for r in half})
    assert half_row["both_correct"] is False
    assert half_row["relation_ok"] is False


def test_pair_report_separates_relation_and_hold():
    from eval_lab.pairs import pair_report
    items = [
        {"id": "a", "pair": "flip", "expected": "yes", "matter": "m1"},
        {"id": "b", "pair": "flip", "expected": "no", "matter": "m1"},
        {"id": "c", "pair": "hold", "expected": "blue", "matter": "m2", "relation": "hold"},
        {"id": "d", "pair": "hold", "expected": "blue", "matter": "m2", "relation": "hold"},
    ]
    results = [
        {"item": "a", "correct": True, "answer": "yes"},
        {"item": "b", "correct": False, "answer": "yes"},
        {"item": "c", "correct": True, "answer": "blue"},
        {"item": "d", "correct": True, "answer": "blue"},
    ]
    report = pair_report(items, results)
    assert report["both_correct"] == 0.5
    assert report["relation_consistent"] == 0.5
    assert report["hold_pass"] == 1.0
    assert report["pair_consistency"] == 0.5
    assert report["pair_consistency_ci"]["low"] is not None
