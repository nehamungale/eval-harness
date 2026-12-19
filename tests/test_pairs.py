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
