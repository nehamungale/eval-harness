from eval_lab.stats import clustered_paired_test, clustered_wilson, interval_verdict, wilson_interval


def test_wilson_interval_for_perfect_and_half():
    perfect = wilson_interval(10, 10)
    assert perfect["low"] > 0.7
    assert perfect["high"] >= 0.999
    half = wilson_interval(5, 10)
    assert half["low"] < 0.5 < half["high"]


def test_clustered_wilson_widens_when_matters_agree():
    clustered = [(True, "m1")] * 4 + [(False, "m2")] * 4
    mixed = [(True, f"m{i}") for i in range(4)] + [(False, f"n{i}") for i in range(4)]
    wide = clustered_wilson(clustered)
    narrow = clustered_wilson(mixed)
    assert wide["deff"] >= narrow["deff"]
    assert (wide["high"] - wide["low"]) >= (narrow["high"] - narrow["low"]) - 1e-9


def test_clustered_paired_test_uses_matter_votes():
    rows = [
        {"pair": "p1", "matter": "m1", "a_win": True},
        {"pair": "p2", "matter": "m1", "a_win": True},
        {"pair": "p3", "matter": "m2", "a_win": True},
        {"pair": "p4", "matter": "m3", "a_win": True},
        {"pair": "p5", "matter": "m4", "a_win": True},
        {"pair": "p6", "matter": "m5", "a_win": True},
        {"pair": "p7", "matter": "m6", "a_win": True},
    ]
    result = clustered_paired_test(rows, alpha=0.05)
    assert result["clustered"] is True
    assert result["wins"] == 6
    assert result["significant"] is True


def test_interval_verdict_pass_fail_inconclusive():
    assert interval_verdict(0.95, {"low": 0.9, "high": 0.99}, 0.95, 0.9) == "PASS"
    assert interval_verdict(0.4, {"low": 0.2, "high": 0.55}, 0.95, 0.9) == "FAIL"
    assert interval_verdict(0.88, {"low": 0.7, "high": 0.96}, 0.95, 0.8) == "INCONCLUSIVE"
    assert interval_verdict(0.5, None, 1.0, 0.9) == "FAIL"
