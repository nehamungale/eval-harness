import json

import pytest

from eval_lab.binding import Binding
from eval_lab.budget import Prices
from eval_lab.check import CheckFailed, check
from eval_lab.compare import compare
from eval_lab.config import load_config
from eval_lab.hosts import LEGAL_MISSING, find_legal_eval
from eval_lab.pipeline import PipelineAgent, grade_stages, make_spec, parse_spec, run_pipeline_selection, set_prices
from eval_lab.run import run_arm
from eval_lab.safety import slug

DEMO = "examples/support-pipeline/lab.yaml"
PRICES = Prices([{"id": "big", "price": 10}, {"id": "tiny", "price": 1}])
BEST_MIX = {"triage": "demo:small", "policy": "demo:large", "decide": "demo:medium"}


@pytest.fixture
def demo(tmp_path):
    cfg = load_config(DEMO)
    cfg.workdir = tmp_path / "lab"
    cfg.pin = None  # leave the committed pin alone
    return cfg


def _run(cfg, spec):
    binding = Binding(cfg)
    return run_arm(cfg, binding, agent_spec=spec, arm="direct", cases=binding.load_cases(), use_inspect=False)


def test_spec_round_trip_and_errors():
    models = {"a": "ollama:qwen3:8b", "*": "openai:x"}
    assert parse_spec(make_spec(models)) == models
    for bad in ("pipeline:", "pipeline:a", "pipeline:a=", "pipeline:a=x,a=y"):
        with pytest.raises(ValueError):
            parse_spec(bad)


def test_agent_rejects_a_misspelt_or_missing_stage(demo):
    binding = Binding(demo)
    with pytest.raises(ValueError, match="tirage"):
        binding.make_agent("pipeline:*=demo:large,tirage=demo:small")
    with pytest.raises(ValueError, match="decide"):
        binding.make_agent("pipeline:triage=demo:large,policy=demo:large")


def test_agent_routes_each_stage_and_counts_its_tokens():
    class Fake:
        def __init__(self, spec):
            self.spec = spec

        def complete(self, system, user, item, stage):
            return self.spec, {"in": 10, "out": 1}

    agent = PipelineAgent("pipeline:a=m1,*=m2", Fake)
    assert [agent.complete("", "", {}, s)[0] for s in ("a", "b", "a")] == ["m1", "m2", "m1"]
    assert agent.stage_usage == {"a": {"in": 20, "out": 2}, "b": {"in": 10, "out": 1}}
    assert agent.usage == {"in": 30, "out": 3}


def test_long_pipeline_specs_make_short_distinct_names():
    a, b = ("pipeline:" + ",".join(f"stage{i}=anthropic:claude-opus-5-5" for i in range(9)) + end for end in "xy")
    assert len(slug(a)) <= 80 and slug(a) != slug(b)


def test_grade_stages():
    case = {"expected_steps": {"a": {"x": 1}, "b": {"y": 2}}}
    result = {"stages": {"a": {"x": 1, "note": "extra"}, "b": {"y": 3}, "ungraded": {}}}
    assert grade_stages(case, result) == {"a": True, "b": False}
    assert grade_stages(case, result, lambda c, stage, o: None if stage == "a" else True) == {"b": True, "ungraded": True}
    assert grade_stages(case, {"stage_ok": {"z": True}}) == {"z": True}


def test_blame_goes_to_the_stage_where_the_error_started(demo):
    summary = _run(demo, "pipeline:triage=demo:small,policy=demo:medium,decide=demo:large")
    # The large model decides correctly from what it is given, but is given four wrong policies.
    assert summary["by_stage"] == {"triage": 1.0, "policy": 0.75, "decide": 0.75}
    assert summary["first_fault"] == {"policy": 4}
    assert summary["stage_usage"]["policy"] == {"in": 16 * 900, "out": 16 * 20}


def test_compare_finds_and_pins_the_cheapest_mix_that_holds_up(demo):
    record = compare(demo)
    assert record["pick"]["models"] == BEST_MIX
    assert record["pick"]["pair_consistency"] == record["best_single_model"]["pair_consistency"] == 1.0
    assert record["pick"]["cost_per_1000"] < record["best_single_model"]["cost_per_1000"]
    assert record["confirm"]["held_up"] is True
    assert record["runs"] < record["runs_if_every_mix"]
    assert "results" not in json.dumps(json.loads((demo.workdir / "pipeline.json").read_text()))
    assert check(demo)["ok"] is True


def test_check_names_the_stage_that_dropped(demo, monkeypatch):
    compare(demo)
    bad = _run(demo, make_spec({**BEST_MIX, "policy": "demo:small"}))
    monkeypatch.setattr("eval_lab.check.run_arm", lambda *a, **k: bad)
    with pytest.raises(CheckFailed, match="policy 100% to 75%"):
        check(demo)


def _summary(agent, right, n=8):
    pairs = [{"pair": str(i), "consistent": i < right} for i in range(n)]
    return {"agent": agent, "arm": "direct", "pairs": pairs, "pair_consistency": right / n, "n_items": n,
            "tokens_in": 10, "tokens_out": 0, "stage_usage": {"a": {"in": 5, "out": 0}, "b": {"in": 5, "out": 0}}}


def _select(score, **kwargs):
    def run_fn(agent, settings):
        models = parse_spec(agent)
        fixed = {"scripted:oracle": 8, "scripted:bait": 0}.get(models["a"]) if models["a"] == models["b"] else None
        return _summary(agent, score(models, settings) if fixed is None else fixed)

    return run_pipeline_selection(
        cfg_pipeline={"stages": ["a", "b"]}, candidates=[{"id": "big", "price": 10}, {"id": "tiny", "price": 1}],
        rule={"pair_margin": 1}, run_fn=run_fn, perfect_stages=["a", "b"], prices=PRICES, **kwargs)


def test_mix_that_fails_its_second_run_falls_back_to_one_model():
    def score(models, settings):
        if models == {"a": "tiny", "b": "tiny"}:
            return 2
        lucky = models == {"a": "tiny", "b": "big"} and settings.get("repeat") != "confirm"
        return 8 if lucky or models == {"a": "big", "b": "big"} else 2

    record = _select(score)
    assert record["confirm"]["held_up"] is False
    assert record["pick"]["models"] == {"a": "big", "b": "big"}


def test_perfect_stage_shows_what_limits_the_pick():
    record = _select(lambda models, settings: 7 if models["a"] == "scripted:oracle" else 4)
    assert record["ceiling"] == [{"stage": "a", "pair_consistency": 7 / 8, "gain": 3 / 8}]


def test_failed_harness_check_stops_before_any_candidate_runs():
    seen = []

    def run_fn(agent, settings):
        seen.append(agent)
        return _summary(agent, 3)

    with pytest.raises(ValueError, match="harness check failed"):
        run_pipeline_selection(cfg_pipeline={"stages": ["a", "b"]}, candidates=[{"id": "big"}], rule={},
                               run_fn=run_fn, perfect_stages=[], prices=PRICES)
    assert len(seen) == 2


def test_list_price_is_used_for_all_when_a_paid_run_has_no_tokens():
    rows = [_summary("pipeline:a=big,b=tiny", 8), {**_summary("pipeline:a=tiny,b=tiny", 8), "stage_usage": {}}]
    set_prices(rows, PRICES)
    assert [r["price"] for r in rows] == [5.5, 1.0]


def test_legal_plan_steps_work_as_stages(tmp_path, monkeypatch):
    legal = find_legal_eval()
    if legal is None:
        pytest.skip(LEGAL_MISSING)
    monkeypatch.setenv("LEGAL_EVAL_PATH", str(legal))
    cfg = load_config("packs/legal/pipeline.yaml")
    cfg.workdir = tmp_path / "lab"
    binding = Binding(cfg)
    cases = [c for c in binding.load_cases() if c["id"].startswith("M01-")]
    summary = run_arm(cfg, binding, agent_spec="pipeline:*=scripted:oracle,law=scripted:bait", arm="fixed_plan",
                      cases=cases, use_inspect=False)
    assert summary["by_stage"]["frame"] == 1.0
    assert summary["by_stage"]["law"] < 1.0
    assert set(summary["first_fault"]) == {"law"}
    good = run_arm(cfg, binding, agent_spec="pipeline:*=scripted:oracle", arm="fixed_plan", cases=cases, use_inspect=False)
    assert good["pair_consistency"] == 1.0 and set(good["by_stage"].values()) == {1.0}
