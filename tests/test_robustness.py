import json
from pathlib import Path

import yaml

from eval_lab.binding import Binding
from eval_lab.check import CheckFailed, check
from eval_lab.compare import compare
from eval_lab.config import load_config
from eval_lab.confirm import confirm_pick
from eval_lab.hosts import find_toy_agent
from eval_lab.log import read_jsonl
from eval_lab.regressions import load_regressions
from eval_lab.run import run_arm
from packs.toy import target as toy_target


def _toy_cfg(tmp_path, monkeypatch):
    toy = find_toy_agent()
    if toy is not None:
        monkeypatch.setenv("TOY_AGENT_PATH", str(toy))
    else:
        monkeypatch.delenv("TOY_AGENT_PATH", raising=False)
    toy_target._RESOLVED = None
    toy_target._CFG_HOST = None
    cfg = load_config("packs/toy/lab.yaml")
    cfg.workdir = tmp_path / "toy"
    return cfg


def test_check_does_not_reuse_cache(tmp_path, monkeypatch):
    cfg = _toy_cfg(tmp_path, monkeypatch)
    compare(cfg, offline=True)
    first = check(cfg)
    events = read_jsonl(cfg.runs_dir / f"{first['run_id']}.jsonl")
    assert not any(e.get("type") == "cache_hit" for e in events)
    second = check(cfg)
    events = read_jsonl(cfg.runs_dir / f"{second['run_id']}.jsonl")
    assert not any(e.get("type") == "cache_hit" for e in events)
    assert second["previous"] == first["score"]
    assert second["baseline"] == first["baseline"]
    assert second["verdict"] == "PASS"


def test_repeats_are_fresh_and_summaries_have_intervals(tmp_path, monkeypatch):
    cfg = _toy_cfg(tmp_path, monkeypatch)
    binding = Binding(cfg)
    cases = binding.load_cases()
    warm = run_arm(cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=cases, use_inspect=False)
    assert warm["pair_consistency_ci"]["low"] is not None
    assert "both_correct" in warm and "relation_consistent" in warm
    record = compare(cfg, offline=True, use_cache=True)
    stage1 = (record.get("summaries") or {}).get("stage1") or []
    assert stage1
    for row in stage1:
        assert row.get("repeats", 0) >= 2
        run_id = row.get("run_id")
        if not run_id:
            continue
        events = read_jsonl(cfg.runs_dir / f"{run_id}.jsonl")
        assert not any(e.get("type") == "cache_hit" for e in events)
    assert record["stage1"][0].get("pair_consistency_ci")
    assert "cost_tokens" in record["stage1"][0]


def test_regressions_grow_from_failures(tmp_path, monkeypatch):
    cfg = _toy_cfg(tmp_path, monkeypatch)
    compare(cfg, offline=True)
    pinned = yaml.safe_load(cfg.pinned_path.read_text())
    pinned["agent"] = "scripted:bait"
    pinned["pair_consistency"] = 1.0
    cfg.pinned_path.write_text(yaml.safe_dump(pinned))
    try:
        check(cfg)
        raise AssertionError("bait pin should fail check")
    except CheckFailed:
        pass
    data = load_regressions(cfg)
    assert data["items"] or data["pairs"]
    assert any(row.get("failure_tag") for row in data["items"] + data["pairs"])


def test_planted_partial_and_bait_faults_are_caught(tmp_path, monkeypatch):
    cfg = _toy_cfg(tmp_path, monkeypatch)
    compare(cfg, offline=True)
    report = {}
    for fault in ("scripted:partial", "scripted:bait"):
        pinned = yaml.safe_load(cfg.pinned_path.read_text())
        pinned["agent"] = fault
        pinned["pair_consistency"] = 1.0
        pinned["by_gen"] = pinned.get("by_gen") or {}
        cfg.pinned_path.write_text(yaml.safe_dump(pinned))
        caught = False
        try:
            check(cfg)
        except CheckFailed:
            caught = True
        last = json.loads((cfg.workdir / "last_check.json").read_text())
        report[fault] = {"caught": caught, "verdict": last.get("verdict"), "score": last.get("score")}
    out = tmp_path / "planted_faults.json"
    out.write_text(json.dumps(report, indent=2))
    assert report["scripted:bait"]["caught"] is True
    # Partial fails the hold/flip pairs on the fixture and the real toy host.
    assert report["scripted:partial"]["caught"] is True


def test_confirm_skips_when_sets_are_missing(tmp_path, monkeypatch):
    cfg = _toy_cfg(tmp_path, monkeypatch)
    cfg.data["confirm"] = {
        "enabled": True,
        "sets": [{"name": "fresh-1", "split": "all", "qset": "fresh-1", "path": str(tmp_path / "missing-fresh")}],
    }
    binding = Binding(cfg)
    result = confirm_pick(cfg, binding, agent="scripted:oracle", arm="direct", seed=0)
    assert result["skipped"] == ["fresh-1"]
    assert result["sets"][0]["skipped"] is True


def test_framing_screen_zero_disables():
    from eval_lab.select import screen_framing
    keep, why = screen_framing({"pair_consistency": 0.0, "by_node": {"frame": 0.0}}, 0.0)
    assert keep is True
    assert "disabled" in why
    keep, why = screen_framing({"by_node": {"frame": 0.2}}, 0.5)
    assert keep is False
