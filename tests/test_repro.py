import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from eval_lab.binding import Binding
from eval_lab.check import CheckFailed, check, previous_score
from eval_lab.compare import compare
from eval_lab.config import load_config
from eval_lab.hosts import find_toy_agent
from eval_lab.log import read_jsonl
from eval_lab.run import run_arm
from eval_lab.select import run_selection
from packs.toy import target as toy_target


FIXTURE = Path("examples/toy-agent")


def _copy_host(tmp_path: Path) -> tuple[Path, Path]:
    real = find_toy_agent()
    dest = tmp_path / "toy-host"
    if real is not None:
        shutil.copytree(real, dest, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv"))
    else:
        shutil.copytree(FIXTURE, dest)
    return dest, dest / "data" / "cases.json"


def _copy_fixture(tmp_path: Path) -> tuple[Path, Path]:
    dest = tmp_path / "toy-fixture"
    shutil.copytree(FIXTURE, dest)
    return dest, dest / "data" / "cases.json"


def _cfg_for_host(tmp_path, monkeypatch, host: Path):
    toy_target._RESOLVED = None
    toy_target._CFG_HOST = None
    if (host / "toy_agent").exists():
        monkeypatch.setenv("TOY_AGENT_PATH", str(host))
    else:
        monkeypatch.delenv("TOY_AGENT_PATH", raising=False)
        toy_target.FIXTURE = host
    cfg = load_config("packs/toy/lab.yaml")
    cfg.host_path = host
    cfg.workdir = tmp_path / "lab"
    return cfg


def test_cache_invalidates_when_gold_labels_change(tmp_path, monkeypatch):
    host, _cases_path = _copy_fixture(tmp_path)
    cfg = _cfg_for_host(tmp_path, monkeypatch, host)
    binding = Binding(cfg)
    cases = binding.load_cases()
    first = run_arm(cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=cases, use_inspect=False)
    assert first["accuracy"] == 1.0
    changed = [dict(c) for c in cases]
    changed[0]["expected"] = "CHANGED"
    second = run_arm(cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=changed, use_inspect=False)
    by_id = {row["item"]: row for row in second["results"]}
    # A stale cache would keep the old gold label on the graded row.
    assert by_id[changed[0]["id"]]["expected"] == "CHANGED"
    assert second["dataset_hash"] != first["dataset_hash"]


def test_run_ids_are_unique_within_a_second(tmp_path, monkeypatch):
    host, _ = _copy_host(tmp_path)
    cfg = _cfg_for_host(tmp_path, monkeypatch, host)
    binding = Binding(cfg)
    cases = binding.load_cases()[:2]
    ids = [
        run_arm(cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=cases, use_inspect=False)["run_id"]
        for _ in range(3)
    ]
    assert len(set(ids)) == 3
    summaries = list(cfg.runs_dir.glob("*.summary.json"))
    assert len(summaries) == 3


def test_cold_run_does_not_log_cache_hit(tmp_path, monkeypatch):
    host, _ = _copy_host(tmp_path)
    cfg = _cfg_for_host(tmp_path, monkeypatch, host)
    binding = Binding(cfg)
    cases = binding.load_cases()
    summary = run_arm(cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=cases, use_inspect=True)
    events = read_jsonl(cfg.runs_dir / f"{summary['run_id']}.jsonl")
    assert not any(e.get("type") == "cache_hit" for e in events)
    warm = run_arm(cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=cases, use_inspect=True)
    warm_events = read_jsonl(cfg.runs_dir / f"{warm['run_id']}.jsonl")
    assert any(e.get("type") == "cache_hit" for e in warm_events)


def test_toy_adapter_honours_lab_yaml_host_path(tmp_path, monkeypatch):
    real = find_toy_agent()
    if real is None:
        pytest.skip("toy-agent-eval checkout missing")
    alt = tmp_path / "toy_alt"
    shutil.copytree(real, alt, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    monkeypatch.delenv("TOY_AGENT_PATH", raising=False)
    toy_target._RESOLVED = None
    cfg = load_config("packs/toy/lab.yaml")
    cfg.host_path = alt
    cfg.workdir = tmp_path / "lab"
    binding = Binding(cfg)
    cases = binding.load_cases()
    assert len(cases) == 16
    summary = run_arm(cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=cases[:2], use_inspect=False)
    assert summary["host"] == str(alt.resolve())
    assert summary["host_kind"] == "host"
    start = read_jsonl(cfg.runs_dir / f"{summary['run_id']}.jsonl")[0]
    assert start["host"] == str(alt.resolve())


def test_previous_check_score_is_read(tmp_path):
    cfg = load_config("packs/toy/lab.yaml")
    cfg.workdir = tmp_path
    tmp_path.mkdir(exist_ok=True)
    hist = tmp_path / "check_history.jsonl"
    hist.write_text(json.dumps({"metric": "pair_consistency", "score": 0.95, "pinned": {"agent": "a", "arm": "direct"}}) + "\n")
    assert previous_score(cfg, "pair_consistency", {"agent": "a", "arm": "direct"}) == 0.95


def test_check_fails_when_score_drops(tmp_path, monkeypatch):
    host, _cases_path = _copy_fixture(tmp_path)
    cfg = _cfg_for_host(tmp_path, monkeypatch, host)
    cfg.check = {"metric": "pair_consistency", "threshold": 0.9, "max_drop": 0.0}
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    cfg.pinned_path.write_text("agent: scripted:oracle\narm: direct\nseed: 0\npair_consistency: 1.0\n")
    first = check(cfg)
    assert first["ok"] is True
    assert first["previous"] is None

    def low_score(*args, **kwargs):
        summary = run_arm(*args, **kwargs)
        summary["results"] = [{**r, "correct": False, "answer": "wrong"} for r in summary["results"]]
        return summary

    monkeypatch.setattr("eval_lab.check.run_arm", low_score)
    with pytest.raises(CheckFailed):
        check(cfg)
    last = json.loads((cfg.workdir / "last_check.json").read_text())
    assert last["previous"] == first["score"]
    assert last["ok"] is False


def test_check_fails_after_real_host_gold_change(tmp_path, monkeypatch):
    real = find_toy_agent()
    if real is None:
        pytest.skip("toy-agent-eval checkout missing")
    host = tmp_path / "toy-host"
    shutil.copytree(real, host, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv"))
    cfg = _cfg_for_host(tmp_path, monkeypatch, host)
    record = compare(cfg, offline=True)
    assert record["pick"]["agent"]
    first = check(cfg)
    assert first["ok"] is True
    cases_path = host / "data" / "cases.json"
    data = json.loads(cases_path.read_text())
    for case in data:
        case["expected"] = {"queue": "bug", "priority": "low", "action": "wait"}
    cases_path.write_text(json.dumps(data))
    env = os.environ.copy()
    env["TOY_AGENT_PATH"] = str(host)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, "-c",
         "from pathlib import Path\n"
         "from eval_lab.config import load_config\n"
         "from eval_lab.check import check, CheckFailed\n"
         f"cfg = load_config('packs/toy/lab.yaml')\n"
         f"cfg.host_path = Path({str(host)!r})\n"
         f"cfg.workdir = Path({str(cfg.workdir)!r})\n"
         "try:\n"
         "    check(cfg)\n"
         "except CheckFailed:\n"
         "    raise SystemExit(1)\n"],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    last = json.loads((cfg.workdir / "last_check.json").read_text())
    assert last["previous"] == first["score"]
    assert last["ok"] is False


def test_selection_log_is_independent_of_candidate_order():
    def fake_run(agent, arm, settings):
        score = {"scripted:oracle": 1.0, "scripted:partial": 0.5, "scripted:bait": 0.0, "scripted:D": 0.8, "scripted:E": 0.8}[agent]
        pairs = [{"pair": f"p{i}", "consistent": score >= 1.0 or (score >= 0.8 and i < 4) or (score >= 0.5 and i < 2)} for i in range(4)]
        if agent == "scripted:bait":
            pairs = [{"pair": f"p{i}", "consistent": False} for i in range(4)]
        return {
            "agent": agent,
            "arm": arm,
            "pair_consistency": score,
            "accuracy": score,
            "pairs": pairs,
            "tokens_in": 0,
            "tokens_out": 0,
            "results": [],
            "by_gen": {},
        }

    rule = {"metric": "pair_consistency", "pair_margin": 1, "plan_arms": ["direct"], "framing_screen": 0.0, "max_repeats": 2,
            "stage0": {"oracle_min": 0.99, "bait_max": 0.3}}
    a = [{"id": "scripted:D", "price": 0.0}, {"id": "scripted:E", "price": 0.0}, {"id": "scripted:oracle", "price": 1.0}]
    b = list(reversed(a))
    left = run_selection(candidates=a, rule=rule, run_fn=fake_run, offline=True)
    right = run_selection(candidates=b, rule=rule, run_fn=fake_run, offline=True)
    assert left["pick"]["agent"] == right["pick"]["agent"]
    assert [r["agent"] for r in left["stage1"]] == [r["agent"] for r in right["stage1"]]
    assert left["head_to_head"] == right["head_to_head"]
    keep_left = [(d.get("agent"), d.get("decision"), (d.get("evidence") or {}).get("a")) for d in left["decisions"] if d.get("decision") in {"keep", "drop"}]
    keep_right = [(d.get("agent"), d.get("decision"), (d.get("evidence") or {}).get("a")) for d in right["decisions"] if d.get("decision") in {"keep", "drop"}]
    assert keep_left == keep_right


def test_unknown_toy_scripted_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown scripted mode"):
        toy_target.make_agent("scripted:not-a-mode")


def test_relative_workdir_uses_repo_root():
    cfg = load_config("packs/toy/lab.yaml")
    assert cfg.workdir.name == "toy"
    assert cfg.workdir.parent.name == ".lab"


def test_run_records_provenance(tmp_path, monkeypatch):
    host, _ = _copy_host(tmp_path)
    cfg = _cfg_for_host(tmp_path, monkeypatch, host)
    binding = Binding(cfg)
    cases = binding.load_cases()[:2]
    summary = run_arm(cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=cases, use_inspect=False)
    assert summary["config_hash"]
    assert summary["dataset_hash"]
    assert summary["git"]["harness"]["commit"]
    assert summary["host"]


@pytest.mark.parametrize("use_cache", [True, False])
def test_each_case_runs_once(tmp_path, monkeypatch, use_cache):
    host, _ = _copy_fixture(tmp_path)
    cfg = _cfg_for_host(tmp_path, monkeypatch, host)
    binding = Binding(cfg)
    cases = binding.load_cases()[:4]
    calls = []
    real_run_case = binding.run_case

    def counting(case, **kwargs):
        calls.append(case["id"])
        return real_run_case(case, **kwargs)

    monkeypatch.setattr(binding, "run_case", counting)
    summary = run_arm(cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=cases, use_cache=use_cache)
    assert sorted(calls) == sorted(c["id"] for c in cases)
    assert summary["accuracy"] == 1.0
