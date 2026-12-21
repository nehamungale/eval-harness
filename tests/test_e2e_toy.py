from pathlib import Path

from eval_lab.binding import Binding
from eval_lab.compare import compare
from eval_lab.config import load_config
from eval_lab.hosts import find_toy_agent
from eval_lab.run import run_arm


def toy_cfg(tmp_path, monkeypatch):
    toy = find_toy_agent()
    if toy is not None:
        monkeypatch.setenv("TOY_AGENT_PATH", str(toy))
    else:
        monkeypatch.delenv("TOY_AGENT_PATH", raising=False)
    cfg = load_config("packs/toy/lab.yaml")
    cfg.workdir = tmp_path / "toy"
    return cfg


def test_toy_host_oracle(tmp_path, monkeypatch):
    cfg = toy_cfg(tmp_path, monkeypatch)
    binding = Binding(cfg)
    cases = binding.load_cases()
    assert len(cases) >= 6
    summary = run_arm(cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=cases)
    assert summary["pair_consistency"] == 1.0
    bait = run_arm(cfg, binding, agent_spec="scripted:bait", arm="direct", cases=cases)
    assert bait["pair_consistency"] < 1.0
    assert summary["host"]
    assert summary["host_kind"] in {"host", "fixture"}


def test_toy_compare_offline(tmp_path, monkeypatch):
    cfg = toy_cfg(tmp_path, monkeypatch)
    record = compare(cfg, offline=True)
    assert record["pick"]["agent"] == "scripted:oracle"
    assert Path(cfg.pinned_path).exists()
    fails = [e for e in record["decisions"] if e.get("decision") == "fail"]
    assert fails == []
    assert record["dataset_hash"]
    assert record["config_hash"]
