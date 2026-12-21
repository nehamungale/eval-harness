import pytest

from eval_lab.binding import Binding
from eval_lab.check import check
from eval_lab.compare import compare
from eval_lab.config import load_config
from eval_lab.hosts import LEGAL_MISSING, find_legal_eval
from eval_lab.run import filter_cases, run_arm

LEGAL = find_legal_eval()


@pytest.fixture
def legal_cfg(tmp_path, monkeypatch):
    if LEGAL is None:
        pytest.skip(LEGAL_MISSING)
    monkeypatch.setenv("LEGAL_EVAL_PATH", str(LEGAL))
    cfg = load_config("packs/legal/lab.yaml")
    cfg.workdir = tmp_path / "lab"
    cfg.data["workdir"] = str(cfg.workdir)
    return cfg


@pytest.mark.skipif(LEGAL is None, reason=LEGAL_MISSING)
def test_scripted_oracle_and_bait_on_legal_eval(legal_cfg):
    binding = Binding(legal_cfg)
    cases = filter_cases(binding.load_cases(), "M01-*", None, "dev")
    assert len(cases) >= 2
    oracle = run_arm(legal_cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=cases)
    bait = run_arm(legal_cfg, binding, agent_spec="scripted:bait", arm="direct", cases=cases)
    assert oracle["pair_consistency"] == 1.0
    assert bait["pair_consistency"] < 0.5
    plan = run_arm(legal_cfg, binding, agent_spec="scripted:oracle", arm="fixed_plan", cases=cases)
    assert plan["accuracy"] == 1.0
    assert plan["plan_hash"]
    assert plan["versions"]["inspect_ai"]
    assert plan["dataset_hash"]
    assert plan["config_hash"]
    assert "git" in plan


@pytest.mark.skipif(LEGAL is None, reason=LEGAL_MISSING)
def test_compare_and_check_offline(legal_cfg):
    record = compare(legal_cfg, offline=True, items="M01-*")
    assert record["pick"]["agent"] == "scripted:oracle"
    assert legal_cfg.pinned_path.exists()
    result = check(legal_cfg, items="M01-*")
    assert result["ok"] is True
    assert result["score"] >= 0.9
    again = check(legal_cfg, items="M01-*")
    assert again["previous"] == result["score"]


@pytest.mark.skipif(LEGAL is None, reason=LEGAL_MISSING)
def test_unknown_legal_scripted_mode_is_rejected(legal_cfg):
    binding = Binding(legal_cfg)
    with pytest.raises(ValueError, match="unknown scripted mode"):
        binding.make_agent("scripted:flawed")
