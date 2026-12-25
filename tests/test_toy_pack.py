"""The toy adapter against a stub host, so it needs no toy-agent-eval checkout."""
import sys
from types import SimpleNamespace

from eval_lab.binding import Binding
from eval_lab.config import load_config
from eval_lab.run import run_arm
from packs.toy import target as toy_target


def test_malformed_reply_is_wrong_and_usage_is_reported(tmp_path, monkeypatch):
    host = tmp_path / "host"
    (host / "toy_agent").mkdir(parents=True)
    gold = {"queue": "billing"}

    def run_case(case, provider):
        bad = case["id"] == "b"
        return {"answer": None if bad else gold, "trace": [], "usage": {"in": 100, "out": 7},
                "error": "classify: no JSON object in model reply" if bad else None}

    stub = SimpleNamespace(
        load_cases=lambda: [
            {"id": i, "pair": "P", "variant": i, "relation": "preserve", "ticket": i, "expected": gold} for i in "ab"
        ],
        run_case=run_case,
    )
    monkeypatch.setitem(sys.modules, "toy_agent", stub)
    monkeypatch.setenv("TOY_AGENT_PATH", str(host))
    # Restored after the test, so later tests do not resolve to the stub.
    monkeypatch.setattr(toy_target, "_RESOLVED", None)
    monkeypatch.setattr(toy_target, "_CFG_HOST", None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    cfg = load_config("packs/toy/lab.yaml")
    cfg.workdir = tmp_path / "lab"
    binding = Binding(cfg)
    summary = run_arm(cfg, binding, agent_spec="openai:test", arm="direct", cases=binding.load_cases())
    rows = {r["item"]: r for r in summary["results"]}
    assert rows["a"]["correct"] and not rows["b"]["correct"]
    assert rows["b"]["error"].startswith("classify")
    assert summary["pair_consistency"] == 0.0
    assert (summary["tokens_in"], summary["tokens_out"]) == (200, 14)
