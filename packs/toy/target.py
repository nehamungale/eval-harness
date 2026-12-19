"""Adapter for toy-agent-eval.

The host publishes:
  toy_agent.load_cases()
  toy_agent.run_case(case, provider=...)
  toy_agent.describe()

It does not ship a grader. This pack grades result["answer"] against case["expected"]
and treats relation=preserve as a hold pair.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

HOST = Path(os.environ.get("TOY_AGENT_PATH") or "/agent/repos/toy-agent-eval")


def _ensure_host() -> Path:
    path = Path(os.environ.get("TOY_AGENT_PATH") or HOST)
    if not (path / "toy_agent").exists():
        fixture = Path(__file__).resolve().parents[2] / "examples" / "toy-agent"
        if (fixture / "toyagent").exists() and not (path / "toy_agent").exists():
            path = fixture
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def _provider_spec(agent) -> str:
    spec = getattr(agent, "spec", None) or getattr(agent, "name", "scripted:oracle")
    spec = str(spec).replace("/", ":")
    if spec.endswith(":bait") or spec.endswith(":partial"):
        return "scripted:flawed"
    return spec


def make_agent(spec: str):
    return SimpleNamespace(spec=spec, name=spec.replace(":", "/"))


def load_cases() -> list[dict]:
    path = _ensure_host()
    if (path / "toy_agent").exists():
        from toy_agent import load_cases as host_load
        rows = []
        for case in host_load():
            row = dict(case)
            row["question"] = case.get("ticket") or case.get("question")
            row["gen"] = case.get("gen") or case.get("pair")
            row["matter"] = case.get("matter") or case.get("pair")
            rows.append(row)
        return rows
    from toyagent.eval_api import load_cases as fixture_load
    return fixture_load()


def load_plan(arm: str) -> dict:
    return {
        "plan_id": arm or "direct",
        "nodes": [
            {"id": "classify", "deps": [], "action": "llm", "retries": 0},
            {"id": "retrieve", "deps": ["classify"], "action": "code", "retries": 0},
            {"id": "answer", "deps": ["retrieve"], "action": "llm", "retries": 0},
            {"id": "check", "deps": ["answer"], "action": "code", "retries": 0},
        ],
    }


def prompt_parts(item: dict, include_reasoning: bool = True) -> dict:
    ticket = item.get("ticket") or item.get("question") or ""
    return {"system": "triage", "prefix": "", "user": ticket}


def run_case(case: dict, *, agent, plan: dict, settings: dict) -> dict:
    path = _ensure_host()
    spec = _provider_spec(agent)
    if (path / "toy_agent").exists():
        from toy_agent import run_case as host_run
        result = host_run(case, provider=spec)
        output = {"answer": result.get("answer"), "trace": result.get("trace")}
        return {"output": output, "usage": {"in": 0, "out": 0}, "extra": {"trace": result.get("trace"), "plan": plan.get("plan_id")}}
    from toyagent.eval_api import run_case as fixture_run
    return fixture_run(case, agent=agent, plan=plan, settings=settings)


def grade(case: dict, output: dict, extra: dict | None = None) -> dict:
    path = _ensure_host()
    if not (path / "toy_agent").exists():
        from toyagent.eval_api import grade as fixture_grade
        return fixture_grade(case, output, extra)
    got = None if not output else output.get("answer")
    expected = case.get("expected")
    correct = got == expected
    return {"answer": got, "expected": expected, "correct": correct}
