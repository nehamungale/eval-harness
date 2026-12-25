"""Adapter for toy-agent-eval.

The host publishes:
  toy_agent.load_cases()
  toy_agent.run_case(case, provider=...)
  toy_agent.describe()

It does not ship a grader. This pack grades result["answer"] against case["expected"]
and treats relation=preserve as a hold pair.

Host resolution order:
  1. TOY_AGENT_PATH if set
  2. lab.yaml host.path (via bind_config)
  3. sibling checkout ../toy-agent-eval
  4. bundled fixture examples/toy-agent, with a warning
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from types import SimpleNamespace

from eval_lab.safety import append_sys_path

_CFG_HOST: Path | None = None
_RESOLVED: tuple[Path, str] | None = None
FIXTURE = Path(__file__).resolve().parents[2] / "examples" / "toy-agent"
TOY_SCRIPTED = {"oracle", "bait", "partial", "flawed"}


def bind_config(cfg) -> None:
    global _CFG_HOST, _RESOLVED
    _CFG_HOST = Path(cfg.host_path) if getattr(cfg, "host_path", None) else None
    _RESOLVED = None


def _candidates() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("TOY_AGENT_PATH")
    if env:
        out.append(Path(env))
    if _CFG_HOST is not None:
        out.append(_CFG_HOST)
    out.append(Path(__file__).resolve().parents[2].parent / "toy-agent-eval")
    return out


def resolve_host() -> tuple[Path, str]:
    global _RESOLVED
    if _RESOLVED is not None:
        return _RESOLVED
    for path in _candidates():
        if (path / "toy_agent").exists():
            append_sys_path(path)
            _RESOLVED = (path.resolve(), "host")
            return _RESOLVED
        if (path / "toyagent").exists():
            append_sys_path(path)
            _RESOLVED = (path.resolve(), "fixture")
            return _RESOLVED
    if (FIXTURE / "toyagent").exists():
        warnings.warn(
            "toy-agent-eval checkout not found; using the bundled fixture at "
            f"{FIXTURE}. Set TOY_AGENT_PATH or lab.yaml host.path to the real host.",
            stacklevel=2,
        )
        append_sys_path(FIXTURE)
        _RESOLVED = (FIXTURE.resolve(), "fixture")
        return _RESOLVED
    raise FileNotFoundError("toy host not found and bundled fixture is missing")


def host_info() -> dict:
    path, kind = resolve_host()
    return {"path": str(path), "kind": kind}


def _ensure_host() -> Path:
    path, _kind = resolve_host()
    return path


def _provider_spec(agent) -> str:
    spec = getattr(agent, "spec", None) or getattr(agent, "name", "scripted:oracle")
    spec = str(spec).replace("/", ":")
    if spec.endswith(":bait") or spec.endswith(":partial"):
        return "scripted:flawed"
    return spec


def make_agent(spec: str):
    kind, _, mode = spec.partition(":")
    if kind == "scripted":
        mode = mode or "oracle"
        if mode not in TOY_SCRIPTED:
            raise ValueError(f"unknown scripted mode {mode!r}; use oracle, bait, partial, or flawed")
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
        # answer is None and error is set when the model's reply was malformed.
        extra = {"trace": result.get("trace"), "plan": plan.get("plan_id"), "error": result.get("error")}
        return {"output": output, "usage": result.get("usage") or {"in": 0, "out": 0}, "extra": extra}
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
    return {"answer": got, "expected": expected, "correct": correct, "error": (extra or {}).get("error")}
