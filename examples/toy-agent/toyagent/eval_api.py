"""Assumed host protocol for toy-agent-eval.

The harness calls these functions. The parallel toy repo is expected to expose
the same names, either in toyagent.eval_api or as listed in lab.yaml.

Each case:
  id, pair, variant, gen, group/matter, question, expected, bait, edit,
  inputs (dict), expect_relation (flip|hold)

run_case returns {"output": {"answer": ...}, "usage": {"in": n, "out": n}, "extra": {}}
grade returns {"answer", "expected", "correct"}
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "data" / "cases.json"


def load_cases() -> list[dict]:
    return json.loads(CASES.read_text())


def _oracle(case: dict):
    # Keep the canned oracle answer independent of later gold-label edits so
    # cache and check tests can mutate expected without the agent following it.
    return case.get("oracle", case["expected"])


def _bait(case: dict):
    return case.get("bait", case["expected"])


def run_case(case: dict, *, agent, plan: dict, settings: dict) -> dict:
    spec = getattr(agent, "name", "") or getattr(agent, "spec", "")
    mode = "oracle"
    if "bait" in spec:
        mode = "bait"
    elif "partial" in spec:
        mode = "partial"
    # Live agents: ask the provider. Scripted agents ignore the prompt body.
    system = "You are a tiny shop assistant. Reply with JSON only."
    user = f"{case.get('matter_prefix', '')}\nQUESTION: {case['question']}\nReturn {{\"answer\": <answer>}}."
    if hasattr(agent, "complete") and not spec.startswith("scripted"):
        raw, usage = agent.complete(system, user, case, "answer")
        try:
            output = json.loads(raw) if raw.strip().startswith("{") else {"answer": raw.strip()}
        except ValueError:
            output = {"answer": None}
        return {"output": output, "usage": usage, "extra": {"plan": plan.get("plan_id")}}
    if mode == "bait":
        answer = _bait(case)
    elif mode == "partial" and case.get("variant") == "b":
        answer = _bait(case)
    else:
        answer = _oracle(case)
    output = {"answer": answer}
    if settings.get("include_reasoning", True):
        output["reasoning"] = f"scripted {mode}"
    return {"output": output, "usage": {"in": 0, "out": 0}, "extra": {"plan": plan.get("plan_id")}}


def grade(case: dict, output: dict, extra: dict | None = None) -> dict:
    got = None if not output else output.get("answer")
    expected = case.get("expected")
    correct = got is not None and str(got).strip().lower() == str(expected).strip().lower()
    return {"answer": got, "expected": expected, "correct": correct}


def make_agent(spec: str):
    from eval_lab.providers import make_provider
    return make_provider(spec)


def load_plan(arm: str) -> dict:
    if arm == "steps":
        return {
            "plan_id": "steps",
            "nodes": [
                {"id": "read", "deps": [], "action": "llm", "retries": 0},
                {"id": "answer", "deps": ["read"], "action": "llm", "retries": 0},
            ],
        }
    return {"plan_id": "direct", "nodes": [{"id": "answer", "deps": [], "action": "llm", "retries": 0}]}


def prompt_parts(item: dict, include_reasoning: bool = True) -> dict:
    fmt = 'Return {"answer": <answer>, "reasoning": "<short>"}.' if include_reasoning else 'Return {"answer": <answer>}.'
    prefix = item.get("matter_prefix") or ""
    return {"system": "You are a tiny shop assistant.", "prefix": prefix, "user": f"{prefix}\n{item['question']}\n{fmt}"}
