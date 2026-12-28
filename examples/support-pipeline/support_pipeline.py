"""A made-up support product with three features that feed each other.

    triage  -> which topic is this ticket about, and is it urgent?
    policy  -> does the company rule for that topic allow the request?
    decide  -> what do we do?

The functions at the bottom are the whole connector eval-harness needs. The demo
models are fakes with known weaknesses, so the example runs with no API keys.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

LIMITS = {"refund": 30, "delivery": 5}


# --- the product ---------------------------------------------------------

def ask(agent, case, stage: str, payload: dict, log=None) -> dict:
    prompt = f"You are the {stage} step. Reply with JSON."
    if log is None:
        return json.loads(agent.complete(prompt, json.dumps(payload), case, stage)[0])
    with log.step(case["id"], stage, agent.name_for(stage)) as step:  # the product's live path: see try_recorder.py
        text, step.usage = agent.complete(prompt, json.dumps(payload), case, stage)
        reply = json.loads(text)
        if stage == "decide":  # the last step gives the answer, so keep what is needed to replay the request
            step.case, step.output = {"input": case["input"]}, {"answer": reply["action"]}
        return reply


def handle_ticket(agent, case: dict, log=None) -> dict:
    ticket = case["input"]
    triage = ask(agent, case, "triage", {"ticket": ticket}, log)
    policy = ask(agent, case, "policy", {"ticket": ticket, "topic": triage["topic"]}, log)
    decide = ask(agent, case, "decide", {"topic": triage["topic"], "urgent": triage["urgent"], **policy}, log)
    return {"triage": triage, "policy": policy, "decide": decide}


# --- fake models ---------------------------------------------------------

class DemoModel:
    """large: always right. medium: ignores numeric limits. small: also ignores urgency when deciding."""

    TOKENS = {"triage": 200, "policy": 900, "decide": 400}

    def __init__(self, size: str):
        if size not in {"large", "medium", "small"}:
            raise ValueError(f"unknown demo model {size!r}")
        self.size = size

    def complete(self, system, user, item=None, stage="answer"):
        return json.dumps(getattr(self, stage)(json.loads(user))), {"in": self.TOKENS[stage], "out": 20}

    def triage(self, given):
        text = given["ticket"].lower()
        topic = "delivery" if "package" in text else "login" if "log in" in text else "refund"
        return {"topic": topic, "urgent": "today" in text}

    def policy(self, given):
        days = re.search(r"(\d+) days", given["ticket"])
        limit = LIMITS.get(given["topic"])
        within = not (days and limit) or int(days.group(1)) <= limit
        return {"within_limit": within if self.size == "large" else True}

    def decide(self, given):
        if given["topic"] == "login":
            urgent = given["urgent"] and self.size != "small"
            return {"action": "call_now" if urgent else "send_reset_link"}
        if given["topic"] == "refund":
            return {"action": "refund" if given["within_limit"] else "deny"}
        return {"action": "wait" if given["within_limit"] else "resend"}


# --- the connector -------------------------------------------------------

def load_cases() -> list[dict]:
    return json.loads((Path(__file__).parent / "cases.json").read_text())


def make_agent(spec: str):
    if spec.startswith("demo:"):
        return DemoModel(spec.removeprefix("demo:"))
    from eval_lab.providers import make_provider
    return make_provider(spec)


def run_case(case, *, agent, plan, settings) -> dict:
    stages = handle_ticket(agent, case)
    return {
        "output": {"answer": stages["decide"].get("action")},
        "stages": stages,
        "usage": getattr(agent, "usage", {}),
    }


def grade(case, output, extra=None) -> dict:
    got = output.get("answer")
    return {"answer": got, "expected": case["expected"], "correct": got == case["expected"]}
