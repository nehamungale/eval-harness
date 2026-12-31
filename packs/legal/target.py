"""Legal-eval host adapter. Calls legaleval's own runner, agents, contracts and grader."""
from __future__ import annotations

import json
import os
from pathlib import Path

from eval_lab.providers import make_provider, parse_json
from eval_lab.safety import append_sys_path, contained_path, validate_arm

HOST = Path(os.environ.get("LEGAL_EVAL_PATH") or "/agent/repos/legal-eval")
_CFG_HOST: Path | None = None
LEGAL_SCRIPTED = {"oracle", "bait", "partial"}

# For the lab page. legal-eval's runner logs its own steps, so the page shows them as they happen.
LIVE_EVENTS = True
_ONE_CALL = {"id": "direct", "name": "One call", "nodes": [
    {"id": "answer", "name": "Answer", "tip": "One call: documents and question in, answer out. No checks."}]}
_STEPS = {"id": "plan_prompt", "name": "Steps in prompt", "nodes": [
    {"id": "answer", "name": "Answer", "tip": "One call with the steps written into the prompt. Nothing checks that the model followed them."}]}
_PLAN = {"id": "fixed_plan", "name": "Fixed plan + checks", "nodes": [
    {"id": "frame", "name": "Frame", "tip": "Which law governs, and the dates that matter. Check: all present and real."},
    {"id": "roles", "name": "Roles", "tip": "Who holds which role. Check: the role exists and that company holds it."},
    {"id": "law", "name": "Law", "tip": "Statute versions and cases that apply. Check: in force on the date, not overruled, right forum."},
    {"id": "apply", "name": "Apply", "tip": "Facts relied on. Check: they exist and are established."},
    {"id": "draft", "name": "Draft", "tip": "The answer with its citations. Check: the format fits the question."},
    {"id": "check", "name": "Check", "tip": "Code re-checks every citation. One repair, then it stops."}]}
WORKFLOWS = [_ONE_CALL, _STEPS, _PLAN]


def bind_config(cfg) -> None:
    global _CFG_HOST
    _CFG_HOST = Path(cfg.host_path) if getattr(cfg, "host_path", None) else None


def _ensure_host() -> Path:
    candidates: list[Path] = []
    env = os.environ.get("LEGAL_EVAL_PATH")
    if env:
        candidates.append(Path(env))
    if _CFG_HOST is not None:
        candidates.append(_CFG_HOST)
    candidates.append(HOST)
    candidates.append(Path(__file__).resolve().parents[2].parent / "legal-eval")
    path = next((p for p in candidates if p.exists()), candidates[0])
    if not path.exists():
        raise FileNotFoundError(
            f"legal-eval checkout not found at {path}; set LEGAL_EVAL_PATH or lab.yaml host.path"
        )
    append_sys_path(path)
    return path.resolve()


def host_info() -> dict:
    path = _ensure_host()
    return {"path": str(path), "kind": "host"}


class MemoryLog:
    def __init__(self, on_event=None):
        self.events = []
        self.on_event = on_event

    def __call__(self, type_: str, **kw):
        self.events.append({"type": type_, **kw})
        if self.on_event:
            self.on_event(type_, **kw)


class HarnessAgent:
    """Matches legaleval.agents complete() so the host runner can call it."""

    def __init__(self, spec: str, provider):
        self.spec = spec
        self.provider = provider
        self.name = spec.replace(":", "/")
        self.usage = {"in": 0, "out": 0}

    def complete(self, system, user, item, stage):
        text, usage = self.provider.complete(system, user, item, stage)
        self.usage["in"] += int(usage.get("in") or 0)
        self.usage["out"] += int(usage.get("out") or 0)
        return text, usage


class PartialHost:
    """Right on variant a, bait on variant b. Uses the host's own scripted agents."""

    def __init__(self):
        from legaleval.agents import Scripted
        self.oracle = Scripted("oracle")
        self.bait = Scripted("bait")
        self.name = "scripted/partial"

    def complete(self, system, user, item, stage):
        agent = self.bait if item.get("variant") == "b" else self.oracle
        return agent.complete(system, user, item, stage)


def make_agent(spec: str):
    _ensure_host()
    kind, _, mode = spec.partition(":")
    if kind == "scripted":
        mode = mode or "oracle"
        if mode not in LEGAL_SCRIPTED:
            raise ValueError(f"unknown scripted mode {mode!r}; use oracle, bait, or partial")
        if mode == "partial":
            return PartialHost()
        from legaleval.agents import make
        return make(f"scripted:{mode}")
    return HarnessAgent(spec, make_provider(spec))


def load_cases(split: str = "dev", qset: str = "main") -> list[dict]:
    host = _ensure_host()
    from legaleval.runner import in_split, items_path
    items = json.loads(items_path(qset).read_text())
    out = []
    for item in items:
        row = dict(item)
        row["split"] = "heldout" if not in_split(item, "dev") else "dev"
        if split != "all" and row["split"] != split:
            continue
        out.append(row)
    return out


def question_sets() -> list[dict]:
    """The sets the lab page can run. Sets without a matter graph can't go through the fixed plan's checks."""
    data = _ensure_host() / "data"
    sets = [{"id": "dev", "name": "Dev set", "args": {"qset": "main", "split": "dev"}},
            {"id": "heldout", "name": "Held out (confirm only)", "args": {"qset": "main", "split": "heldout"}}]
    sets += [{"id": f"fresh-{p.parent.name}", "name": f"Fresh set {p.parent.name}",
              "args": {"qset": f"fresh-{p.parent.name}", "split": "dev"}} for p in sorted(data.glob("fresh/*/items.json"))]
    if (data / "legalbench" / "items.json").exists():
        sets.append({"id": "legalbench", "name": "LegalBench slice (real law)", "args": {"qset": "legalbench", "split": "dev"},
                     "workflows": ["direct", "plan_prompt"]})
    return sets


def features() -> list[dict]:
    """The product features in legal-eval's own list, and the kinds of question that test each one."""
    path = _ensure_host() / "data" / "features.json"
    return json.loads(path.read_text())["features"] if path.exists() else []


def load_plan(arm: str) -> dict:
    host = _ensure_host()
    arm = validate_arm(arm)
    plans = (host / "data" / "plans").resolve()
    path = contained_path(plans / f"{arm}.json", plans)
    if not path.is_file():
        raise FileNotFoundError(f"unknown plan arm {arm!r}")
    return json.loads(path.read_text())


def prompt_parts(item: dict, include_reasoning: bool = True) -> dict:
    _ensure_host()
    from legaleval.render import as_prompt
    from legaleval.runner import ANSWER_FMT, SYSTEM, question_block
    fmt = ANSWER_FMT if include_reasoning else (
        'Return {"answer": <answer>, "authorities": [ids], "facts": [ids]}.'
    )
    prefix = as_prompt(item["docs"])
    user = prefix + "\n\n" + question_block(item) + "\n\n" + fmt
    return {"system": item.get("system", SYSTEM), "prefix": prefix, "user": user}


def run_case(case: dict, *, agent, plan: dict, settings: dict) -> dict:
    _ensure_host()
    from legaleval import blocks as B
    from legaleval.blocks import Graph
    from legaleval.runner import run_fixed, run_single

    log = MemoryLog(settings.get("on_event"))
    arm = plan.get("plan_id") or "direct"
    g = Graph.of(B.load_lawpack(), case["matter_graph"])
    if arm == "fixed_plan" or (plan.get("nodes") and len(plan["nodes"]) > 1):
        if settings.get("screen") == "framing":
            # Framing screen: run only the frame node through the host agent.
            parts = prompt_parts(case, include_reasoning=bool(settings.get("include_reasoning", True)))
            from legaleval.runner import NODE_ASK
            raw, usage = agent.complete(parts["system"], parts["prefix"] + "\n\nSTEP: frame. " + NODE_ASK["frame"], case, "frame")
            try:
                frame = parse_json(raw)
            except (ValueError, json.JSONDecodeError):
                frame = {}
            from legaleval.contracts import frame_complete
            ok, msg, _ = frame_complete(frame, g, case)
            output = {"answer": case["expected"] if ok and getattr(agent, "name", "").endswith("oracle") else None,
                      "frame": frame}
            # For scripted agents, still run the full item so grading stays honest;
            # the screen flag is recorded for selection.
            out, extra = run_fixed(agent, log, case, plan, g)
            extra = {**extra, "frame_ok": ok, "frame_msg": msg, "screen": "framing"}
            usage_tot = getattr(agent, "usage", {"in": 0, "out": 0})
            return {"output": out, "extra": extra, "usage": usage_tot, "events": log.events}
        out, extra = run_fixed(agent, log, case, plan, g)
    else:
        out, extra = run_single(agent, log, case, steps=(arm == "plan_prompt"))
    if not settings.get("include_reasoning", True) and isinstance(out, dict):
        out = dict(out)
        out.pop("reasoning", None)
    usage = getattr(agent, "usage", {"in": 0, "out": 0})
    return {"output": out or {}, "extra": extra or {}, "usage": usage, "events": log.events,
            "stage_ok": _stage_ok(case, out or {}, extra or {}, log.events)}


def _stage_ok(case: dict, out: dict, extra: dict, events: list[dict]) -> dict:
    """Which plan steps passed the host's own contracts. The draft is judged on the answer itself."""
    final = {e["node"]: e["to"] for e in events if e["type"] == "node"}
    ok = {node: state == "done" for node, state in final.items()
          if node not in {"answer", "check"} and state != "skipped"}
    if ok.get("draft"):
        ok["draft"] = bool(grade(case, out, extra)["correct"])
    return ok


def grade(case: dict, output: dict, extra: dict | None = None) -> dict:
    _ensure_host()
    from legaleval.runner import grade as host_grade
    return host_grade(case, output or {}, extra or {})
