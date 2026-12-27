"""Run one case through the host and grade it."""
from __future__ import annotations

from typing import Any

from .binding import Binding
from .pipeline import grade_stages


def run_and_grade(binding: Binding, case: dict, agent_spec: str, plan: dict, settings: dict) -> dict[str, Any]:
    agent = binding.make_agent(agent_spec)
    result = binding.run_case(case, agent=agent, plan=plan, settings=settings)
    output = result.get("output") or {}
    extra = result.get("extra") or {}
    graded = binding.grade(case, output, extra)
    row = {
        "item": case["id"],
        "pair": case.get("pair"),
        "gen": case.get("gen"),
        "variant": case.get("variant"),
        "matter": case.get("matter"),
        **graded,
        "usage": result.get("usage") or {},
        "output": output,
        "extra": extra,
    }
    stage_ok = grade_stages(case, result, binding.grade_stage)
    if stage_ok:
        row["stage_ok"] = stage_ok
    if getattr(agent, "stage_usage", None):
        row["stage_usage"] = agent.stage_usage
    return row
