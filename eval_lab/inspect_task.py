"""Map host datasets, targets and graders onto Inspect samples, solvers and scorers."""
from __future__ import annotations

import json
from typing import Any, Callable

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import Score, Target, accuracy, grouped, metric, scorer
from inspect_ai.solver import Generate, TaskState, solver

from .binding import Binding
from .pairs import pair_report
from .safety import slug


def _safe_task_name(value: str) -> str:
    return slug(value)


def samples_from_cases(cases: list[dict]) -> MemoryDataset:
    samples = []
    for case in cases:
        samples.append(Sample(
            input=case.get("question") or case.get("input") or case["id"],
            target=str(case.get("expected", "")),
            id=case["id"],
            metadata={
                "item": case,
                "pair": case.get("pair") or case["id"],
                "gen": case.get("gen") or "unknown",
                "matter": case.get("matter") or case.get("group") or "",
                "variant": case.get("variant"),
                "edit": case.get("edit"),
            },
        ))
    return MemoryDataset(samples)


@metric
def pair_consistency_metric():
    def compute(scores):
        items = []
        results = []
        for s in scores:
            meta = s.sample_metadata or {}
            item = meta.get("item") or {"id": s.sample_id, "pair": meta.get("pair"), "expected": None}
            items.append(item)
            md = s.score.metadata or {}
            correct = bool(md.get("correct")) if "correct" in md else bool(s.score.as_float() if hasattr(s.score, "as_float") else s.score.value)
            results.append({"item": item.get("id") or s.sample_id, "correct": correct, "answer": md.get("answer")})
        report = pair_report(items, results)
        value = report["pair_consistency"]
        return 0.0 if value is None else value
    return compute


def host_solver(binding: Binding, agent_spec: str, arm: str, settings: dict, on_result: Callable[[dict], None] | None = None):
    @solver
    def solve_with_host():
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            case = state.metadata["item"]
            agent = binding.make_agent(agent_spec)
            from .providers import apply_sampling
            apply_sampling(agent, settings)
            plan = binding.load_plan(arm)
            result = binding.run_case(case, agent=agent, plan=plan, settings=settings)
            output = result.get("output") or result
            extra = result.get("extra") or {}
            graded = binding.grade(case, output, extra)
            usage = dict(result.get("usage") or {})
            usage.setdefault("temperature", settings.get("temperature"))
            usage.setdefault("seed", settings.get("seed"))
            usage.setdefault("served_model", agent_spec)
            usage.setdefault("seed_sent", False)
            row = {
                "item": case["id"],
                "pair": case.get("pair"),
                "gen": case.get("gen"),
                "variant": case.get("variant"),
                "matter": case.get("matter") or case.get("group"),
                "relation": case.get("relation"),
                "failure_tag": case.get("failure_tag") or graded.get("tag"),
                **graded,
                "usage": usage,
                "output": output,
                "extra": extra,
            }
            if on_result:
                on_result(row)
            completion = json.dumps(output, default=str)
            state.output = ModelOutput.from_content(model=agent_spec, content=completion)
            state.metadata["host_result"] = result
            state.metadata["graded"] = graded
            return state
        return solve
    return solve_with_host()


def host_scorer(binding: Binding):
    @scorer(metrics=[accuracy(), pair_consistency_metric(), grouped(accuracy(), "gen")])
    def grade_with_host():
        async def score(state: TaskState, target: Target):
            graded = state.metadata.get("graded")
            if not graded:
                case = state.metadata["item"]
                result = state.metadata.get("host_result") or {}
                graded = binding.grade(case, result.get("output") or {}, result.get("extra") or {})
            return Score(
                value=1.0 if graded.get("correct") else 0.0,
                answer=str(graded.get("answer")),
                metadata=graded,
            )
        return score
    return grade_with_host()


def make_task(
    binding: Binding,
    cases: list[dict],
    agent_spec: str,
    arm: str,
    settings: dict,
    on_result: Callable[[dict], None] | None = None,
) -> Task:
    return Task(
        dataset=samples_from_cases(cases),
        solver=host_solver(binding, agent_spec, arm, settings, on_result=on_result),
        scorer=host_scorer(binding),
        model=None,
        name=f"{_safe_task_name(binding.cfg.name)}-{_safe_task_name(agent_spec)}-{_safe_task_name(arm)}",
        metadata={"agent": agent_spec, "arm": arm, "settings": settings},
    )
