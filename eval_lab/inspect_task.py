"""Map host datasets, targets and graders onto Inspect samples, solvers and scorers."""
from __future__ import annotations

import json
from typing import Any, Callable

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import Score, Target, accuracy, grouped, metric, scorer
from inspect_ai.solver import Generate, TaskState, solver

from .pairs import pair_consistency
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
        value = pair_consistency(items, results)
        return 0.0 if value is None else value
    return compute


def host_solver(agent_spec: str, run_one: Callable[[dict], dict]):
    @solver
    def solve_with_host():
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            case = state.metadata["item"]
            row = run_one(case)
            completion = json.dumps(row["output"], default=str)
            state.output = ModelOutput.from_content(model=agent_spec, content=completion)
            state.metadata["graded"] = {k: v for k, v in row.items() if k not in {"output", "extra"}}
            return state
        return solve
    return solve_with_host()


def host_scorer():
    @scorer(metrics=[accuracy(), pair_consistency_metric(), grouped(accuracy(), "gen")])
    def grade_with_host():
        async def score(state: TaskState, target: Target):
            graded = state.metadata["graded"]
            return Score(
                value=1.0 if graded.get("correct") else 0.0,
                answer=str(graded.get("answer")),
                metadata=graded,
            )
        return score
    return grade_with_host()


def make_task(name: str, cases: list[dict], agent_spec: str, arm: str, settings: dict,
              run_one: Callable[[dict], dict]) -> Task:
    """An Inspect task over the cases. run_one runs and grades one case."""
    return Task(
        dataset=samples_from_cases(cases),
        solver=host_solver(agent_spec, run_one),
        scorer=host_scorer(),
        model=None,
        name=f"{_safe_task_name(name)}-{_safe_task_name(agent_spec)}-{_safe_task_name(arm)}",
        metadata={"agent": agent_spec, "arm": arm, "settings": settings},
    )
