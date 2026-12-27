"""Pipelines: features that feed each other, each stage on its own model.

A pipeline agent spec names one model per stage and works anywhere an agent spec
does (run, check, pinned.yaml):

    pipeline:triage=openai:gpt-5.4-mini,policy=anthropic:claude-opus-5-5
    pipeline:*=openai:gpt-5.5,triage=ollama:qwen3:8b     (* covers the rest)

The combination is judged on the end-to-end answer, because good stages do not
always make a good pipeline. Stage scores only explain where errors start.
"""
from __future__ import annotations

from typing import Any, Callable

from .log import write_json
from .select import clearly_worse, pick_winner

PREFIX = "pipeline:"
ANY = "*"


def parse_spec(spec: str) -> dict[str, str]:
    models: dict[str, str] = {}
    for part in spec.removeprefix(PREFIX).split(","):
        stage, eq, model = part.partition("=")
        stage, model = stage.strip(), model.strip()
        if not eq or not stage or not model:
            raise ValueError(f"bad pipeline spec {spec!r}: use pipeline:<stage>=<provider:model>,...")
        if stage in models:
            raise ValueError(f"bad pipeline spec {spec!r}: stage {stage!r} is named twice")
        models[stage] = model
    return models


def make_spec(models: dict[str, str]) -> str:
    return PREFIX + ",".join(f"{stage}={model}" for stage, model in models.items())


class PipelineAgent:
    """Sends each complete() call to the model chosen for its stage and counts tokens per stage."""

    def __init__(self, spec: str, make_agent: Callable[[str], Any], stages: list[str] | None = None):
        self.spec = self.name = spec
        self.models = parse_spec(spec)
        if stages:
            unknown = sorted(set(self.models) - set(stages) - {ANY})
            missing = [s for s in stages if s not in self.models and ANY not in self.models]
            if unknown or missing:
                raise ValueError(f"pipeline stages are {stages}; unknown: {unknown}, without a model: {missing}")
        self._make_agent = make_agent
        self._agents: dict[str, Any] = {}
        self.usage = {"in": 0, "out": 0}
        self.stage_usage: dict[str, dict[str, int]] = {}

    def spec_for(self, stage: str) -> str:
        """The model spec for a stage, for hosts that make their own model calls."""
        model = self.models.get(stage) or self.models.get(ANY)
        if not model:
            raise ValueError(f"no model chosen for pipeline stage {stage!r} in {self.spec}")
        return model

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        spec = self.spec_for(stage)
        if spec not in self._agents:
            self._agents[spec] = self._make_agent(spec)
        text, usage = self._agents[spec].complete(system, user, item, stage)
        used = self.stage_usage.setdefault(stage, {"in": 0, "out": 0})
        for key in ("in", "out"):
            n = int(usage.get(key) or 0)
            used[key] += n
            self.usage[key] += n
        return text, usage


def grade_stages(case: dict, result: dict, grade_stage: Callable | None = None) -> dict[str, bool]:
    """Which stages were right, in run order. Stages with nothing to check against are left out.

    A host can report result["stage_ok"] itself. Otherwise each output in
    result["stages"] goes to the host's grade_stage(case, stage, output), or is
    compared with the fields listed in case["expected_steps"][stage].
    """
    if result.get("stage_ok") is not None:
        return {stage: bool(ok) for stage, ok in result["stage_ok"].items()}
    graded: dict[str, bool] = {}
    for stage, output in (result.get("stages") or {}).items():
        if grade_stage is not None:
            ok = grade_stage(case, stage, output)
        else:
            gold = (case.get("expected_steps") or {}).get(stage)
            if gold is None:
                ok = None
            elif isinstance(gold, dict):
                ok = isinstance(output, dict) and all(output.get(k) == v for k, v in gold.items())
            else:
                ok = output == gold
        if ok is not None:
            graded[stage] = bool(ok)
    return graded


def _stage_ids(cfg_pipeline: dict) -> list[str]:
    return [s if isinstance(s, str) else s["id"] for s in cfg_pipeline.get("stages") or []]


def stage_ids(cfg_pipeline: dict) -> list[str]:
    ids = _stage_ids(cfg_pipeline)
    if len(set(ids)) != len(ids):
        raise ValueError(f"pipeline.stages repeats a stage: {ids}")
    return ids


def stage_candidates(cfg_pipeline: dict, stage: str, default: list[str]) -> list[str]:
    """A stage may list its own candidates, for example only models that read images."""
    for entry in cfg_pipeline.get("stages") or []:
        if isinstance(entry, dict) and entry["id"] == stage and entry.get("candidates"):
            return list(entry["candidates"])
    return default


def cost_per_1000(summary: dict, prices: dict[str, float]) -> float | None:
    """Measured cost of 1,000 cases, with prices in dollars per million tokens. None if no tokens were reported."""
    models = parse_spec(summary["agent"])
    dollars = tokens = 0.0
    for stage, n in (summary.get("stage_tokens") or {}).items():
        tokens += n
        dollars += n * prices.get(models.get(stage) or models.get(ANY) or "", 0.0) / 1e6
    return dollars / max(1, summary["n_items"]) * 1000 if tokens else None


def set_prices(rows: list[dict], prices: dict[str, float]) -> None:
    """Rank by measured cost. If any paid run reported no tokens, rank every run by average list price instead."""
    def list_price(row):
        models = parse_spec(row["agent"]).values()
        return sum(prices.get(m, 0.0) for m in models) / len(models)

    for row in rows:
        row["cost_per_1000"] = cost_per_1000(row, prices)
    measured = all(row["cost_per_1000"] is not None or list_price(row) == 0 for row in rows)
    for row in rows:
        row["price"] = (row["cost_per_1000"] or 0.0) if measured else list_price(row)


def run_pipeline_selection(
    *,
    cfg_pipeline: dict,
    candidates: list[dict],
    rule: dict,
    run_fn: Callable[[str, dict], dict],
    perfect_stages: list[str],
    log_path=None,
    provenance: dict | None = None,
) -> dict:
    """Find the cheapest mix of models whose end-to-end score is not clearly worse than the best.

    1. Check the harness with the scripted oracle and bait; stop if they score wrong.
    2. Run each candidate in every stage.
    3. Go through the stages once. At each, swap in the other candidates while the
       rest of the pipeline stays as currently picked.
    4. Run the picked mix again. If it no longer holds up, fall back to one model.
    5. Swap in a perfect stage at a time to show what limits the picked mix.

    This needs about stages x models runs, not models ^ stages, so it can miss a
    mix that only works when two stages change together.
    """
    stages = stage_ids(cfg_pipeline)
    ids = [c["id"] for c in candidates]
    prices = {c["id"]: float(c.get("price") or 0) for c in candidates}
    metric = rule.get("metric", "pair_consistency")
    margin = int(rule.get("pair_margin", 2))
    rows: dict[str, dict] = {}
    n_runs = tokens = 0

    def evaluate(models: dict[str, str], tried: str, **settings) -> dict:
        nonlocal n_runs, tokens
        summary = dict(run_fn(make_spec(models), {"ranking": True, "include_reasoning": False, **settings}))
        n_runs += 1
        tokens += int(summary.get("tokens_in") or 0) + int(summary.get("tokens_out") or 0)
        return {**summary, "models": models, "tried": tried}

    def uniform(model: str) -> dict[str, str]:
        return {stage: model for stage in stages}

    def pick(pool) -> dict:
        pool = list(pool)
        set_prices(pool, prices)
        return pick_winner(pool, rule)

    stage0 = {m: evaluate(uniform(m), "harness check").get(metric) for m in ("scripted:oracle", "scripted:bait")}
    limits = rule.get("stage0") or {}
    oracle_min, bait_max = float(limits.get("oracle_min", 0.99)), float(limits.get("bait_max", 0.2))
    oracle, bait = stage0["scripted:oracle"] or 0, stage0["scripted:bait"]
    if oracle < oracle_min or bait is None or bait > bait_max:
        raise ValueError(
            f"harness check failed before any candidate ran: oracle scored {oracle} (needs {oracle_min} or more), "
            f"bait scored {bait} (needs {bait_max} or less). Fix the cases or the connector first."
        )

    for model in ids:
        row = evaluate(uniform(model), "one model everywhere")
        rows[row["agent"]] = row
    single = pick(rows.values())["winner"]
    current = single
    for stage in stages:
        base = current["models"]
        for model in stage_candidates(cfg_pipeline, stage, ids):
            models = {**base, stage: model}
            if make_spec(models) not in rows:
                row = evaluate(models, f"swap {stage}")
                rows[row["agent"]] = row
        current = pick(rows.values())["winner"]

    picked = pick(rows.values())
    winner, outcome = picked["winner"], "picked"
    confirm = None
    if len(set(winner["models"].values())) > 1:
        again = evaluate(winner["models"], "confirm", repeat="confirm")
        failed, evidence = clearly_worse(again, picked["best"], margin)
        confirm = {"agent": winner["agent"], metric: again.get(metric), "held_up": not failed, "evidence": evidence}
        if failed:
            winner, outcome = single, "mix did not hold up on a second run; kept one model"

    # Room to improve: the last stage is the answer itself, so a perfect one says nothing.
    ceiling = []
    if (winner.get(metric) or 0) < 1:
        for stage in stages[:-1]:
            if stage in perfect_stages:
                row = evaluate({**winner["models"], stage: "scripted:oracle"}, f"perfect {stage}")
                ceiling.append({"stage": stage, metric: row.get(metric),
                                "gain": (row.get(metric) or 0) - (winner.get(metric) or 0)})

    worse = {d["agent"] for d in picked["drops"]}

    def view(row: dict) -> dict:
        if row is winner:
            status = "picked"
        elif row["agent"] in worse:
            status = "clearly worse"
        elif row["agent"] == (confirm or {}).get("agent"):
            status = "did not hold up"
        else:
            status = "not picked: costs more or scores lower"
        keys = ("agent", "models", "tried", "accuracy", metric, "cost_per_1000", "by_stage", "first_fault",
                "stage_tokens", "run_id")
        return {**{k: row.get(k) for k in keys}, "status": status}

    record = {
        "stages": stages,
        "metric": metric,
        "rule": rule,
        "candidates": candidates,
        "stage0": stage0,
        "pick": {**view(winner), "arm": winner.get("arm"), "outcome": outcome},
        "best_single_model": view(single),
        "combinations": [view(r) for r in sorted(rows.values(), key=lambda r: (-(r.get(metric) or 0), r["price"], r["agent"]))],
        "confirm": confirm,
        "ceiling": ceiling,
        "runs": n_runs,
        "tokens": tokens,
        "runs_if_every_mix": len(ids) ** len(stages),
        **(provenance or {}),
    }
    if log_path:
        write_json(log_path, record)
    return record
