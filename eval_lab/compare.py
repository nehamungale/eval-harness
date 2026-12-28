"""lab compare: several models or workflow variants, pick a winner, pin it."""
from __future__ import annotations

import yaml

from .binding import Binding
from .budget import Budget, make_budget
from .check import must_pass_rows, run_pinned
from .config import LabConfig
from .dotenv import load_dotenv
from .log import write_json
from .pipeline import run_pipeline_selection, stage_ids
from .provenance import display_path
from .run import collect_fingerprints, filter_cases, run_arm, versions
from .safety import validate_arm
from .saved import load_saved
from .select import DEFAULT_CANDIDATES, OFFLINE_CANDIDATES, run_selection


def _candidates(cfg: LabConfig, offline: bool) -> list[dict]:
    if offline:
        return list(cfg.compare.get("offline_candidates") or OFFLINE_CANDIDATES)
    return list(cfg.compare.get("candidates") or DEFAULT_CANDIDATES)


def _pin(cfg: LabConfig, record: dict, arm: str, scores: dict, budget: Budget, run_saved) -> dict:
    """Save the pick. The file may be committed, so it holds no paths from this computer."""
    pinned = {
        "agent": record["pick"]["agent"],
        "arm": arm,
        "seed": cfg.seed,
        "rule": record["rule"],
        "picked_from": [c["id"] for c in record["candidates"]],
        **scores,
        "config_hash": record["config_hash"],
        "dataset_hash": record["dataset_hash"],
        "host_kind": record["host_kind"],
        "commits": {name: info.get("commit") for name, info in record["git"].items()},
        "offline": record["offline"],
    }
    record["must_pass"] = run_saved(pinned)
    # Scripted models only test the harness. They must not replace a committed pick.
    path = cfg.workdir / "pinned.yaml" if record["offline"] else cfg.pinned_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(pinned, sort_keys=False))
    record["pinned"], record["pinned_to"] = pinned, str(path)
    record["spent"] = budget.summary()
    write_json(cfg.workdir / ("pipeline.json" if cfg.pipeline else "selection.json"), record)
    return record


def _compare_pipeline(cfg: LabConfig, candidates, cases, rule, run_fn, provenance, offline, budget, run_saved) -> dict:
    """Choose a model per stage, judged on the end-to-end score, and pin the whole mix."""
    stages = stage_ids(cfg.pipeline)
    if len(stages) < 2:
        raise ValueError("pipeline.stages needs at least two stages")
    # A stage can be made perfect only where the scripted oracle has an answer for it.
    perfect = cfg.pipeline.get("perfect_stages")
    if perfect is None:
        perfect = [s for s in stages if cases and all(s in (c.get("expected_steps") or {}) for c in cases)]
    arm = validate_arm(cfg.pipeline.get("arm") or "direct")
    record = run_pipeline_selection(
        cfg_pipeline=cfg.pipeline,
        candidates=candidates,
        rule=rule,
        run_fn=lambda agent, settings: run_fn(agent, arm, settings),
        perfect_stages=perfect,
        prices=budget.prices,
        provenance={**provenance, "offline": offline},
    )
    metric = record["metric"]
    return _pin(cfg, record, arm, {metric: record["pick"][metric], "by_stage": record["pick"]["by_stage"]}, budget, run_saved)


def compare(cfg: LabConfig, *, offline: bool = False, items: str = "*", limit: int | None = None,
            arms: list[str] | None = None, use_cache: bool = True,
            max_dollars: float | None = None) -> dict:
    load_dotenv()
    binding = Binding(cfg)
    cases = filter_cases(binding.load_cases(), items, limit, cfg.dataset.get("split"))
    if cfg.pipeline and arms:
        raise ValueError("--arms does not apply to a pipeline; set pipeline.arm in lab.yaml")
    rule = dict(cfg.compare.get("rule") or {})
    rule.setdefault("metric", "pair_consistency")
    rule.setdefault("pair_margin", 2)
    plan_arms = [validate_arm(a) for a in (arms or cfg.compare.get("plan_arms") or ["fixed_plan"])]
    rule.setdefault("plan_arms", plan_arms)
    rule["plan_arms"] = plan_arms
    rule.setdefault("framing_screen", 0.0)
    stage0 = dict(cfg.compare.get("stage0") or {})
    rule.setdefault("stage0", stage0)
    candidates = sorted(_candidates(cfg, offline), key=lambda c: c["id"])
    budget = make_budget(cfg, max_dollars, candidates)
    if budget.max_dollars is not None:
        for c in candidates:
            budget.check_priced(c["id"])
    candidates = [{**c, "price": c.get("price", budget.prices.blended(c["id"]))} for c in candidates]
    fingerprints = collect_fingerprints(cfg, binding, cases)

    def run_fn(agent: str, arm: str, settings: dict) -> dict:
        return run_arm(
            cfg, binding, agent_spec=agent, arm=arm, cases=cases, settings=settings,
            use_inspect=True, use_cache=use_cache, budget=budget,
        )

    def run_saved(pinned: dict) -> list[dict]:
        saved = [] if offline else load_saved(cfg)
        if not saved:
            return []
        result = run_pinned(cfg, binding, pinned, saved, budget=budget, use_cache=use_cache)
        return must_pass_rows(saved, result["results"])

    provenance = {
        "seed": cfg.seed,
        "config": display_path(cfg.path),
        "config_hash": fingerprints["config"],
        "dataset_hash": fingerprints["dataset"],
        "host": fingerprints["host_info"].get("path"),
        "host_kind": fingerprints["host_info"].get("kind"),
        "git": fingerprints["git"],
        "versions": versions(),
    }

    if cfg.pipeline:
        return _compare_pipeline(cfg, candidates, cases, rule, run_fn, provenance, offline, budget, run_saved)

    record = run_selection(
        candidates=candidates,
        rule=rule,
        run_fn=run_fn,
        offline=offline,
        provenance=provenance,
    )
    pick = record["pick"]
    return _pin(cfg, record, pick["arm"], {"pair_consistency": pick.get("pair_consistency")}, budget, run_saved)
