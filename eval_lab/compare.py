"""lab compare: several models or workflow variants, pick a winner, pin it."""
from __future__ import annotations

import yaml

from .binding import Binding
from .config import LabConfig
from .dotenv import load_dotenv
from .pipeline import run_pipeline_selection, stage_ids
from .provenance import display_path
from .run import collect_fingerprints, filter_cases, run_arm, versions
from .safety import validate_arm
from .select import DEFAULT_CANDIDATES, OFFLINE_CANDIDATES, run_selection


def _candidates(cfg: LabConfig, offline: bool) -> list[dict]:
    if offline:
        return list(cfg.compare.get("offline_candidates") or OFFLINE_CANDIDATES)
    return list(cfg.compare.get("candidates") or DEFAULT_CANDIDATES)


PINNED_PROVENANCE = ("config", "config_hash", "dataset_hash", "host", "host_kind", "git")


def _compare_pipeline(cfg: LabConfig, candidates, cases, rule, run_fn, provenance, offline) -> dict:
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
        log_path=cfg.workdir / "pipeline.json",
        provenance={**provenance, "offline": offline},
    )
    pick = record["pick"]
    pinned = {
        "agent": pick["agent"],
        "arm": arm,
        "seed": cfg.seed,
        "rule": rule,
        "picked_from": [c["id"] for c in candidates],
        record["metric"]: pick.get(record["metric"]),
        "by_stage": pick["by_stage"],
        "selection_log": display_path(cfg.workdir / "pipeline.json"),
        **{k: provenance[k] for k in PINNED_PROVENANCE},
        "offline": offline,
    }
    cfg.pinned_path.write_text(yaml.safe_dump(pinned, sort_keys=False))
    record["pinned"] = pinned
    return record


def compare(cfg: LabConfig, *, offline: bool = False, items: str = "*", limit: int | None = None,
            arms: list[str] | None = None, use_cache: bool = True) -> dict:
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
    fingerprints = collect_fingerprints(cfg, binding, cases)

    def run_fn(agent: str, arm: str, settings: dict) -> dict:
        return run_arm(
            cfg, binding, agent_spec=agent, arm=arm, cases=cases, settings=settings,
            use_inspect=True, use_cache=use_cache,
        )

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
        return _compare_pipeline(cfg, candidates, cases, rule, run_fn, provenance, offline)

    record = run_selection(
        candidates=candidates,
        rule=rule,
        run_fn=run_fn,
        log_path=cfg.workdir / "selection.json",
        offline=offline,
        provenance=provenance,
    )
    pick = record["pick"]
    pinned = {
        "agent": pick["agent"],
        "arm": pick["arm"],
        "seed": cfg.seed,
        "rule": rule,
        "picked_from": [c["id"] for c in candidates],
        "pair_consistency": pick.get("pair_consistency"),
        "selection_log": display_path(cfg.workdir / "selection.json"),
        **{k: provenance[k] for k in PINNED_PROVENANCE},
        "offline": offline,
    }
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    cfg.pinned_path.write_text(yaml.safe_dump(pinned, sort_keys=False))
    record["pinned"] = pinned
    return record
