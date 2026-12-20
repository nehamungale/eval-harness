"""lab compare: several models or workflow variants, pick a winner, pin it."""
from __future__ import annotations

import yaml

from .binding import Binding
from .config import LabConfig
from .confirm import confirm_pick
from .dotenv import load_dotenv
from .provenance import display_path
from .regressions import add_failures
from .run import collect_fingerprints, filter_cases, run_arm, versions
from .safety import validate_arm
from .select import DEFAULT_CANDIDATES, OFFLINE_CANDIDATES, run_selection


def _candidates(cfg: LabConfig, offline: bool) -> list[dict]:
    if offline:
        return list(cfg.compare.get("offline_candidates") or OFFLINE_CANDIDATES)
    return list(cfg.compare.get("candidates") or DEFAULT_CANDIDATES)


def compare(cfg: LabConfig, *, offline: bool = False, items: str = "*", limit: int | None = None,
            arms: list[str] | None = None, use_cache: bool = True) -> dict:
    load_dotenv()
    binding = Binding(cfg)
    cases = filter_cases(binding.load_cases(), items, limit, cfg.dataset.get("split"))
    rule = dict(cfg.compare.get("rule") or {})
    rule.setdefault("metric", "pair_consistency")
    rule.setdefault("significance_alpha", 0.05)
    plan_arms = [validate_arm(a) for a in (arms or cfg.compare.get("plan_arms") or ["fixed_plan"])]
    rule.setdefault("plan_arms", plan_arms)
    rule["plan_arms"] = plan_arms
    rule.setdefault("framing_screen", 0.0)
    stage0 = dict(cfg.compare.get("stage0") or {})
    rule.setdefault("stage0", stage0)
    candidates = sorted(_candidates(cfg, offline), key=lambda c: c["id"])
    fingerprints = collect_fingerprints(cfg, binding, cases)

    def run_fn(agent: str, arm: str, settings: dict) -> dict:
        settings = dict(settings)
        # Repeats must be fresh: a cached answer would hide disagreement.
        repeat_run = "repeat" in settings
        if repeat_run:
            settings["seed"] = int(cfg.seed) + int(settings.get("repeat") or 0)
        return run_arm(
            cfg, binding, agent_spec=agent, arm=arm, cases=cases, settings=settings,
            use_inspect=True, use_cache=False if repeat_run else use_cache,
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

    record = run_selection(
        candidates=candidates,
        rule=rule,
        run_fn=run_fn,
        log_path=cfg.workdir / "selection.json",
        offline=offline,
        provenance=provenance,
    )
    pick = record["pick"]
    winner_summary = None
    for row in (record.get("summaries") or {}).get("stage2") or []:
        if row.get("agent") == pick["agent"]:
            winner_summary = row
            break
    if winner_summary is None:
        for row in (record.get("summaries") or {}).get("stage1") or []:
            if row.get("agent") == pick["agent"]:
                winner_summary = row
                break
    winner_summary = winner_summary or {}
    confirmation = confirm_pick(
        cfg, binding,
        agent=pick["agent"],
        arm=pick["arm"],
        seed=cfg.seed,
        items=items,
        limit=limit,
        use_cache=False,
    )
    pinned = {
        "agent": pick["agent"],
        "arm": pick["arm"],
        "seed": cfg.seed,
        "rule": rule,
        "picked_from": [c["id"] for c in candidates],
        "pair_consistency": pick.get("pair_consistency"),
        "pair_consistency_ci": pick.get("pair_consistency_ci") or winner_summary.get("pair_consistency_ci"),
        "by_gen": winner_summary.get("by_gen"),
        "both_correct": winner_summary.get("both_correct"),
        "relation_consistent": winner_summary.get("relation_consistent"),
        "hold_pass": winner_summary.get("hold_pass"),
        "selection_log": display_path(cfg.workdir / "selection.json"),
        "config": display_path(cfg.path),
        "config_hash": fingerprints["config"],
        "dataset_hash": fingerprints["dataset"],
        "host": fingerprints["host_info"].get("path"),
        "host_kind": fingerprints["host_info"].get("kind"),
        "git": fingerprints["git"],
        "offline": offline,
        "confirmation": confirmation,
    }
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    cfg.pinned_path.write_text(yaml.safe_dump(pinned, sort_keys=False))
    record["pinned"] = pinned
    record["confirmation"] = confirmation
    from .log import write_json
    write_json(cfg.workdir / "selection.json", record)
    if winner_summary:
        add_failures(cfg, winner_summary, source=winner_summary.get("run_id"))
    return record
