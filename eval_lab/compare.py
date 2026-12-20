"""lab compare: several models or workflow variants, pick a winner, pin it."""
from __future__ import annotations

import yaml

from .binding import Binding
from .config import LabConfig
from .dotenv import load_dotenv
from .provenance import display_path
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
        "config": display_path(cfg.path),
        "config_hash": fingerprints["config"],
        "dataset_hash": fingerprints["dataset"],
        "host": fingerprints["host_info"].get("path"),
        "host_kind": fingerprints["host_info"].get("kind"),
        "git": fingerprints["git"],
        "offline": offline,
    }
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    cfg.pinned_path.write_text(yaml.safe_dump(pinned, sort_keys=False))
    record["pinned"] = pinned
    return record
