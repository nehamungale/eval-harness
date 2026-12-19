"""lab compare: several models or workflow variants, pick a winner, pin it."""
from __future__ import annotations

from pathlib import Path

import yaml

from .binding import Binding
from .config import LabConfig
from .dotenv import load_dotenv
from .run import filter_cases, run_arm
from .select import DEFAULT_CANDIDATES, OFFLINE_CANDIDATES, run_selection


def _candidates(cfg: LabConfig, offline: bool) -> list[dict]:
    if offline:
        return list(cfg.compare.get("offline_candidates") or OFFLINE_CANDIDATES)
    return list(cfg.compare.get("candidates") or DEFAULT_CANDIDATES)


def compare(cfg: LabConfig, *, offline: bool = False, items: str = "*", limit: int | None = None,
            arms: list[str] | None = None) -> dict:
    load_dotenv()
    binding = Binding(cfg)
    cases = filter_cases(binding.load_cases(), items, limit, cfg.dataset.get("split"))
    rule = dict(cfg.compare.get("rule") or {})
    rule.setdefault("metric", "pair_consistency")
    rule.setdefault("pair_margin", 2)
    rule.setdefault("plan_arms", arms or cfg.compare.get("plan_arms") or ["fixed_plan"])
    rule.setdefault("framing_screen", 0.0)
    candidates = _candidates(cfg, offline)

    def run_fn(agent: str, arm: str, settings: dict) -> dict:
        return run_arm(cfg, binding, agent_spec=agent, arm=arm, cases=cases, settings=settings, use_inspect=True)

    record = run_selection(
        candidates=candidates,
        rule=rule,
        run_fn=run_fn,
        log_path=cfg.workdir / "selection.json",
        offline=offline,
    )
    pick = record["pick"]
    pinned = {
        "agent": pick["agent"],
        "arm": pick["arm"],
        "seed": cfg.seed,
        "rule": rule,
        "picked_from": [c["id"] for c in candidates],
        "pair_consistency": pick.get("pair_consistency"),
        "selection_log": str(cfg.workdir / "selection.json"),
        "config": str(cfg.path),
        "offline": offline,
    }
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    cfg.pinned_path.write_text(yaml.safe_dump(pinned, sort_keys=False))
    record["pinned"] = pinned
    return record
