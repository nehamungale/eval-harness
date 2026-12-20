"""Confirm a pinned pick on sets that selection must not see."""
from __future__ import annotations

from pathlib import Path

from .binding import Binding
from .config import LabConfig
from .run import filter_cases, run_arm


MISSING = "confirmation set missing"


def _host_root(cfg: LabConfig) -> Path | None:
    if cfg.host_path and Path(cfg.host_path).exists():
        return Path(cfg.host_path)
    return None


def resolve_confirm_sets(cfg: LabConfig) -> list[dict]:
    confirm = cfg.data.get("confirm") or {}
    if confirm.get("enabled") is False:
        return []
    sets = list(confirm.get("sets") or [])
    if sets:
        return sets
    # Legal pack default: held-out M10 and the first fresh set, if configured
    # only when the host looks like legal-eval.
    host = _host_root(cfg)
    if host and ((host / "data" / "split.json").exists() or (host / "legaleval").exists()):
        return [
            {"name": "heldout-m10", "split": "heldout", "qset": "main"},
            {"name": "fresh-1", "split": "all", "qset": "fresh-1"},
        ]
    return []


def _load_set_cases(binding: Binding, spec: dict) -> tuple[list[dict] | None, str | None]:
    path = spec.get("path")
    kwargs = {}
    if spec.get("split"):
        kwargs["split"] = spec["split"]
    if spec.get("qset"):
        kwargs["qset"] = spec["qset"]
    try:
        if path:
            p = Path(path)
            if p.is_dir():
                p = p / "items.json"
            if not p.exists():
                return None, f"{MISSING}: {p}"
        cases = binding.load_cases(**kwargs) if kwargs else binding.load_cases()
    except FileNotFoundError as exc:
        return None, f"{MISSING}: {exc}"
    except Exception as exc:
        return None, f"{MISSING}: {exc}"
    split = spec.get("split")
    if split and split != "all":
        cases = [c for c in cases if not c.get("split") or c.get("split") == split]
    if not cases:
        return None, f"{MISSING}: no cases for {spec.get('name') or spec}"
    return cases, None


def confirm_pick(
    cfg: LabConfig,
    binding: Binding,
    *,
    agent: str,
    arm: str,
    seed: int,
    items: str = "*",
    limit: int | None = None,
    use_cache: bool = False,
) -> dict:
    """Score the pick on confirmation sets. Selection itself never loads these."""
    reports = []
    for spec in resolve_confirm_sets(cfg):
        cases, reason = _load_set_cases(binding, spec)
        name = spec.get("name") or spec.get("qset") or spec.get("split") or "confirm"
        if cases is None:
            reports.append({"name": name, "ok": False, "skipped": True, "reason": reason, "spec": spec})
            continue
        cases = filter_cases(cases, items if spec.get("apply_items") else "*", limit, None)
        if not cases:
            reports.append({"name": name, "ok": False, "skipped": True, "reason": f"{MISSING}: filtered empty", "spec": spec})
            continue
        summary = run_arm(
            cfg, binding,
            agent_spec=agent,
            arm=arm,
            cases=cases,
            settings={"seed": seed, "include_reasoning": True, "ranking": False, "confirm": name},
            use_inspect=True,
            use_cache=use_cache,
        )
        reports.append({
            "name": name,
            "ok": True,
            "skipped": False,
            "n_items": summary.get("n_items"),
            "pair_consistency": summary.get("pair_consistency"),
            "pair_consistency_ci": summary.get("pair_consistency_ci"),
            "both_correct": summary.get("both_correct"),
            "relation_consistent": summary.get("relation_consistent"),
            "hold_pass": summary.get("hold_pass"),
            "accuracy": summary.get("accuracy"),
            "run_id": summary.get("run_id"),
            "spec": spec,
        })
    return {
        "sets": reports,
        "ran": [r["name"] for r in reports if not r.get("skipped")],
        "skipped": [r["name"] for r in reports if r.get("skipped")],
    }
