"""lab check: run only the pinned config and fail on a score drop."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from .binding import Binding
from .config import LabConfig
from .run import filter_cases, run_arm


class CheckFailed(SystemExit):
    pass


def load_pinned(cfg: LabConfig) -> dict:
    if not cfg.pinned_path.exists():
        raise CheckFailed("no pinned config; run lab compare first")
    return yaml.safe_load(cfg.pinned_path.read_text())


def previous_score(cfg: LabConfig, metric: str) -> float | None:
    hist = cfg.workdir / "check_history.jsonl"
    if not hist.exists():
        return None
    last = None
    for line in hist.read_text().splitlines():
        try:
            last = json.loads(line)
        except ValueError:
            continue
    if not last:
        return None
    return last.get(metric)


def check(cfg: LabConfig, *, items: str = "*", limit: int | None = None) -> dict:
    pinned = load_pinned(cfg)
    binding = Binding(cfg)
    cases = filter_cases(binding.load_cases(), items, limit, cfg.dataset.get("split"))
    summary = run_arm(
        cfg, binding,
        agent_spec=pinned["agent"],
        arm=pinned["arm"],
        cases=cases,
        settings={"seed": pinned.get("seed", cfg.seed), "include_reasoning": True, "ranking": False},
        use_inspect=True,
    )
    metric = (cfg.check.get("metric") or "pair_consistency")
    score = summary.get(metric)
    if score is None:
        score = summary.get("accuracy")
    threshold = cfg.check.get("threshold")
    prev = previous_score(cfg, metric)
    failures = []
    if threshold is not None and score < float(threshold):
        failures.append(f"{metric} {score:.3f} is below threshold {float(threshold):.3f}")
    if prev is not None and score < prev - float(cfg.check.get("max_drop", 0)):
        failures.append(f"{metric} {score:.3f} dropped below previous run {prev:.3f}")
    record = {
        "metric": metric,
        "score": score,
        "threshold": threshold,
        "previous": prev,
        "pinned": pinned,
        "run_id": summary["run_id"],
        "ok": not failures,
        "failures": failures,
    }
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    with (cfg.workdir / "check_history.jsonl").open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")
    (cfg.workdir / "last_check.json").write_text(json.dumps(record, indent=2, default=str))
    if failures:
        raise CheckFailed("; ".join(failures))
    return record
