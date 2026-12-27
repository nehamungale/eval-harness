"""lab check: run only the pinned config and fail on a score drop."""
from __future__ import annotations

import json
import os

import yaml

from .binding import Binding
from .budget import make_budget
from .config import LabConfig
from .run import filter_cases, run_arm


class CheckFailed(SystemExit):
    pass


def load_pinned(cfg: LabConfig) -> dict:
    if not cfg.pinned_path.exists():
        raise CheckFailed("no pinned config; run lab compare first")
    return yaml.safe_load(cfg.pinned_path.read_text())


def previous_score(cfg: LabConfig, metric: str, pinned: dict | None = None) -> float | None:
    hist = cfg.workdir / "check_history.jsonl"
    if not hist.exists():
        return None
    last = None
    pinned = pinned or {}
    for line in hist.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        row_pin = row.get("pinned") or {}
        if pinned:
            if row_pin.get("agent") and row_pin.get("agent") != pinned.get("agent"):
                continue
            if row_pin.get("arm") and row_pin.get("arm") != pinned.get("arm"):
                continue
        if row.get("metric") not in {None, metric} and "score" not in row:
            continue
        last = row
    if not last:
        return None
    if last.get("score") is not None:
        return last.get("score")
    return last.get(metric)


def _write_github_summary(cfg: LabConfig, record: dict) -> None:
    """In GitHub Actions, add the result to the page shown for the run."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    previous = record["pinned"].get(record["metric"])
    lines = [
        f"### {'Passed' if record['ok'] else 'Failed'}: {cfg.name}", "",
        f"- Score: {record['score']:.0%}" + (f" (was {previous:.0%} when chosen)" if previous is not None else ""),
        f"- Setup: `{record['pinned']['agent']}`, arm `{record['pinned']['arm']}`",
        f"- Cost: ${record['spent']['dollars']:.2f}",
        *(f"- {failure}" for failure in record["failures"]),
    ]
    if record["cases_changed"]:
        lines.append("- The cases changed since this setup was chosen. Run `lab compare` again to choose on the new ones.")
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n\n")


def check(cfg: LabConfig, *, items: str = "*", limit: int | None = None, use_cache: bool = False,
          max_dollars: float | None = None) -> dict:
    pinned = load_pinned(cfg)
    binding = Binding(cfg)
    cases = filter_cases(binding.load_cases(), items, limit, cfg.dataset.get("split"))
    budget = make_budget(cfg, max_dollars)
    summary = run_arm(
        cfg, binding,
        agent_spec=pinned["agent"],
        arm=pinned["arm"],
        cases=cases,
        settings={"seed": pinned.get("seed", cfg.seed), "include_reasoning": True, "ranking": False},
        use_inspect=True,
        use_cache=use_cache,
        budget=budget,
    )
    metric = (cfg.check.get("metric") or "pair_consistency")
    score = summary.get(metric)
    if score is None:
        score = summary.get("accuracy")
    threshold = cfg.check.get("threshold")
    prev = previous_score(cfg, metric, pinned)
    failures = []
    if threshold is not None and score < float(threshold):
        failures.append(f"{metric} {score:.3f} is below threshold {float(threshold):.3f}")
    max_drop = float(cfg.check.get("max_drop", 0))
    if prev is not None and score < prev - max_drop:
        failures.append(f"{metric} {score:.3f} dropped below previous run {prev:.3f}")
    baseline = pinned.get(metric)
    if baseline is None:
        baseline = pinned.get("pair_consistency")
    if baseline is not None and score < float(baseline) - max_drop:
        failures.append(f"{metric} {score:.3f} dropped below pinned baseline {float(baseline):.3f}")
    stage_drops = {
        stage: [before, summary["by_stage"][stage]]
        for stage, before in (pinned.get("by_stage") or {}).items()
        if summary.get("by_stage", {}).get(stage, before) < before
    }
    if failures and stage_drops:
        failures.append("stages that dropped since pinning: " + ", ".join(
            f"{stage} {before:.0%} to {now:.0%}" for stage, (before, now) in stage_drops.items()))
    record = {
        "by_stage": summary.get("by_stage"),
        "first_fault": summary.get("first_fault"),
        "metric": metric,
        "score": score,
        "threshold": threshold,
        "previous": prev,
        "pinned": pinned,
        "run_id": summary["run_id"],
        "ok": not failures,
        "spent": budget.summary(),
        # The pinned score came from other cases, so a change may be the cases and not the product.
        "cases_changed": bool(items == "*" and not limit and pinned.get("dataset_hash")
                              and pinned["dataset_hash"] != summary.get("dataset_hash")),
        "failures": failures,
    }
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    with (cfg.workdir / "check_history.jsonl").open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")
    (cfg.workdir / "last_check.json").write_text(json.dumps(record, indent=2, default=str))
    _write_github_summary(cfg, record)
    if failures:
        raise CheckFailed("; ".join(failures))
    return record
