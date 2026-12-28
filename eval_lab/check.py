"""lab check: run only the pinned config and fail on a score drop."""
from __future__ import annotations

import fnmatch
import json
import os

import yaml

from .binding import Binding
from .budget import make_budget
from .config import LabConfig
from .pairs import repeat_until_decided
from .run import filter_cases, run_arm
from .saved import load_saved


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
        if "score" in row and row["score"] is None:
            continue  # only saved cases ran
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
    must = record["must_pass"]
    lines = [
        f"### {'Passed' if record['ok'] else 'Failed'}: {cfg.name}", "",
        f"- Score: {'not run' if record['score'] is None else format(record['score'], '.0%')}" + (f" (was {previous:.0%} when chosen)" if previous is not None else ""),
        *([f"- Must-pass cases: {sum(c['ok'] for c in must)} of {len(must)} right"] if must else []),
        f"- Setup: `{record['pinned']['agent']}`, arm `{record['pinned']['arm']}`",
        f"- Cost: ${record['spent']['dollars']:.2f}",
        *(f"- {failure}" for failure in record["failures"]),
    ]
    if record["unsteady"]:
        lines.append(f"- Right in some runs but not all: {', '.join(record['unsteady'])}")
    if record["cases_changed"]:
        lines.append("- The cases changed since this setup was chosen. Run `lab compare` again to choose on the new ones.")
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n\n")


def run_pinned(cfg: LabConfig, binding: Binding, pinned: dict, cases: list[dict], *, budget=None,
               use_cache: bool = False) -> dict:
    """Run cases on the chosen setup, repeating as check.repeats and check.passes say."""
    repeats = int(cfg.check.get("repeats") or 1)
    passes = int(cfg.check.get("passes") or repeats // 2 + 1)

    def run_once(todo: list[dict], attempt: int) -> dict:
        settings = {"seed": pinned.get("seed", cfg.seed), "include_reasoning": True, "ranking": False}
        if attempt:
            settings["repeat"] = attempt  # its own cache entry
        return run_arm(cfg, binding, agent_spec=pinned["agent"], arm=pinned["arm"], cases=todo, settings=settings,
                       use_inspect=True, use_cache=use_cache, budget=budget)
    return repeat_until_decided(run_once, cases, repeats, passes)


def saved_cases(cfg: LabConfig, items: str, cases: list[dict]) -> list[dict]:
    saved = load_saved(cfg)
    if clash := {c["id"] for c in saved} & {c["id"] for c in cases}:
        raise ValueError(f"saved cases use ids the product's own cases already have: {', '.join(sorted(clash))}")
    return filter_cases(saved, items, None, None)


def must_pass_rows(cases: list[dict], results: list[dict]) -> list[dict]:
    by_id = {c["id"]: c for c in cases}
    return [{"id": r["item"], "ok": bool(r["correct"]), "right_runs": r["right_runs"],
             "what_went_wrong": by_id[r["item"]].get("what_went_wrong")}
            for r in results if r["item"] in by_id]


def _marked_must_pass(cfg: LabConfig, cases: list[dict], every_case: bool) -> list[dict]:
    """The product's own cases with must_pass set, or named under check.must_pass."""
    patterns = cfg.check.get("must_pass") or []
    for pattern in patterns:
        if every_case and not any(fnmatch.fnmatch(c["id"], pattern) for c in cases):
            raise ValueError(f"check.must_pass: no case matches {pattern!r}")
    return [c for c in cases if c.get("must_pass") or any(fnmatch.fnmatch(c["id"], p) for p in patterns)]


def check(cfg: LabConfig, *, items: str = "*", limit: int | None = None, use_cache: bool = False,
          max_dollars: float | None = None) -> dict:
    pinned = load_pinned(cfg)
    binding = Binding(cfg)
    every_case = items == "*" and not limit
    all_cases = binding.load_cases()
    cases = filter_cases(all_cases, items, limit, cfg.dataset.get("split"))
    saved = saved_cases(cfg, items, all_cases)
    if not cases and not saved:
        raise ValueError(f"no cases match {items!r}")
    marked = _marked_must_pass(cfg, cases, every_case)
    budget = make_budget(cfg, max_dollars)
    # Saved cases run apart, so adding one does not move the score the setup was chosen on.
    runs = {name: run_pinned(cfg, binding, pinned, group, budget=budget, use_cache=use_cache) if group else None
            for name, group in (("main", cases), ("saved", saved))}
    summary = runs["main"] or {}
    must_pass = must_pass_rows(marked, summary.get("results") or [])
    if runs["saved"]:
        must_pass += must_pass_rows(saved, runs["saved"]["results"])
    metric = (cfg.check.get("metric") or "pair_consistency")
    score = summary.get(metric)
    if score is None:
        score = summary.get("accuracy")
    threshold = cfg.check.get("threshold") if cases else None
    prev = previous_score(cfg, metric, pinned)
    failures = []
    if threshold is not None and score < float(threshold):
        failures.append(f"{metric} {score:.3f} is below threshold {float(threshold):.3f}")
    max_drop = float(cfg.check.get("max_drop", 0))
    if cases and prev is not None and score < prev - max_drop:
        failures.append(f"{metric} {score:.3f} dropped below previous run {prev:.3f}")
    baseline = pinned.get(metric)
    if baseline is None:
        baseline = pinned.get("pair_consistency")
    if cases and baseline is not None and score < float(baseline) - max_drop:
        failures.append(f"{metric} {score:.3f} dropped below pinned baseline {float(baseline):.3f}")
    stage_drops = {
        stage: [before, summary["by_stage"][stage]]
        for stage, before in (pinned.get("by_stage") or {}).items()
        if summary.get("by_stage", {}).get(stage, before) < before
    }
    if failures and stage_drops:
        failures.append("stages that dropped since pinning: " + ", ".join(
            f"{stage} {before:.0%} to {now:.0%}" for stage, (before, now) in stage_drops.items()))
    for row in must_pass:
        if not row["ok"]:
            right, tries = row["right_runs"]
            failures.append(f"must-pass case {row['id']} is wrong"
                            + (f" (right in {right} of {tries} runs)" if tries > 1 else ""))
    record = {
        "must_pass": must_pass,
        "unsteady": [r["item"] for run in runs.values() if run for r in run["results"]
                     if 0 < r["right_runs"][0] < r["right_runs"][1]],
        "run_ids": [run_id for run in runs.values() if run for run_id in run["run_ids"]],
        "by_stage": summary.get("by_stage"),
        "first_fault": summary.get("first_fault"),
        "metric": metric,
        "score": score,
        "threshold": threshold,
        "previous": prev,
        "pinned": pinned,
        "run_id": (runs["main"] or runs["saved"])["run_id"],
        "ok": not failures,
        "spent": budget.summary(),
        # The pinned score came from other cases, so a change may be the cases and not the product.
        "cases_changed": bool(every_case and cases and pinned.get("dataset_hash")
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
