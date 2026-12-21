"""lab check: run only the pinned config and return PASS / FAIL / INCONCLUSIVE."""
from __future__ import annotations

import json

import yaml

from .binding import Binding
from .config import LabConfig
from .pairs import pair_report
from .regressions import add_failures, load_regressions, regression_cases, score_by_tag
from .run import filter_cases, run_arm
from .stats import interval_verdict, wilson_interval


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


def _kind_interval(summary: dict, kind: str) -> dict:
    n = int((summary.get("by_gen_n") or {}).get(kind) or 0)
    score = (summary.get("by_gen") or {}).get(kind)
    if not n or score is None:
        return wilson_interval(0, 0)
    return wilson_interval(float(score) * n, n)


def _kind_verdicts(summary: dict, pinned: dict) -> list[dict]:
    baseline = pinned.get("by_gen") or {}
    current = summary.get("by_gen") or {}
    rows = []
    for kind, base in baseline.items():
        if kind not in current:
            continue
        interval = _kind_interval(summary, kind)
        verdict = interval_verdict(current.get(kind), interval, float(base), threshold=None)
        rows.append({
            "kind": kind,
            "score": current.get(kind),
            "baseline": base,
            "interval": interval,
            "verdict": verdict,
        })
    return rows


def check(cfg: LabConfig, *, items: str = "*", limit: int | None = None, use_cache: bool = False) -> dict:
    pinned = load_pinned(cfg)
    binding = Binding(cfg)
    all_cases = binding.load_cases()
    cases = filter_cases(all_cases, items, limit, cfg.dataset.get("split"))
    summary = run_arm(
        cfg, binding,
        agent_spec=pinned["agent"],
        arm=pinned["arm"],
        cases=cases,
        settings={"seed": pinned.get("seed", cfg.seed), "include_reasoning": True, "ranking": False},
        use_inspect=True,
        use_cache=use_cache,
    )
    metric = (cfg.check.get("metric") or "pair_consistency")
    score = summary.get(metric)
    if score is None:
        score = summary.get("accuracy")
    interval = summary.get("pair_consistency_ci") if metric == "pair_consistency" else None
    if interval is None and summary.get("pairs"):
        interval = pair_report(
            [{"id": r["item"], "pair": r.get("pair"), "expected": r.get("expected"),
              "relation": r.get("relation"), "matter": r.get("matter"), "gen": r.get("gen")}
             for r in summary.get("results") or []],
            summary.get("results") or [],
        )["pair_consistency_ci"]
    threshold = cfg.check.get("threshold")
    prev = previous_score(cfg, metric, pinned)
    baseline = pinned.get(metric)
    if baseline is None:
        baseline = pinned.get("pair_consistency")
    verdict = interval_verdict(
        None if score is None else float(score),
        interval,
        None if baseline is None else float(baseline),
        None if threshold is None else float(threshold),
    )
    kind_rows = _kind_verdicts(summary, pinned)
    if any(row["verdict"] == "FAIL" for row in kind_rows):
        verdict = "FAIL"
    elif verdict == "PASS" and any(row["verdict"] == "INCONCLUSIVE" for row in kind_rows):
        verdict = "INCONCLUSIVE"

    regressions = load_regressions(cfg)
    regression_summary = None
    regression_scores = {}
    wanted = regression_cases(all_cases, regressions)
    if wanted:
        regression_summary = run_arm(
            cfg, binding,
            agent_spec=pinned["agent"],
            arm=pinned["arm"],
            cases=wanted,
            settings={"seed": pinned.get("seed", cfg.seed), "include_reasoning": True, "ranking": False, "regressions": True},
            use_inspect=True,
            use_cache=use_cache,
        )
        regression_scores = score_by_tag(regression_summary, regressions)

    add_failures(cfg, summary)

    failures = []
    notes = []
    if verdict == "FAIL":
        if threshold is not None and score is not None and interval and interval.get("high") is not None and interval["high"] < float(threshold):
            failures.append(f"{metric} interval high {interval['high']:.3f} is below threshold {float(threshold):.3f}")
        elif threshold is not None and score is not None and float(score) < float(threshold):
            failures.append(f"{metric} {float(score):.3f} is below threshold {float(threshold):.3f}")
        if baseline is not None and score is not None and interval and interval.get("high") is not None and interval["high"] < float(baseline):
            failures.append(f"{metric} interval high {interval['high']:.3f} is below pinned baseline {float(baseline):.3f}")
        elif baseline is not None and score is not None and float(score) < float(baseline):
            failures.append(f"{metric} {float(score):.3f} dropped below pinned baseline {float(baseline):.3f}")
        for row in kind_rows:
            if row["verdict"] == "FAIL":
                failures.append(
                    f"trap kind {row['kind']} {row['score']:.3f} regressed against pinned {float(row['baseline']):.3f}"
                )
    elif verdict == "INCONCLUSIVE":
        notes.append("score moved but the interval still overlaps the pinned baseline or threshold")
        for row in kind_rows:
            if row["verdict"] == "INCONCLUSIVE":
                notes.append(f"trap kind {row['kind']} drop is within the interval")

    record = {
        "metric": metric,
        "score": score,
        "interval": interval,
        "threshold": threshold,
        "previous": prev,
        "baseline": baseline,
        "pinned": pinned,
        "run_id": summary["run_id"],
        "verdict": verdict,
        "ok": verdict != "FAIL",
        "failures": failures,
        "notes": notes,
        "by_gen": summary.get("by_gen"),
        "kind_gates": kind_rows,
        "both_correct": summary.get("both_correct"),
        "relation_consistent": summary.get("relation_consistent"),
        "hold_pass": summary.get("hold_pass"),
        "regressions": {
            "n_items": len(regressions.get("items") or []),
            "n_pairs": len(regressions.get("pairs") or []),
            "scores_by_tag": regression_scores,
            "run_id": None if regression_summary is None else regression_summary.get("run_id"),
            "pair_consistency": None if regression_summary is None else regression_summary.get("pair_consistency"),
        },
        "served_model": summary.get("served_model"),
        "temperature": summary.get("temperature"),
        "seed_sent": summary.get("seed_sent"),
        "used_cache": use_cache,
    }
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    with (cfg.workdir / "check_history.jsonl").open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")
    (cfg.workdir / "last_check.json").write_text(json.dumps(record, indent=2, default=str))
    if verdict == "FAIL":
        raise CheckFailed("; ".join(failures) or "check failed")
    return record
