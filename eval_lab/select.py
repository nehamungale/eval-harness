"""Staged model selection. The rule is written in config before the run.

Stage 0: scripted oracle and bait.
Stage 1: every candidate runs the direct arm once.
Stage 2: only finalists get plan arms.
Repeats are adaptive. Head-to-head uses only pairs where one model is right
and the other wrong. Tied is a valid outcome.
"""
from __future__ import annotations

from typing import Any, Callable

from .log import write_json
from .pairs import pair_report
from .stats import clustered_paired_test
from pathlib import Path


DEFAULT_CANDIDATES = [
    {"id": "anthropic:claude-opus-5-5", "tier": "top", "lab": "anthropic", "price": 4.0},
    {"id": "anthropic:claude-haiku-5-5", "tier": "cheap", "lab": "anthropic", "price": 0.1},
    {"id": "gemini:gemini-3.1-pro-preview", "tier": "top", "lab": "gemini", "price": 2.0},
    {"id": "gemini:gemini-3.1-flash-lite", "tier": "cheap", "lab": "gemini", "price": 0.25},
    {"id": "openai:gpt-5.5", "tier": "top", "lab": "openai", "price": 2.5},
    {"id": "openai:gpt-5.4-mini", "tier": "cheap", "lab": "openai", "price": 0.4},
    {"id": "ollama:qwen3:8b", "tier": "local", "lab": "ollama", "price": 0.0},
]

OFFLINE_CANDIDATES = [
    {"id": "scripted:oracle", "tier": "top", "lab": "scripted", "price": 0.0},
    {"id": "scripted:partial", "tier": "cheap", "lab": "scripted", "price": 0.0},
    {"id": "scripted:bait", "tier": "cheap", "lab": "scripted", "price": 0.0},
]


def pair_map(summary: dict) -> dict[str, dict]:
    out = {}
    for p in summary.get("pairs") or []:
        if p.get("pair"):
            out[p["pair"]] = p
    return out


def paired_evidence(a: dict, b: dict, alpha: float = 0.05) -> dict:
    """Count only pairs where one model is right and the other wrong.

    The comparison is a paired exact test on discordant pairs, clustered by
    matter when pair rows carry a matter id.
    """
    pa, pb = pair_map(a), pair_map(b)
    wins = losses = ties = 0
    diffs = []
    discordant = []
    for pair in sorted(set(pa) | set(pb)):
        if pair not in pa or pair not in pb:
            continue
        a_ok = bool(pa[pair].get("consistent"))
        b_ok = bool(pb[pair].get("consistent"))
        matter = pa[pair].get("matter") or pb[pair].get("matter")
        if a_ok == b_ok:
            ties += 1
            continue
        if a_ok and not b_ok:
            wins += 1
            diffs.append({"pair": pair, "winner": a["agent"], "loser": b["agent"], "matter": matter})
            discordant.append({"pair": pair, "matter": matter, "a_win": True})
        else:
            losses += 1
            diffs.append({"pair": pair, "winner": b["agent"], "loser": a["agent"], "matter": matter})
            discordant.append({"pair": pair, "matter": matter, "a_win": False})
    test = clustered_paired_test(discordant, cluster_key="matter", alpha=alpha)
    decided = wins + losses
    if decided == 0:
        outcome = "tied"
    elif wins > losses:
        outcome = "win"
    elif losses > wins:
        outcome = "loss"
    else:
        outcome = "tied"
    return {
        "a": a["agent"],
        "b": b["agent"],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "margin": wins - losses,
        "outcome": outcome,
        "differing_pairs": diffs,
        "decided": bool(test.get("significant")),
        "test": test,
        "p_value": test.get("p_value"),
        "alpha": alpha,
    }


def clearly_worse(candidate: dict, best: dict, alpha: float = 0.05) -> tuple[bool, dict]:
    ev = paired_evidence(best, candidate, alpha=alpha)
    # best vs candidate: wins = best better. Candidate is clearly worse when
    # the clustered paired test finds the best significantly better.
    test = ev.get("test") or {}
    worse = bool(test.get("significant")) and ev["wins"] > ev["losses"]
    return worse, ev


def pick_winner(finalists: list[dict], rule: dict) -> dict:
    """Cheapest model whose pair consistency is not clearly worse than the best."""
    if not finalists:
        raise ValueError("no finalists to pick from")
    metric = rule.get("metric", "pair_consistency")
    alpha = float(rule.get("significance_alpha", 0.05))
    ranked = sorted(finalists, key=lambda r: (-(r.get(metric) or 0), r.get("price", 0), r["agent"]))
    best = ranked[0]
    eligible = []
    drops = []
    for row in ranked:
        worse, ev = clearly_worse(row, best, alpha)
        if worse:
            drops.append({
                "agent": row["agent"],
                "reason": "pair consistency clearly worse than the best",
                "evidence": ev,
            })
        else:
            eligible.append(row)
    eligible.sort(key=lambda r: (r.get("price", 0), -(r.get(metric) or 0), r["agent"]))
    winner = eligible[0]
    tied = [r["agent"] for r in eligible if abs((r.get(metric) or 0) - (winner.get(metric) or 0)) < 1e-9]
    return {
        "winner": winner,
        "best": best,
        "eligible": [r["agent"] for r in eligible],
        "tied": tied if len(tied) > 1 else [],
        "drops": drops,
        "rule": rule,
        "outcome": "tied" if len(tied) > 1 and winner.get("price") == best.get("price") else "picked",
    }


class SelectionLog:
    def __init__(self):
        self.events: list[dict] = []
        self.tokens = 0

    def add(self, **event) -> None:
        event["tokens_so_far"] = self.tokens
        self.events.append(event)

    def spend(self, summary: dict) -> None:
        self.tokens += int(summary.get("tokens_in") or 0) + int(summary.get("tokens_out") or 0)


def _answers(summary: dict) -> dict:
    return {r["item"]: r.get("answer") for r in summary.get("results") or []}


def _stable_answer(value: Any) -> str:
    if isinstance(value, dict):
        import json
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def majority_vote(runs: list[dict]) -> dict:
    """Pick the majority answer per item and rebuild pair scores from those rows."""
    if not runs:
        raise ValueError("no repeat runs to vote on")
    if not any(summary.get("results") for summary in runs):
        voted = dict(runs[-1])
        voted["repeats"] = len(runs)
        voted["repeat_agreement"] = _answers(runs[0]) == _answers(runs[-1]) if len(runs) > 1 else True
        voted["majority_vote"] = False
        return voted
    items = []
    seen = set()
    for summary in runs:
        for row in summary.get("results") or []:
            if row["item"] not in seen:
                seen.add(row["item"])
                items.append(row["item"])
    voted_results = []
    disagreements = 0
    for item in items:
        rows = []
        for summary in runs:
            for row in summary.get("results") or []:
                if row["item"] == item:
                    rows.append(row)
                    break
        counts: dict[str, int] = {}
        for row in rows:
            key = _stable_answer(row.get("answer"))
            counts[key] = counts.get(key, 0) + 1
        if len(counts) > 1:
            disagreements += 1
        winner_key = max(counts, key=lambda k: (counts[k], k == _stable_answer(rows[0].get("answer"))))
        chosen = next(row for row in rows if _stable_answer(row.get("answer")) == winner_key)
        voted_results.append(dict(chosen))
    cases = []
    for row in voted_results:
        cases.append({
            "id": row["item"],
            "pair": row.get("pair"),
            "expected": row.get("expected"),
            "relation": row.get("relation"),
            "matter": row.get("matter"),
            "gen": row.get("gen"),
            "failure_tag": row.get("failure_tag") or row.get("tag"),
        })
    report = pair_report(cases, voted_results)
    voted = dict(runs[-1])
    voted["results"] = voted_results
    voted["pairs"] = report["pairs"]
    voted["pair_consistency"] = report["pair_consistency"]
    voted["twin_consistency"] = report["pair_consistency"]
    voted["both_correct"] = report["both_correct"]
    voted["relation_consistent"] = report["relation_consistent"]
    voted["hold_pass"] = report["hold_pass"]
    voted["pair_consistency_ci"] = report["pair_consistency_ci"]
    voted["n_pairs"] = report["n_pairs"]
    voted["n_hold"] = report["n_hold"]
    voted["accuracy"] = sum(bool(r.get("correct")) for r in voted_results) / max(1, len(voted_results))
    voted["repeats"] = len(runs)
    voted["repeat_agreement"] = disagreements == 0
    voted["repeat_disagreements"] = disagreements
    voted["majority_vote"] = True
    voted["tokens_in"] = sum(int(r.get("tokens_in") or 0) for r in runs)
    voted["tokens_out"] = sum(int(r.get("tokens_out") or 0) for r in runs)
    voted["cost_tokens"] = voted["tokens_in"] + voted["tokens_out"]
    return voted


def adaptive_repeats(run_once: Callable[[int], dict], max_repeats: int = 4) -> dict:
    """Run twice; further runs only when answers disagree. Majority vote per item."""
    runs = [run_once(0), run_once(1)]
    if _answers(runs[0]) != _answers(runs[1]) and max_repeats > 2:
        for i in range(2, max_repeats):
            runs.append(run_once(i))
            votes: dict[str, list] = {}
            disagree = False
            for summary in runs:
                for item, ans in _answers(summary).items():
                    votes.setdefault(item, []).append(ans)
            for item, vals in votes.items():
                keys = [_stable_answer(v) for v in vals]
                if len(set(keys)) > 1 and keys.count(max(set(keys), key=keys.count)) <= len(keys) / 2:
                    disagree = True
            if not disagree:
                break
    return majority_vote(runs)


def screen_framing(summary: dict, min_frame: float) -> tuple[bool, str]:
    if min_frame <= 0:
        return True, "framing screen disabled (0.0)"
    frame = (summary.get("by_node") or {}).get("frame")
    if frame is None:
        # fall back to pair consistency as a cheap screen when framing is not reported
        score = summary.get("pair_consistency")
        if score is None:
            return True, "no framing score; kept"
        if score < min_frame:
            return False, f"screen score {score:.2f} below {min_frame:.2f}"
        return True, f"screen score {score:.2f}"
    if frame < min_frame:
        return False, f"framing {frame:.2f} below {min_frame:.2f}"
    return True, f"framing {frame:.2f}"


def run_selection(
    *,
    candidates: list[dict],
    rule: dict,
    run_fn: Callable[[str, str, dict], dict],
    log_path: Path | None = None,
    offline: bool = False,
    provenance: dict | None = None,
) -> dict:
    slog = SelectionLog()
    funnel = {"stage0": [], "stage1": [], "stage2": [], "drops": []}
    arms_plan = rule.get("plan_arms") or ["fixed_plan"]
    min_frame = float(rule.get("framing_screen", 0.0))
    alpha = float(rule.get("significance_alpha", 0.05))
    candidates = sorted(candidates, key=lambda c: c["id"])
    stage0_rule = dict(rule.get("stage0") or {})
    oracle_min = float(stage0_rule.get("oracle_min", 0.99))
    bait_max = float(stage0_rule.get("bait_max", 0.2))

    # Stage 0: free scripted checks
    stage0 = {}
    for spec in ("scripted:oracle", "scripted:bait"):
        summary = run_fn(spec, "direct", {"ranking": True, "include_reasoning": False, "stage": 0})
        slog.spend(summary)
        stage0[spec] = summary
        funnel["stage0"].append({"agent": spec, "pair_consistency": summary.get("pair_consistency"), "kept": True})
        slog.add(stage=0, agent=spec, decision="ran", reason="pipeline check")
    oracle_score = stage0["scripted:oracle"].get("pair_consistency") or 0
    bait_score = stage0["scripted:bait"].get("pair_consistency")
    if bait_score is None:
        bait_score = 1
    oracle_ok = oracle_score >= oracle_min
    bait_ok = bait_score <= bait_max
    evidence = {"oracle": oracle_score, "bait": bait_score, "oracle_min": oracle_min, "bait_max": bait_max}
    if not oracle_ok or not bait_ok:
        slog.add(stage=0, decision="fail", reason="oracle/bait pipeline check failed", evidence=evidence)
    else:
        slog.add(stage=0, decision="pass", reason="oracle/bait pipeline check passed", evidence=evidence)

    # Stage 1: every candidate, direct, once (adaptive repeats)
    stage1 = []
    for cand in candidates:
        spec = cand["id"]
        def once(rep: int, spec=spec):
            return run_fn(spec, "direct", {"ranking": True, "include_reasoning": False, "stage": 1, "repeat": rep})
        summary = adaptive_repeats(once, max_repeats=int(rule.get("max_repeats", 4)))
        slog.spend(summary)
        row = {**summary, "price": cand.get("price", 0), "tier": cand.get("tier"), "lab": cand.get("lab")}
        stage1.append(row)
        funnel["stage1"].append({
            "agent": spec,
            "pair_consistency": summary.get("pair_consistency"),
            "pair_consistency_ci": summary.get("pair_consistency_ci"),
            "cost_tokens": summary.get("cost_tokens") or ((summary.get("tokens_in") or 0) + (summary.get("tokens_out") or 0)),
            "price": cand.get("price", 0),
            "kept": True,
        })
        slog.add(stage=1, agent=spec, decision="ran", reason="direct arm",
                 evidence={"pair_consistency": summary.get("pair_consistency"), "repeats": summary.get("repeats"),
                           "p_note": "repeats are fresh runs; majority vote is applied per item"})

    stage1.sort(key=lambda r: r["agent"])
    best = sorted(stage1, key=lambda r: (-(r.get("pair_consistency") or 0), r["agent"]))[0]
    finalists = []
    for row in stage1:
        worse, ev = clearly_worse(row, best, alpha)
        if worse:
            drop = {"agent": row["agent"], "stage": 1, "reason": "clearly worse than the best on a clustered paired test",
                    "evidence": ev, "tokens_so_far": slog.tokens}
            funnel["drops"].append(drop)
            slog.add(decision="drop", **drop)
        else:
            finalists.append(row)
            slog.add(stage=1, agent=row["agent"], decision="keep", reason="not clearly worse than the best", evidence=ev)

    # Stage 2: plan arms for finalists, framing screen first
    stage2 = []
    for row in finalists:
        spec = row["agent"]
        screen = run_fn(spec, arms_plan[0], {"ranking": True, "include_reasoning": False, "stage": 2, "screen": "framing"})
        slog.spend(screen)
        keep, why = screen_framing(screen, min_frame)
        if not keep:
            drop = {"agent": spec, "stage": 2, "reason": why, "evidence": {"screen": screen.get("pair_consistency")},
                    "tokens_so_far": slog.tokens}
            funnel["drops"].append(drop)
            slog.add(decision="drop", **drop)
            continue
        plan_summary = screen
        for arm in arms_plan:
            if arm == arms_plan[0]:
                continue
            plan_summary = run_fn(spec, arm, {"ranking": True, "include_reasoning": False, "stage": 2})
            slog.spend(plan_summary)
        chosen = dict(plan_summary)
        chosen["price"] = row.get("price", 0)
        chosen["direct_pair_consistency"] = row.get("pair_consistency")
        stage2.append(chosen)
        funnel["stage2"].append({"agent": spec, "pair_consistency": chosen.get("pair_consistency"), "kept": True, "screen": why})
        slog.add(stage=2, agent=spec, decision="keep", reason=why)

    stage2.sort(key=lambda r: r["agent"])
    funnel["stage1"].sort(key=lambda r: r["agent"])
    funnel["stage2"].sort(key=lambda r: r["agent"])
    funnel["drops"].sort(key=lambda r: (r.get("stage") or 0, r.get("agent") or ""))
    pool = stage2 or finalists
    pick = pick_winner(pool, rule)
    naive_tokens = slog.tokens  # actual spend
    # everything: each candidate × (direct + plan arms) × 2 repeats, plus stage 0
    n_items_tokens = 0
    if stage1:
        per = (stage1[0].get("tokens_in") or 0) + (stage1[0].get("tokens_out") or 0)
        n_items_tokens = per
    everything = n_items_tokens * max(1, len(candidates)) * (1 + len(arms_plan)) * 2
    record = {
        "offline": offline,
        "rule": rule,
        "candidates": candidates,
        "stage0": {k: {"pair_consistency": v.get("pair_consistency"), "accuracy": v.get("accuracy")} for k, v in stage0.items()},
        "stage1": [{
            "agent": r["agent"],
            "pair_consistency": r.get("pair_consistency"),
            "pair_consistency_ci": r.get("pair_consistency_ci"),
            "both_correct": r.get("both_correct"),
            "relation_consistent": r.get("relation_consistent"),
            "hold_pass": r.get("hold_pass"),
            "price": r.get("price"),
            "tokens_in": r.get("tokens_in"),
            "tokens_out": r.get("tokens_out"),
            "cost_tokens": r.get("cost_tokens") or ((r.get("tokens_in") or 0) + (r.get("tokens_out") or 0)),
        } for r in stage1],
        "stage2": [{"agent": r["agent"], "arm": r.get("arm"), "pair_consistency": r.get("pair_consistency"),
                    "pair_consistency_ci": r.get("pair_consistency_ci")} for r in stage2],
        "funnel": funnel,
        "head_to_head": _grid(stage1, alpha=alpha),
        "significance_alpha": alpha,
        **(provenance or {}),
        "pick": {
            "agent": pick["winner"]["agent"],
            "arm": pick["winner"].get("arm") or "direct",
            "pair_consistency": pick["winner"].get("pair_consistency"),
            "pair_consistency_ci": pick["winner"].get("pair_consistency_ci"),
            "price": pick["winner"].get("price"),
            "outcome": pick["outcome"],
            "tied": pick["tied"],
            "eligible": pick["eligible"],
            "drops": pick["drops"],
            "rule": rule,
        },
        "decisions": slog.events,
        "spend": {"tokens": slog.tokens, "if_ran_everything": everything, "saved": max(0, everything - slog.tokens)},
        "summaries": {"stage1": stage1, "stage2": stage2},
    }
    if log_path:
        write_json(log_path, record)
    return record


def _grid(stage1: list[dict], alpha: float = 0.05) -> list[dict]:
    ordered = sorted(stage1, key=lambda r: r["agent"])
    grid = []
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            left, right = (a, b) if a["agent"] <= b["agent"] else (b, a)
            grid.append(paired_evidence(left, right, alpha=alpha))
    return grid
