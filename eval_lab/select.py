"""Staged model selection. The rule is written in config before the run.

Stage 0: scripted oracle and bait.
Stage 1: every candidate runs the direct arm once.
Stage 2: only finalists get plan arms.
The pick is made over every finalist's direct and plan arm results.
Repeats are adaptive. Head-to-head uses only pairs where one model is right
and the other wrong. Tied is a valid outcome.
"""
from __future__ import annotations

from typing import Any, Callable

from .log import write_json
from .pairs import _stable, majority_vote
from pathlib import Path


DEFAULT_CANDIDATES = [
    {"id": "anthropic:claude-opus-5-5", "tier": "top", "lab": "anthropic", "price_in": 4.0, "price_out": 20.0},
    {"id": "anthropic:claude-haiku-5-5", "tier": "cheap", "lab": "anthropic", "price_in": 0.1, "price_out": 0.5},
    {"id": "gemini:gemini-3.1-pro-preview", "tier": "top", "lab": "gemini", "price_in": 2.0, "price_out": 12.0},
    {"id": "gemini:gemini-3.1-flash-lite", "tier": "cheap", "lab": "gemini", "price_in": 0.25, "price_out": 1.5},
    {"id": "openai:gpt-5.5", "tier": "top", "lab": "openai", "price_in": 5.0, "price_out": 30.0},
    {"id": "openai:gpt-5.4-mini", "tier": "cheap", "lab": "openai", "price_in": 0.75, "price_out": 4.5},
    {"id": "ollama:qwen3:8b", "tier": "local", "lab": "ollama", "price": 0.0},
]

OFFLINE_CANDIDATES = [
    {"id": "scripted:oracle", "tier": "top", "lab": "scripted", "price": 0.0},
    {"id": "scripted:partial", "tier": "cheap", "lab": "scripted", "price": 0.0},
    {"id": "scripted:bait", "tier": "cheap", "lab": "scripted", "price": 0.0},
]


def _tokens(summary: dict) -> int:
    return int(summary.get("tokens_in") or 0) + int(summary.get("tokens_out") or 0)


def _label(row: dict) -> str:
    return f"{row['agent']} / {row.get('arm') or 'direct'}"


def _cost_order(row: dict) -> tuple:
    """Break equal price and score by tokens used, then prefer the direct arm."""
    arm = row.get("arm") or "direct"
    return (_tokens(row), arm != "direct", row["agent"], arm)


def pair_map(summary: dict) -> dict[str, bool]:
    return {p["pair"]: bool(p.get("consistent")) for p in summary.get("pairs") or [] if p.get("pair")}


def paired_evidence(a: dict, b: dict) -> dict:
    """Count only pairs where one model is right and the other wrong."""
    pa, pb = pair_map(a), pair_map(b)
    wins = losses = ties = 0
    diffs = []
    for pair in sorted(set(pa) | set(pb)):
        if pair not in pa or pair not in pb:
            continue
        if pa[pair] == pb[pair]:
            ties += 1
            continue
        if pa[pair] and not pb[pair]:
            wins += 1
            diffs.append({"pair": pair, "winner": a["agent"], "loser": b["agent"]})
        else:
            losses += 1
            diffs.append({"pair": pair, "winner": b["agent"], "loser": a["agent"]})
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
        "a_arm": a.get("arm") or "direct",
        "b_arm": b.get("arm") or "direct",
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "margin": wins - losses,
        "outcome": outcome,
        "differing_pairs": diffs,
        "decided": outcome != "tied",
    }


def clearly_worse(candidate: dict, best: dict, margin: int) -> tuple[bool, dict]:
    ev = paired_evidence(best, candidate)
    # best vs candidate: wins = best better. Candidate is clearly worse when
    # best wins by more than the configured pair margin.
    worse = ev["wins"] - ev["losses"] > margin
    return worse, ev


def pick_winner(finalists: list[dict], rule: dict) -> dict:
    """Cheapest model and arm whose pair consistency is not clearly worse than the best."""
    if not finalists:
        raise ValueError("no finalists to pick from")
    metric = rule.get("metric", "pair_consistency")
    margin = int(rule.get("pair_margin", 2))
    ranked = sorted(finalists, key=lambda r: (-(r.get(metric) or 0), r.get("price", 0), *_cost_order(r)))
    best = ranked[0]
    eligible = []
    drops = []
    for row in ranked:
        worse, ev = clearly_worse(row, best, margin)
        if worse:
            drops.append({
                "agent": row["agent"],
                "arm": row.get("arm") or "direct",
                "reason": "pair consistency clearly worse than the best",
                "evidence": ev,
            })
        else:
            eligible.append(row)
    eligible.sort(key=lambda r: (r.get("price", 0), -(r.get(metric) or 0), *_cost_order(r)))
    winner = eligible[0]
    tied = [_label(r) for r in eligible if abs((r.get(metric) or 0) - (winner.get(metric) or 0)) < 1e-9]
    return {
        "winner": winner,
        "best": best,
        "eligible": [_label(r) for r in eligible],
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
        self.tokens += summary.get("repeat_tokens", _tokens(summary))


def adaptive_repeats(run_once: Callable[[int], dict], max_repeats: int = 4) -> dict:
    """Run twice; further runs only when answers disagree. Majority vote per item."""
    runs = [run_once(0), run_once(1)]

    def answers(summary):
        return {r["item"]: _stable(r.get("answer")) for r in summary.get("results") or []}

    def undecided() -> bool:
        votes: dict[str, list[str]] = {}
        for summary in runs:
            for item, ans in answers(summary).items():
                votes.setdefault(item, []).append(ans)
        return any(max(map(vals.count, vals)) <= len(vals) / 2 for vals in votes.values())

    agree = answers(runs[0]) == answers(runs[1])
    while undecided() and len(runs) < max_repeats:
        runs.append(run_once(len(runs)))
    merged = dict(runs[-1]) if agree else majority_vote(runs)
    merged["repeats"] = len(runs)
    merged["repeat_agreement"] = agree
    # tokens_in/tokens_out stay per run; this is what all the repeats used.
    merged["repeat_tokens"] = sum(_tokens(r) for r in runs)
    return merged


def screen_framing(summary: dict, min_frame: float) -> tuple[bool, str]:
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
    pair_margin = int(rule.get("pair_margin", 2))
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
        # Stop before any paid model runs: scores from a broken harness mean nothing.
        raise ValueError(
            f"harness check failed before any candidate ran: oracle scored {oracle_score} (needs {oracle_min} or more), "
            f"bait scored {bait_score} (needs {bait_max} or less). Fix the cases or the connector first.")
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
        funnel["stage1"].append({"agent": spec, "pair_consistency": summary.get("pair_consistency"), "kept": True})
        slog.add(stage=1, agent=spec, decision="ran", reason="direct arm",
                 evidence={"pair_consistency": summary.get("pair_consistency"), "repeats": summary.get("repeats")})

    stage1.sort(key=lambda r: r["agent"])
    best = sorted(stage1, key=lambda r: (-(r.get("pair_consistency") or 0), r["agent"]))[0]
    finalists = []
    for row in stage1:
        worse, ev = clearly_worse(row, best, pair_margin)
        if worse:
            drop = {"agent": row["agent"], "stage": 1, "reason": "clearly worse than the best on differing pairs",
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
            drop = {"agent": spec, "stage": 2, "reason": f"plan arms skipped, direct result kept: {why}", "evidence": {"screen": screen.get("pair_consistency")},
                    "tokens_so_far": slog.tokens}
            funnel["drops"].append(drop)
            slog.add(decision="drop", **drop)
            continue
        plan_summaries = [screen]
        for arm in arms_plan[1:]:
            plan_summary = run_fn(spec, arm, {"ranking": True, "include_reasoning": False, "stage": 2})
            slog.spend(plan_summary)
            plan_summaries.append(plan_summary)
        for plan_summary in plan_summaries:
            chosen = dict(plan_summary)
            chosen["price"] = row.get("price", 0)
            chosen["direct_pair_consistency"] = row.get("pair_consistency")
            stage2.append(chosen)
            funnel["stage2"].append({"agent": spec, "arm": chosen.get("arm"), "pair_consistency": chosen.get("pair_consistency"),
                                     "kept": True, "screen": why})
        slog.add(stage=2, agent=spec, decision="keep", reason=why)

    stage2.sort(key=lambda r: (r["agent"], r.get("arm") or ""))
    funnel["stage1"].sort(key=lambda r: r["agent"])
    funnel["stage2"].sort(key=lambda r: (r["agent"], r.get("arm") or ""))
    funnel["drops"].sort(key=lambda r: (r.get("stage") or 0, r.get("agent") or ""))
    # Direct competes with the plan arms. If direct was itself re-run as a
    # stage 2 arm, that result stands in for the stage 1 one.
    rerun = {r["agent"] for r in stage2 if (r.get("arm") or "direct") == "direct"}
    pool = stage2 + [r for r in finalists if r["agent"] not in rerun]
    pick = pick_winner(pool, rule)
    # everything: each candidate × (direct + plan arms) × 2 repeats, plus stage 0.
    # An estimate: it prices every arm at the candidate's direct-arm tokens.
    everything = sum(map(_tokens, stage0.values())) + sum(map(_tokens, stage1)) * (1 + len(arms_plan)) * 2
    record = {
        "offline": offline,
        "rule": rule,
        "candidates": candidates,
        "stage0": {k: {"pair_consistency": v.get("pair_consistency"), "accuracy": v.get("accuracy")} for k, v in stage0.items()},
        "stage1": [{"agent": r["agent"], "pair_consistency": r.get("pair_consistency"), "price": r.get("price")} for r in stage1],
        "stage2": [{"agent": r["agent"], "arm": r.get("arm"), "pair_consistency": r.get("pair_consistency")} for r in stage2],
        "funnel": funnel,
        "head_to_head": _grid(stage1),
        **(provenance or {}),
        "pick": {
            "agent": pick["winner"]["agent"],
            "arm": pick["winner"].get("arm") or "direct",
            "pair_consistency": pick["winner"].get("pair_consistency"),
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


def _grid(stage1: list[dict]) -> list[dict]:
    ordered = sorted(stage1, key=lambda r: r["agent"])
    grid = []
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            left, right = (a, b) if a["agent"] <= b["agent"] else (b, a)
            grid.append(paired_evidence(left, right))
    return grid
