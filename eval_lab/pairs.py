"""Perturbation pairs: change one input, check the answer flips or holds."""
from __future__ import annotations

from collections import defaultdict
from typing import Any


def group_pairs(items: list[dict], pair_key: str = "pair") -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        pid = item.get(pair_key)
        if pid:
            groups[str(pid)].append(item)
    return dict(groups)


def _stable(value: Any) -> str:
    if isinstance(value, dict):
        import json
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def expected_relation(members: list[dict]) -> str:
    """flip if gold answers differ, hold if they match. Hosts may set relation=preserve."""
    declared = {str(m.get("relation") or "").lower() for m in members}
    if declared & {"preserve", "hold"}:
        return "hold"
    if "flip" in declared:
        return "flip"
    answers = [_stable(m.get("expected")) for m in members]
    if len(set(answers)) <= 1:
        return "hold"
    return "flip"


def pair_success(members: list[dict], results_by_id: dict[str, dict]) -> dict[str, Any]:
    """A pair scores only when every member is right and the answers flip or hold as gold does."""
    rows = [results_by_id.get(item["id"]) or {} for item in members]
    return {
        "pair": members[0].get("pair"),
        "relation": expected_relation(members),
        **score_rows(expected_relation(members), rows),
        "edit": next((m.get("edit") for m in members if m.get("edit")), None),
        "gen": members[0].get("gen"),
    }


def score_rows(relation: str, rows: list[dict]) -> dict[str, Any]:
    """Score one pair from its graded rows, given whether gold flips or holds."""
    got = [row.get("answer") for row in rows]
    all_correct = all(bool(row.get("correct")) for row in rows)
    if relation == "flip":
        relation_ok = len({_stable(a) for a in got}) > 1
    else:
        relation_ok = len({_stable(a) for a in got}) <= 1
    return {
        "both_correct": all_correct,
        "relation_ok": relation_ok,
        "consistent": all_correct and relation_ok,
        "answers": got,
    }


def pair_consistency(items: list[dict], results: list[dict], pair_key: str = "pair") -> float | None:
    by_id = {r["item"]: r for r in results}
    groups = group_pairs(items, pair_key)
    scored = []
    for members in groups.values():
        if len(members) < 2:
            continue
        scored.append(pair_success(members, by_id)["consistent"])
    if not scored:
        return None
    return sum(scored) / len(scored)


def item_scores(results: list[dict]) -> dict[str, Any]:
    """Scores that need only the graded rows: accuracy, per generator, per plan node, per stage.

    first_fault counts, over wrong answers only, the earliest stage that was wrong.
    "none flagged" means every graded stage was right and the answer still was not.
    """
    by_gen: dict[str, list[bool]] = defaultdict(list)
    by_node: dict[str, list[bool]] = defaultdict(list)
    by_stage: dict[str, list[bool]] = defaultdict(list)
    first_fault: dict[str, int] = defaultdict(int)
    stage_usage: dict[str, dict[str, int]] = defaultdict(lambda: {"in": 0, "out": 0})
    for row in results:
        by_gen[row.get("gen") or "unknown"].append(bool(row.get("correct")))
        extra = row.get("extra") or {}
        if "frame_ok" in extra:
            by_node["frame"].append(bool(extra.get("frame_ok")))
        stage_ok = row.get("stage_ok") or {}
        for stage, ok in stage_ok.items():
            by_stage[stage].append(ok)
        if stage_ok and not row.get("correct"):
            first_fault[next((s for s, ok in stage_ok.items() if not ok), "none flagged")] += 1
        for stage, used in (row.get("stage_usage") or {}).items():
            for key in ("in", "out"):
                stage_usage[stage][key] += used[key]
    return {
        "accuracy": sum(bool(r.get("correct")) for r in results) / max(1, len(results)),
        "by_gen": {k: sum(v) / len(v) for k, v in by_gen.items()},
        "by_node": {k: sum(v) / len(v) for k, v in by_node.items()},
        "by_stage": {k: sum(v) / len(v) for k, v in by_stage.items()},
        "first_fault": dict(first_fault),
        "stage_usage": dict(stage_usage),
    }


def majority_vote(runs: list[dict]) -> dict:
    """Merge repeat summaries: each item takes its most common answer, then rescore.

    A tie goes to the answer seen in the earliest run, whether or not it is right.
    """
    rows_by_item: dict[str, list[dict]] = defaultdict(list)
    for summary in runs:
        for row in summary.get("results") or []:
            rows_by_item[row["item"]].append(row)
    results = []
    for rows in rows_by_item.values():
        votes = [_stable(row.get("answer")) for row in rows]
        top = max(votes, key=votes.count)  # max keeps the first of equals
        results.append(rows[votes.index(top)])

    return rescore(runs[-1], results)


def rescore(summary: dict, results: list[dict]) -> dict:
    """The summary with its rows replaced and every score worked out again."""
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for row in results:
        by_pair[str(row.get("pair"))].append(row)
    merged = dict(summary)
    pairs = [
        {**p, **score_rows(p["relation"], by_pair[str(p["pair"])])}
        for p in merged.get("pairs") or []
    ]
    consistency = sum(p["consistent"] for p in pairs) / len(pairs) if pairs else None
    merged.update(
        results=results,
        pairs=pairs,
        pair_consistency=consistency,
        twin_consistency=consistency,
        **item_scores(results),
    )
    return merged


def repeat_until_decided(run_once, cases: list[dict], repeats: int, passes: int) -> dict:
    """Run each case up to `repeats` times. It counts as right once it is right `passes` times.

    A case stops early when more runs could not change the outcome. Each row
    gets right_runs: [times right, times run].
    """
    if not 1 <= passes <= repeats:
        raise ValueError(f"check.passes must be between 1 and check.repeats ({repeats}), not {passes}")
    rows: dict[str, list[dict]] = {c["id"]: [] for c in cases}
    first, todo, run_ids = None, cases, []
    for attempt in range(repeats):
        summary = run_once(todo, attempt)
        first = first or summary
        run_ids.append(summary["run_id"])
        for row in summary["results"]:
            rows[row["item"]].append(row)

        def undecided(case: dict) -> bool:
            right = sum(bool(r["correct"]) for r in rows[case["id"]])
            return right < passes <= right + repeats - attempt - 1
        todo = [c for c in todo if undecided(c)]
        if not todo:
            break
    results = []
    for tries in rows.values():
        right = sum(bool(r["correct"]) for r in tries)
        shown = next(r for r in tries if bool(r["correct"]) == (right >= passes))
        results.append({**shown, "right_runs": [right, len(tries)]})
    return {**rescore(first, results), "run_ids": run_ids}
