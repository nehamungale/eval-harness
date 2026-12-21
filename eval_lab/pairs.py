"""Perturbation pairs: change one input, check the answer flips or holds."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from .stats import clustered_wilson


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
    relation = expected_relation(members)
    got = []
    all_correct = True
    tags = []
    for item in members:
        row = results_by_id.get(item["id"]) or {}
        all_correct = all_correct and bool(row.get("correct"))
        got.append(row.get("answer"))
        tag = row.get("tag") or row.get("failure_tag") or item.get("failure_tag")
        if tag and not row.get("correct"):
            tags.append(tag)
    if relation == "flip":
        relation_ok = len({_stable(a) for a in got}) > 1
    else:
        relation_ok = len({_stable(a) for a in got}) <= 1
    matter = next((m.get("matter") or m.get("group") for m in members if m.get("matter") or m.get("group")), None)
    return {
        "pair": members[0].get("pair"),
        "relation": relation,
        "both_correct": all_correct,
        "relation_ok": relation_ok,
        "consistent": all_correct and relation_ok,
        "answers": got,
        "edit": next((m.get("edit") for m in members if m.get("edit")), None),
        "gen": members[0].get("gen"),
        "matter": matter,
        "failure_tags": tags,
        "members": [m["id"] for m in members],
    }


def score_pairs(items: list[dict], results: list[dict], pair_key: str = "pair") -> list[dict]:
    by_id = {r["item"]: r for r in results}
    scored = []
    for members in group_pairs(items, pair_key).values():
        if len(members) < 2:
            continue
        scored.append(pair_success(members, by_id))
    return scored


def pair_consistency(items: list[dict], results: list[dict], pair_key: str = "pair") -> float | None:
    scored = score_pairs(items, results, pair_key)
    if not scored:
        return None
    return sum(bool(p["consistent"]) for p in scored) / len(scored)


def pair_report(items: list[dict], results: list[dict], pair_key: str = "pair") -> dict:
    """Headline pair scores plus both-correct, relation-consistent, hold share, and CI."""
    pairs = score_pairs(items, results, pair_key)
    if not pairs:
        return {
            "pairs": [],
            "pair_consistency": None,
            "both_correct": None,
            "relation_consistent": None,
            "hold_pass": None,
            "n_pairs": 0,
            "n_hold": 0,
            "pair_consistency_ci": clustered_wilson([]),
        }
    n = len(pairs)
    hold = [p for p in pairs if p.get("relation") == "hold"]
    ci = clustered_wilson((bool(p["consistent"]), p.get("matter") or p.get("pair")) for p in pairs)
    return {
        "pairs": pairs,
        "pair_consistency": sum(bool(p["consistent"]) for p in pairs) / n,
        "both_correct": sum(bool(p["both_correct"]) for p in pairs) / n,
        "relation_consistent": sum(bool(p["relation_ok"]) for p in pairs) / n,
        "hold_pass": (sum(bool(p["consistent"]) for p in hold) / len(hold)) if hold else None,
        "n_pairs": n,
        "n_hold": len(hold),
        "pair_consistency_ci": ci,
    }
