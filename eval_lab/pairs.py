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
    relation = expected_relation(members)
    got = []
    all_correct = True
    for item in members:
        row = results_by_id.get(item["id"]) or {}
        all_correct = all_correct and bool(row.get("correct"))
        got.append(row.get("answer"))
    if relation == "flip":
        relation_ok = len({_stable(a) for a in got}) > 1
    else:
        relation_ok = len({_stable(a) for a in got}) <= 1
    return {
        "pair": members[0].get("pair"),
        "relation": relation,
        "both_correct": all_correct,
        "relation_ok": relation_ok,
        "consistent": all_correct and relation_ok,
        "answers": got,
        "edit": next((m.get("edit") for m in members if m.get("edit")), None),
        "gen": members[0].get("gen"),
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
