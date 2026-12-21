"""A regression set that grows from failed items and pairs."""
from __future__ import annotations

import json
from pathlib import Path

from .config import LabConfig


def regressions_path(cfg: LabConfig) -> Path:
    return cfg.workdir / "regressions.json"


def load_regressions(cfg: LabConfig) -> dict:
    path = regressions_path(cfg)
    if not path.exists():
        return {"items": [], "pairs": []}
    data = json.loads(path.read_text())
    data.setdefault("items", [])
    data.setdefault("pairs", [])
    return data


def save_regressions(cfg: LabConfig, data: dict) -> None:
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    regressions_path(cfg).write_text(json.dumps(data, indent=2, default=str))


def _item_key(row: dict) -> str:
    return str(row.get("id") or row.get("item"))


def add_failures(cfg: LabConfig, summary: dict, *, source: str | None = None) -> dict:
    """Append failed items and pairs, keeping the first failure_tag."""
    data = load_regressions(cfg)
    items_by_id = {_item_key(row): row for row in data["items"]}
    pairs_by_id = {str(row.get("pair")): row for row in data["pairs"] if row.get("pair")}
    run_id = source or summary.get("run_id")
    for row in summary.get("results") or []:
        if row.get("correct"):
            continue
        key = str(row.get("item"))
        if key in items_by_id:
            continue
        items_by_id[key] = {
            "id": key,
            "pair": row.get("pair"),
            "gen": row.get("gen"),
            "matter": row.get("matter"),
            "failure_tag": row.get("tag") or row.get("failure_tag") or row.get("gen") or "failed",
            "added_from": run_id,
        }
    for pair in summary.get("pairs") or []:
        if pair.get("consistent"):
            continue
        key = str(pair.get("pair"))
        if not key or key in pairs_by_id:
            continue
        tags = pair.get("failure_tags") or []
        pairs_by_id[key] = {
            "pair": key,
            "gen": pair.get("gen"),
            "matter": pair.get("matter"),
            "relation": pair.get("relation"),
            "failure_tag": tags[0] if tags else (pair.get("gen") or "pair_inconsistent"),
            "members": pair.get("members") or [],
            "added_from": run_id,
        }
    data["items"] = [items_by_id[k] for k in sorted(items_by_id)]
    data["pairs"] = [pairs_by_id[k] for k in sorted(pairs_by_id)]
    save_regressions(cfg, data)
    return data


def regression_cases(cases: list[dict], data: dict) -> list[dict]:
    wanted = {str(row.get("id")) for row in data.get("items") or []}
    for pair in data.get("pairs") or []:
        wanted.update(str(m) for m in pair.get("members") or [])
        pid = pair.get("pair")
        if pid:
            wanted.update(c["id"] for c in cases if str(c.get("pair")) == str(pid))
    return [c for c in cases if c["id"] in wanted]


def score_by_tag(summary: dict, data: dict) -> dict:
    tags: dict[str, list[bool]] = {}
    by_id = {r["item"]: r for r in summary.get("results") or []}
    for item in data.get("items") or []:
        row = by_id.get(item["id"])
        if row is None:
            continue
        tag = item.get("failure_tag") or "failed"
        tags.setdefault(tag, []).append(bool(row.get("correct")))
    return {tag: {"score": sum(vals) / len(vals), "n": len(vals), "passed": sum(vals)} for tag, vals in tags.items()}
