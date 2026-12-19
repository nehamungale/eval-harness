"""Run one model/arm over a dataset through Inspect, calling into the host."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone

from inspect_ai import eval as inspect_eval

from . import __version__
from .binding import Binding
from .cache import ResultCache, cache_key
from .config import LabConfig
from .inspect_task import make_task
from .log import EventLog, write_json
from .pairs import group_pairs, pair_consistency, pair_success


def plan_hash(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, default=str).encode()).hexdigest()[:12]


def versions() -> dict:
    import inspect_ai
    return {
        "eval_lab": __version__,
        "inspect_ai": getattr(inspect_ai, "__version__", "unknown"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def group_by_matter(cases: list[dict]) -> list[dict]:
    """Keep items that share a matter together so the matter text is a fixed prefix."""
    return sorted(cases, key=lambda c: (str(c.get("matter") or c.get("group") or ""), str(c.get("id"))))


def filter_cases(cases: list[dict], pattern: str | None, limit: int | None, split: str | None) -> list[dict]:
    import fnmatch
    out = []
    for case in cases:
        if pattern and pattern != "*" and not fnmatch.fnmatch(case["id"], pattern):
            continue
        if split and split != "all" and case.get("split") and case.get("split") != split:
            continue
        out.append(case)
    if limit:
        out = out[:limit]
    return out


def run_arm(
    cfg: LabConfig,
    binding: Binding,
    *,
    agent_spec: str,
    arm: str,
    cases: list[dict],
    settings: dict | None = None,
    use_inspect: bool = True,
    cache: ResultCache | None = None,
) -> dict:
    settings = dict(settings or {})
    settings.setdefault("seed", cfg.seed)
    settings.setdefault("include_reasoning", False if settings.get("ranking") else True)
    settings.setdefault("temperature", 0)
    plan = binding.load_plan(arm)
    phash = plan_hash(plan)
    cases = group_by_matter(cases)
    cache = cache or ResultCache(cfg.cache_dir)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + f"-{agent_spec.replace(':', '_').replace('/', '_')}-{arm}"
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    log = EventLog(cfg.runs_dir / f"{run_id}.jsonl")
    log(
        "run_start",
        run=run_id,
        agent=agent_spec,
        arm=arm,
        plan=plan,
        plan_hash=phash,
        n_items=len(cases),
        seed=settings.get("seed"),
        settings=settings,
        versions=versions(),
        config=str(cfg.path),
        host=str(cfg.host_path) if cfg.host_path else None,
    )

    collected: dict[str, dict] = {}
    tokens_in = tokens_out = 0
    t0 = time.time()

    def execute_case(case: dict) -> dict:
        nonlocal tokens_in, tokens_out
        parts = binding.prompt_parts(case, include_reasoning=bool(settings.get("include_reasoning")))
        prompt = json.dumps(parts, sort_keys=True, default=str)
        key = cache_key(agent_spec, prompt, settings, phash, extra={"item": case["id"], "arm": arm})
        cached = cache.get(key)
        if cached:
            log("cache_hit", item=case["id"], key=key[:12])
            return cached
        agent = binding.make_agent(agent_spec)
        result = binding.run_case(case, agent=agent, plan=plan, settings=settings)
        output = result.get("output") or {}
        extra = result.get("extra") or {}
        graded = binding.grade(case, output, extra)
        usage = result.get("usage") or {}
        tokens_in += int(usage.get("in") or 0)
        tokens_out += int(usage.get("out") or 0)
        row = {
            "item": case["id"],
            "pair": case.get("pair"),
            "gen": case.get("gen"),
            "variant": case.get("variant"),
            "matter": case.get("matter"),
            **graded,
            "usage": usage,
            "output": output,
        }
        cache.set(key, row)
        log("item_end", **{k: v for k, v in row.items() if k != "output"})
        return row

    if use_inspect:
        def on_result(row: dict) -> None:
            case_id = row["item"]
            case = next(c for c in cases if c["id"] == case_id)
            parts = binding.prompt_parts(case, include_reasoning=bool(settings.get("include_reasoning")))
            prompt = json.dumps(parts, sort_keys=True, default=str)
            key = cache_key(agent_spec, prompt, settings, phash, extra={"item": case["id"], "arm": arm})
            cache.set(key, row)

        missing = []
        for case in cases:
            parts = binding.prompt_parts(case, include_reasoning=bool(settings.get("include_reasoning")))
            prompt = json.dumps(parts, sort_keys=True, default=str)
            key = cache_key(agent_spec, prompt, settings, phash, extra={"item": case["id"], "arm": arm})
            if cache.get(key) is None:
                missing.append(case)
        if missing:
            task = make_task(binding, missing, agent_spec, arm, settings, on_result=on_result)
            inspect_eval(
                task,
                model=None,
                display="none",
                log_dir=str(cfg.inspect_log_dir),
                cache=True,
            )

    results = []
    for case in cases:
        row = execute_case(case)
        collected[case["id"]] = row
        results.append(row)
        usage = row.get("usage") or {}
        # tokens already counted on cache miss inside execute_case; cached inspect rows still need counting once
        if row.get("_counted"):
            pass

    # Recount tokens from results so inspect-populated cache rows are included.
    tokens_in = sum(int((r.get("usage") or {}).get("in") or 0) for r in results)
    tokens_out = sum(int((r.get("usage") or {}).get("out") or 0) for r in results)

    pairs = []
    for members in group_pairs(cases).values():
        if len(members) >= 2:
            pairs.append(pair_success(members, collected))
    twin = pair_consistency(cases, results)
    by_gen: dict[str, list[bool]] = {}
    by_node: dict[str, list[bool]] = {}
    for row in results:
        by_gen.setdefault(row.get("gen") or "unknown", []).append(bool(row.get("correct")))
        extra = row.get("extra") or {}
        if "frame_ok" in extra:
            by_node.setdefault("frame", []).append(bool(extra.get("frame_ok")))
    summary = {
        "run_id": run_id,
        "agent": agent_spec,
        "arm": arm,
        "plan_hash": phash,
        "n_items": len(results),
        "accuracy": sum(bool(r.get("correct")) for r in results) / max(1, len(results)),
        "pair_consistency": twin,
        "twin_consistency": twin,
        "by_gen": {k: sum(v) / len(v) for k, v in by_gen.items()},
        "by_node": {k: sum(v) / len(v) for k, v in by_node.items()},
        "pairs": pairs,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "seconds": round(time.time() - t0, 3),
        "seed": settings.get("seed"),
        "settings": settings,
        "versions": versions(),
        "results": results,
        "config": str(cfg.path),
    }
    log("run_end", accuracy=summary["accuracy"], pair_consistency=twin, n_items=summary["n_items"])
    log.close()
    write_json(cfg.runs_dir / f"{run_id}.summary.json", summary)
    return summary
