"""Run one model/arm over a dataset through Inspect, calling into the host."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from inspect_ai import eval as inspect_eval

from . import __version__
from .binding import Binding
from .cache import ResultCache, cache_key
from .config import LabConfig
from .inspect_task import make_task
from .log import EventLog, write_json
from .pairs import pair_report
from .providers import apply_sampling
from .provenance import (
    case_hash,
    dataset_hash,
    display_path,
    file_sha256,
    git_info,
    host_fingerprint,
    module_hash,
)
from .safety import contained_path, slug, validate_arm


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


def make_run_id(agent_spec: str, arm: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    return f"{stamp}-{slug(agent_spec)}-{slug(arm)}-{uuid.uuid4().hex[:8]}"


def _sampling_from_results(results: list[dict], settings: dict) -> dict:
    served = []
    temps = []
    seeds_sent = []
    for row in results:
        usage = row.get("usage") or {}
        if usage.get("served_model"):
            served.append(usage.get("served_model"))
        if usage.get("temperature") is not None:
            temps.append(usage.get("temperature"))
        if "seed_sent" in usage:
            seeds_sent.append(bool(usage.get("seed_sent")))
    served_model = served[0] if served and len(set(map(str, served))) == 1 else (served[0] if served else None)
    temperature = temps[0] if temps else settings.get("temperature")
    seed_sent = any(seeds_sent) if seeds_sent else False
    return {
        "served_model": served_model,
        "temperature": temperature,
        "seed_sent": seed_sent,
        "seed": settings.get("seed"),
    }


def _cache_extra(case: dict, arm: str, fingerprints: dict) -> dict:
    return {
        "item": case["id"],
        "arm": arm,
        "case": case_hash(case),
        "dataset": fingerprints["dataset"],
        "host": fingerprints["host"],
        "grader": fingerprints["grader"],
        "harness": fingerprints["harness"],
    }


def collect_fingerprints(cfg: LabConfig, binding: Binding, cases: list[dict]) -> dict:
    host = binding.host_info()
    host_path = host.get("path") or (str(cfg.host_path) if cfg.host_path else None)
    adapter = binding.adapter
    return {
        "dataset": dataset_hash(cases),
        "host": host_fingerprint(host_path).get("tree_hash") or host_fingerprint(host_path).get("commit"),
        "host_info": host,
        "grader": module_hash(adapter) if adapter is not None else None,
        "harness": __version__,
        "config": file_sha256(cfg.path),
        "git": {
            "harness": git_info(Path(__file__).resolve().parent.parent),
            "host": git_info(host_path),
        },
    }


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
    use_cache: bool = True,
) -> dict:
    arm = validate_arm(arm)
    settings = dict(settings or {})
    settings.setdefault("seed", cfg.seed)
    settings.setdefault("include_reasoning", False if settings.get("ranking") else True)
    settings.setdefault("temperature", 0)
    plan = binding.load_plan(arm)
    phash = plan_hash(plan)
    cases = group_by_matter(cases)
    fingerprints = collect_fingerprints(cfg, binding, cases)
    cache = cache or ResultCache(cfg.cache_dir)
    run_id = make_run_id(agent_spec, arm)
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = contained_path(cfg.runs_dir / f"{run_id}.jsonl", cfg.runs_dir)
    summary_path = contained_path(cfg.runs_dir / f"{run_id}.summary.json", cfg.runs_dir)
    log = EventLog(log_path)
    host_info = fingerprints["host_info"]
    provenance = {
        "config": display_path(cfg.path),
        "config_hash": fingerprints["config"],
        "dataset_hash": fingerprints["dataset"],
        "host": host_info.get("path"),
        "host_kind": host_info.get("kind"),
        "git": fingerprints["git"],
        "grader_hash": fingerprints["grader"],
    }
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
        **provenance,
    )

    tokens_in = tokens_out = 0
    t0 = time.time()

    def key_for(case: dict) -> str:
        parts = binding.prompt_parts(case, include_reasoning=bool(settings.get("include_reasoning")))
        prompt = json.dumps(parts, sort_keys=True, default=str)
        return cache_key(agent_spec, prompt, settings, phash, extra=_cache_extra(case, arm, fingerprints))

    def compute_case(case: dict) -> dict:
        nonlocal tokens_in, tokens_out
        agent = binding.make_agent(agent_spec)
        apply_sampling(agent, settings)
        result = binding.run_case(case, agent=agent, plan=plan, settings=settings)
        output = result.get("output") or {}
        extra = result.get("extra") or {}
        graded = binding.grade(case, output, extra)
        usage = dict(result.get("usage") or {})
        usage.setdefault("temperature", settings.get("temperature"))
        usage.setdefault("seed", settings.get("seed"))
        usage.setdefault("served_model", agent_spec)
        usage.setdefault("seed_sent", False)
        tokens_in += int(usage.get("in") or 0)
        tokens_out += int(usage.get("out") or 0)
        row = {
            "item": case["id"],
            "pair": case.get("pair"),
            "gen": case.get("gen"),
            "variant": case.get("variant"),
            "matter": case.get("matter") or case.get("group"),
            "relation": case.get("relation"),
            "failure_tag": case.get("failure_tag") or graded.get("tag"),
            **graded,
            "usage": usage,
            "output": output,
            "extra": extra,
        }
        if use_cache:
            cache.set(key_for(case), row)
        log("item_end", **{k: v for k, v in row.items() if k != "output"})
        return row

    pre_cached: set[str] = set()
    if use_cache:
        for case in cases:
            if cache.get(key_for(case)) is not None:
                pre_cached.add(case["id"])

    if use_inspect:
        def on_result(row: dict) -> None:
            if not use_cache:
                return
            case_id = row["item"]
            case = next(c for c in cases if c["id"] == case_id)
            cache.set(key_for(case), row)

        missing = []
        for case in cases:
            if not use_cache or cache.get(key_for(case)) is None:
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
    collected: dict[str, dict] = {}
    for case in cases:
        key = key_for(case)
        if use_cache and case["id"] in pre_cached:
            cached = cache.get(key)
            if cached:
                log("cache_hit", item=case["id"], key=key[:12])
                row = cached
            else:
                row = compute_case(case)
        elif use_cache:
            cached = cache.get(key)
            if cached:
                # Freshly computed by the Inspect pass; not a cache reuse.
                log("item_end", **{k: v for k, v in cached.items() if k != "output"})
                row = cached
            else:
                row = compute_case(case)
        else:
            row = compute_case(case)
        collected[case["id"]] = row
        results.append(row)

    tokens_in = sum(int((r.get("usage") or {}).get("in") or 0) for r in results)
    tokens_out = sum(int((r.get("usage") or {}).get("out") or 0) for r in results)

    report = pair_report(cases, results)
    twin = report["pair_consistency"]
    by_gen: dict[str, list[bool]] = {}
    by_node: dict[str, list[bool]] = {}
    for row in results:
        by_gen.setdefault(row.get("gen") or "unknown", []).append(bool(row.get("correct")))
        extra = row.get("extra") or {}
        if "frame_ok" in extra:
            by_node.setdefault("frame", []).append(bool(extra.get("frame_ok")))
    sampling = _sampling_from_results(results, settings)
    summary = {
        "run_id": run_id,
        "agent": agent_spec,
        "arm": arm,
        "plan_hash": phash,
        "n_items": len(results),
        "accuracy": sum(bool(r.get("correct")) for r in results) / max(1, len(results)),
        "pair_consistency": twin,
        "twin_consistency": twin,
        "both_correct": report["both_correct"],
        "relation_consistent": report["relation_consistent"],
        "hold_pass": report["hold_pass"],
        "n_pairs": report["n_pairs"],
        "n_hold": report["n_hold"],
        "pair_consistency_ci": report["pair_consistency_ci"],
        "by_gen": {k: sum(v) / len(v) for k, v in by_gen.items()},
        "by_gen_n": {k: len(v) for k, v in by_gen.items()},
        "by_node": {k: sum(v) / len(v) for k, v in by_node.items()},
        "pairs": report["pairs"],
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_tokens": tokens_in + tokens_out,
        "seconds": round(time.time() - t0, 3),
        "seed": settings.get("seed"),
        "settings": settings,
        "served_model": sampling["served_model"],
        "temperature": sampling["temperature"],
        "seed_sent": sampling["seed_sent"],
        "versions": versions(),
        "results": results,
        **provenance,
    }
    log("run_end", accuracy=summary["accuracy"], pair_consistency=twin, n_items=summary["n_items"])
    log.close()
    write_json(summary_path, summary)
    return summary
