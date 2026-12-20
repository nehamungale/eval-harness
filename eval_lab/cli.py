"""lab CLI: init, compare, check, run, serve."""
from __future__ import annotations

import argparse
from pathlib import Path

from .check import CheckFailed, check
from .compare import compare
from .config import load_config
from .dotenv import load_dotenv
from .init_cmd import init_host
from .regressions import add_failures, load_regressions
from .safety import validate_arm
from .serve import serve


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="lab", description="Plug-in eval harness")
    ap.add_argument("--config", help="path to lab.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="draft a binding for a host repo")
    p_init.add_argument("host", help="path to the host repo")
    p_init.add_argument("--out", help="draft output directory")

    p_cmp = sub.add_parser("compare", help="compare models or workflow variants and pin a winner")
    p_cmp.add_argument("--offline", action="store_true", help="use scripted agents only")
    p_cmp.add_argument("--items", default="*")
    p_cmp.add_argument("--limit", type=int)
    p_cmp.add_argument("--arms", nargs="*")
    p_cmp.add_argument("--no-cache", action="store_true", help="ignore the result cache")

    p_chk = sub.add_parser("check", help="run the pinned config and fail on a score drop")
    p_chk.add_argument("--items", default="*")
    p_chk.add_argument("--limit", type=int)
    p_chk.add_argument("--cache", action="store_true", help="allow the result cache; check refreshes by default")

    p_reg = sub.add_parser("regressions", help="grow or list the failure regression set")
    p_reg_sub = p_reg.add_subparsers(dest="reg_cmd", required=True)
    p_reg_add = p_reg_sub.add_parser("add", help="add failed items and pairs from a run summary")
    p_reg_add.add_argument("run_id", help="run id whose summary.json holds the failures")
    p_reg_sub.add_parser("list", help="print the current regression set")

    p_run = sub.add_parser("run", help="run one agent and arm")
    p_run.add_argument("--agent", required=True)
    p_run.add_argument("--arm", default="direct")
    p_run.add_argument("--items", default="*")
    p_run.add_argument("--limit", type=int)
    p_run.add_argument("--no-cache", action="store_true", help="ignore the result cache")

    p_srv = sub.add_parser("serve", help="local Observe / Compare UI")
    p_srv.add_argument("--port", type=int, default=8766)
    p_srv.add_argument("--host", default="127.0.0.1")

    args = ap.parse_args(argv)

    try:
        return _dispatch(args)
    except ValueError as exc:
        print(exc)
        return 2


def _dispatch(args) -> int:
    if args.cmd == "init":
        dest = init_host(Path(args.host), Path(args.out) if args.out else None)
        print(dest)
        return 0

    cfg = load_config(args.config)

    if args.cmd == "compare":
        arms = [validate_arm(a) for a in args.arms] if args.arms else None
        record = compare(cfg, offline=args.offline, items=args.items, limit=args.limit, arms=arms, use_cache=not args.no_cache)
        pick = record["pick"]
        print(f"picked {pick['agent']} / {pick['arm']} ({pick['outcome']})")
        print(f"pinned {cfg.pinned_path}")
        confirm = record.get("confirmation") or {}
        if confirm.get("ran") or confirm.get("skipped"):
            print(f"confirmation ran={confirm.get('ran') or []} skipped={confirm.get('skipped') or []}")
        return 0

    if args.cmd == "check":
        try:
            record = check(cfg, items=args.items, limit=args.limit, use_cache=args.cache)
        except CheckFailed as e:
            print(f"check failed: {e}")
            return 1
        verdict = record.get("verdict") or ("PASS" if record.get("ok") else "FAIL")
        print(f"check {verdict.lower()}: {record['metric']}={record['score']}")
        return 0

    if args.cmd == "regressions":
        if args.reg_cmd == "list":
            data = load_regressions(cfg)
            print(f"{len(data.get('items') or [])} items, {len(data.get('pairs') or [])} pairs")
            for row in data.get("items") or []:
                print(f"item {row.get('id')} tag={row.get('failure_tag')}")
            for row in data.get("pairs") or []:
                print(f"pair {row.get('pair')} tag={row.get('failure_tag')}")
            return 0
        from .safety import validate_run_id
        import json
        run_id = validate_run_id(args.run_id)
        summary_path = cfg.runs_dir / f"{run_id}.summary.json"
        if not summary_path.exists():
            print(f"no summary for run {run_id}")
            return 2
        summary = json.loads(summary_path.read_text())
        data = add_failures(cfg, summary, source=run_id)
        print(f"regression set now {len(data['items'])} items, {len(data['pairs'])} pairs")
        return 0

    if args.cmd == "run":
        from .binding import Binding
        from .run import filter_cases, run_arm
        binding = Binding(cfg)
        cases = filter_cases(binding.load_cases(), args.items, args.limit, cfg.dataset.get("split"))
        summary = run_arm(
            cfg, binding, agent_spec=args.agent, arm=validate_arm(args.arm), cases=cases,
            use_cache=not args.no_cache,
        )
        twin = summary.get("pair_consistency")
        twin_s = "n/a" if twin is None else f"{twin:.0%}"
        print(f"{summary['run_id']}: accuracy {summary['accuracy']:.0%}, pair consistency {twin_s}")
        return 0

    if args.cmd == "serve":
        serve(cfg, host=args.host, port=args.port)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
