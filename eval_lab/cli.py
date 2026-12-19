"""lab CLI: init, compare, check, run, serve."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .check import CheckFailed, check
from .compare import compare
from .config import load_config
from .dotenv import load_dotenv
from .init_cmd import init_host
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

    p_chk = sub.add_parser("check", help="run the pinned config and fail on a score drop")
    p_chk.add_argument("--items", default="*")
    p_chk.add_argument("--limit", type=int)

    p_run = sub.add_parser("run", help="run one agent and arm")
    p_run.add_argument("--agent", required=True)
    p_run.add_argument("--arm", default="direct")
    p_run.add_argument("--items", default="*")
    p_run.add_argument("--limit", type=int)

    p_srv = sub.add_parser("serve", help="local Observe / Compare UI")
    p_srv.add_argument("--port", type=int, default=8766)
    p_srv.add_argument("--host", default="127.0.0.1")

    args = ap.parse_args(argv)

    if args.cmd == "init":
        dest = init_host(Path(args.host), Path(args.out) if args.out else None)
        print(dest)
        return 0

    cfg = load_config(args.config)

    if args.cmd == "compare":
        record = compare(cfg, offline=args.offline, items=args.items, limit=args.limit, arms=args.arms)
        pick = record["pick"]
        print(f"picked {pick['agent']} / {pick['arm']} ({pick['outcome']})")
        print(f"pinned {cfg.pinned_path}")
        return 0

    if args.cmd == "check":
        try:
            record = check(cfg, items=args.items, limit=args.limit)
        except CheckFailed as e:
            print(f"check failed: {e}")
            return 1
        print(f"check ok: {record['metric']}={record['score']}")
        return 0

    if args.cmd == "run":
        from .binding import Binding
        from .run import filter_cases, run_arm
        binding = Binding(cfg)
        cases = filter_cases(binding.load_cases(), args.items, args.limit, cfg.dataset.get("split"))
        summary = run_arm(cfg, binding, agent_spec=args.agent, arm=args.arm, cases=cases)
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
