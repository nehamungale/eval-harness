"""lab CLI: init, compare, check, run, serve."""
from __future__ import annotations

import argparse
from pathlib import Path

from .budget import BudgetExceeded, make_budget
from .check import CheckFailed, check
from .compare import compare
from .config import load_config
from .dotenv import load_dotenv
from .init_cmd import init_host
from .providers import ProviderError
from .report import report, show
from .safety import validate_arm
from .saved import accept_case, save_failure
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

    p_sav = sub.add_parser("save-failure", help="draft a must-pass case from something the product got wrong")
    p_sav.add_argument("log", help="JSON or JSON Lines file of logged runs")
    p_sav.add_argument("--id", required=True, help="the record to save")
    p_sav.add_argument("--replace", action="append", default=[], metavar="NAME=STAND-IN",
                       help="swap a name everywhere, for example 'Acme Ltd=the buyer'; repeat for more")

    p_acc = sub.add_parser("accept-case", help="add a completed draft to the must-pass cases")
    p_acc.add_argument("draft")
    p_acc.add_argument("--keep-details", action="store_true", help="accept emails, links or long numbers that are made up")

    p_rep = sub.add_parser("report", help="what got slower, dearer or worse in the product's recorded AI steps")
    p_rep.add_argument("log", help="the file Recorder writes")
    p_rep.add_argument("--days", type=int, default=7, help="compare this many days with the same number before them")

    p_run = sub.add_parser("run", help="run one agent and arm")
    p_run.add_argument("--agent", required=True)
    p_run.add_argument("--arm", default="direct")
    p_run.add_argument("--items", default="*")
    p_run.add_argument("--limit", type=int)
    p_run.add_argument("--no-cache", action="store_true", help="ignore the result cache")

    p_srv = sub.add_parser("serve", help="local Observe / Compare UI")
    p_srv.add_argument("--port", type=int, default=8766)
    p_srv.add_argument("--host", default="127.0.0.1")

    for p in (p_cmp, p_chk, p_run):
        p.add_argument("--max-dollars", type=float, help="stop before new spending passes this; replaces budget.max_dollars")

    args = ap.parse_args(argv)

    try:
        return _dispatch(args)
    except ValueError as exc:
        print(exc)
        return 2
    except (ProviderError, BudgetExceeded) as exc:
        print(exc)
        saves = getattr(args, "cache", False) or not getattr(args, "no_cache", True)
        print("Finished cases are saved. Run the same command again to carry on from here." if saves
              else "Nothing was saved. Run the same command again to start over.")
        return 3


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _print_pipeline(record: dict) -> None:
    metric, single, pick = record["metric"], record["best_single_model"], record["pick"]

    def cost(row):
        return "" if row["cost_per_1000"] is None else f", ${row['cost_per_1000']:.2f} per 1,000 cases"

    print(f"end to end: {metric} {_pct(pick[metric])}{cost(pick)}")
    print(f"best single model: {next(iter(single['models'].values()))}, {metric} {_pct(single[metric])}{cost(single)}")
    for stage in record["stages"]:
        faults = (pick["first_fault"] or {}).get(stage, 0)
        print(f"  {stage}: {pick['models'][stage]}, right {_pct((pick['by_stage'] or {}).get(stage))}, "
              f"first to fail in {faults} wrong answers")
    for row in record["ceiling"]:
        print(f"  if {row['stage']} were perfect: {metric} {_pct(row[metric])}")


def _dispatch(args) -> int:
    if args.cmd == "init":
        dest = init_host(Path(args.host), Path(args.out) if args.out else None)
        print(dest)
        return 0

    cfg = load_config(args.config)

    if args.cmd == "compare":
        arms = [validate_arm(a) for a in args.arms] if args.arms else None
        record = compare(cfg, offline=args.offline, items=args.items, limit=args.limit, arms=arms,
                         use_cache=not args.no_cache, max_dollars=args.max_dollars)
        pick = record["pick"]
        print(f"picked {pick['agent']} / {pick['arm']} ({pick['outcome']})")
        if cfg.pipeline:
            _print_pipeline(record)
        print(f"pinned {record['pinned_to']}")
        print(f"new spending: ${record['spent']['dollars']:.2f}")
        if wrong := [c["id"] for c in record["must_pass"] if not c["ok"]]:
            print(f"warning: this pick gets must-pass cases wrong, so check will fail: {', '.join(wrong)}")
        return 0

    if args.cmd == "report":
        prices = make_budget(cfg).prices
        print(show(report(Path(args.log), prices, args.days), Path(args.log)))
        return 0

    if args.cmd == "save-failure":
        replace = dict(pair.partition("=")[::2] for pair in args.replace)
        if not all(name and stand_in for name, stand_in in replace.items()):
            raise ValueError("--replace needs NAME=STAND-IN")
        print(save_failure(cfg, Path(args.log), args.id, replace))
        print("Open the draft, follow the steps at the top, then run lab accept-case on it.")
        return 0

    if args.cmd == "accept-case":
        new = accept_case(cfg, Path(args.draft), keep_details=args.keep_details)
        print(f"saved {', '.join(c['id'] for c in new)} to {cfg.saved_cases_path}")
        print("check now fails until the product gets this right. Commit the file with the fix.")
        return 0

    if args.cmd == "check":
        try:
            record = check(cfg, items=args.items, limit=args.limit, use_cache=args.cache, max_dollars=args.max_dollars)
        except CheckFailed as e:
            print(f"check failed: {e}")
            return 1
        print(f"check ok: {record['metric']}={record['score']}")
        if record["must_pass"]:
            print(f"must-pass cases: all {len(record['must_pass'])} right")
        if record["unsteady"]:
            print(f"right in some runs but not all: {', '.join(record['unsteady'])}")
        if record["cases_changed"]:
            print("note: the cases changed since this setup was chosen; run compare again to choose on the new ones")
        return 0

    if args.cmd == "run":
        from .binding import Binding
        from .run import filter_cases, run_arm
        binding = Binding(cfg)
        cases = filter_cases(binding.load_cases(), args.items, args.limit, cfg.dataset.get("split"))
        budget = make_budget(cfg, args.max_dollars)
        summary = run_arm(
            cfg, binding, agent_spec=args.agent, arm=validate_arm(args.arm), cases=cases,
            use_cache=not args.no_cache, budget=budget,
        )
        twin = summary.get("pair_consistency")
        twin_s = "n/a" if twin is None else f"{twin:.0%}"
        print(f"{summary['run_id']}: accuracy {summary['accuracy']:.0%}, pair consistency {twin_s}, new spending ${budget.dollars:.2f}")
        return 0

    if args.cmd == "serve":
        serve(cfg, host=args.host, port=args.port)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
