"""One run started from the lab page: question by question, so it can be watched, stopped and carried on.

The page starts this as its own process:

    python -m eval_lab.live --config lab.yaml --agent scripted:oracle --arm direct --set sample

Every step is written to .lab/<project>/lab/runs/<run>.jsonl as it happens. Stopping, even mid-question,
loses at most the question in progress. Starting the same run again carries on after the last finished one,
as long as the questions, prompts and product are the same as before.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .binding import Binding
from .budget import BudgetExceeded, make_budget
from .config import LabConfig, load_config
from .dotenv import load_dotenv
from .log import read_jsonl
from .providers import ProviderError, parse_json
from .provenance import dataset_hash, git_info, hash_json, module_hash, tree_hash
from .questions import UNSURE, WORKFLOWS, Sets, UploadTarget, sample_items
from .rows import run_and_grade
from .run import filter_cases, make_run_id, plan_hash
from .safety import validate_arm

# A run is the same run only if all of these match.
IDENTITY = ("agent", "arm", "qset", "sampling", "dataset_hash", "plan_hash", "target_hash")


def runs_dir(cfg: LabConfig) -> Path:
    return cfg.workdir / "lab" / "runs"


def question_sets(cfg: LabConfig) -> Sets:
    return Sets(cfg.workdir / "lab" / "questions")


# ---- the product's own questions --------------------------------------------------------------

def host_workflows(cfg: LabConfig, binding: Binding) -> list[dict]:
    """The workflows a product can run. An adapter can describe its own with WORKFLOWS."""
    if own := getattr(binding.adapter, "WORKFLOWS", None):
        return own
    if stages := cfg.pipeline.get("stages"):
        ids = [s["id"] if isinstance(s, dict) else s for s in stages]
        return [{"id": cfg.pipeline.get("arm") or "direct", "name": "Pipeline",
                 "nodes": [{"id": i, "name": i, "tip": f"The {i} stage."} for i in ids]}]
    arms = dict.fromkeys(["direct", *(cfg.compare.get("plan_arms") or [])])
    return [{"id": a, "name": "As the product runs it" if a == "direct" else a.replace("_", " "),
             "nodes": [{"id": "answer", "name": "Answer", "tip": "The product's own code answers the question."}]} for a in arms]


def host_sets(cfg: LabConfig, binding: Binding) -> list[dict]:
    """An adapter can offer several sets with question_sets(); otherwise there is one, from load_cases()."""
    own = getattr(binding.adapter, "question_sets", None)
    return own() if own else [{"id": "cases", "name": f"{cfg.name} cases", "args": {}}]


def host_items(cfg: LabConfig, binding: Binding, set_id: str) -> list[dict]:
    chosen = next((s for s in host_sets(cfg, binding) if s["id"] == set_id), None)
    if chosen is None:
        raise ValueError(f"unknown question set {set_id!r}")
    args = chosen["args"]
    return filter_cases(binding.load_cases(**args), None, None, {**cfg.dataset, **args}.get("split"))


def load_set(cfg: LabConfig, qset: str, get_binding) -> tuple[list[dict], str]:
    """The questions in a set, and whether the product ("host") or the uploads runner ("upload") answers them.

    Set ids: sample, mine/<name>, host/<id>. get_binding is only called when the product is needed.
    """
    kind, _, name = qset.partition("/")
    if qset == "sample":
        return sample_items(), "upload"
    if kind == "mine" and name in question_sets(cfg).names():
        return question_sets(cfg).items(name), question_sets(cfg).meta(name)["target"]
    if kind == "host":
        return host_items(cfg, get_binding(), name), "host"
    raise ValueError(f"unknown question set {qset!r}")


# ---- the log ----------------------------------------------------------------------------------

class RunLog:
    """Appends events. When carrying on, the unfinished question at the end is dropped first."""

    def __init__(self, path: Path, keep: list[dict] = (), last_seq: int = 0):
        self.seq, self.t0 = last_seq, time.time() - (keep[-1]["t"] if keep else 0)
        if keep:
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(e, default=str) + "\n" for e in keep), encoding="utf-8")
            tmp.replace(path)
        self.f = path.open("a" if keep else "x", encoding="utf-8")

    def __call__(self, type_: str, **fields) -> None:
        self.seq += 1
        self.f.write(json.dumps({"seq": self.seq, "t": round(time.time() - self.t0, 3), "type": type_, **fields}, default=str) + "\n")
        self.f.flush()


class WatchedAgent:
    """Passes calls through to the real agent and logs each one."""

    def __init__(self, inner, log, item: str):
        self._inner, self._log, self._item, self._tries = inner, log, item, {}

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def complete(self, system, user, item=None, stage="answer"):
        attempt = self._tries[stage] = self._tries.get(stage, 0) + 1
        self._log("node", item=self._item, node=stage, to="running", attempt=attempt)
        t = time.time()
        text, usage = self._inner.complete(system, user, item, stage)
        try:
            output, error = parse_json(text), None
        except ValueError as exc:
            output, error = None, str(exc)
        self._log("llm", item=self._item, node=stage, attempt=attempt, ms=int((time.time() - t) * 1000), output=output,
                  parse_error=error, raw=None if output else str(text)[:2000], truncated=usage.get("truncated") or None,
                  tokens_in=usage.get("in"), tokens_out=usage.get("out"))
        self._log("node", item=self._item, node=stage, to="done", attempt=attempt)
        return text, usage


class WatchedTarget:
    """A Binding or UploadTarget whose agents log their calls."""

    def __init__(self, inner, log, item: str):
        self._inner, self._log, self._item = inner, log, item

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def make_agent(self, spec):
        agent = self._inner.make_agent(spec)
        return WatchedAgent(agent, self._log, self._item) if hasattr(agent, "complete") else agent


def result_of(case: dict, row: dict) -> dict:
    """The fields the page needs, filled in where a product's grader leaves them out."""
    correct, answer = bool(row.get("correct")), row.get("answer")
    outcome = row.get("outcome") or ("right" if correct else "no answer" if answer is None else
                                     "abstained" if str(answer).lower() == UNSURE else "wrong")
    usage = row.get("usage") or {}
    return {**{k: row.get(k) for k in ("item", "pair", "gen", "variant", "answer", "expected", "sound", "tag", "halted_at",
                                       "stage_ok", "stage_usage")},
            "correct": correct, "outcome": outcome,
            "severity": (row.get("severity") or case.get("severity")) if outcome == "wrong" else None,
            "feature": case.get("feature"), "feature_name": case.get("feature_name"),
            "tokens_in": int(usage.get("in") or 0), "tokens_out": int(usage.get("out") or 0)}


# ---- running ----------------------------------------------------------------------------------

def sampling() -> dict:
    temperature, seed = float(os.environ.get("TEMPERATURE") or 0), os.environ.get("SEED")
    return {"temperature": temperature, **({"seed": int(seed)} if seed else {})}


def host_hash(cfg: LabConfig, binding: Binding) -> str:
    """The product's code. Uses Git where it can, so files the product writes and ignores do not count as a change."""
    path = binding.host_info().get("path")
    git = git_info(path)
    code = [git["commit"], git["diff_hash"]] if git["commit"] else tree_hash(path)
    return hash_json([code, module_hash(binding.adapter)])[:12]


def is_finished(events: list[dict]) -> bool:
    return any(e["type"] == "run_end" for e in events[-1:])


def find_run(folder: Path, identity: dict, run_id: str | None) -> Path | None:
    """The run to carry on: the one asked for, or the newest with the same identity."""
    if run_id:
        path = folder / f"{run_id}.jsonl"
        start = (read_jsonl(path) or [{}])[0]
        if changed := [k for k in IDENTITY if start.get(k) != identity[k]]:
            names = {"dataset_hash": "questions", "plan_hash": "workflow", "target_hash": "product or prompt"}
            raise ValueError(f"The {' and '.join(names.get(k, k) for k in changed)} changed since this run stopped, "
                             "so it can't be carried on. Start a new run.")
        return path
    for path in sorted(folder.glob("*.jsonl"), reverse=True):
        with path.open(encoding="utf-8") as f:
            try:
                start = json.loads(f.readline())
            except ValueError:
                continue
        if all(start.get(k) == v for k, v in identity.items()):
            return path
    return None


def run(cfg: LabConfig, agent: str, arm: str, qset: str, resume: str | None = None, say=print) -> tuple[str, str]:
    """Returns (status, message): done, already, paused or failed."""
    arm = validate_arm(arm)
    bound: list[Binding] = []

    def binding() -> Binding:
        if not bound:
            bound.append(Binding(cfg))
        return bound[0]

    items, kind = load_set(cfg, qset, binding)
    if not items:
        raise ValueError("this question set is empty")
    target = binding() if kind == "host" else UploadTarget()
    workflows = host_workflows(cfg, target) if kind == "host" else WORKFLOWS
    plan = target.load_plan(arm)
    folder = runs_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    identity = {"agent": agent, "arm": arm, "qset": qset, "sampling": sampling(), "dataset_hash": dataset_hash(items),
                "plan_hash": plan_hash(plan), "target_hash": host_hash(cfg, target) if kind == "host" else target.fingerprint()}

    old = find_run(folder, identity, resume)
    events = read_jsonl(old) if old else []
    if old and is_finished(events):
        say(f"run_id {old.stem}")
        return "already", "Already done with these settings, so it was not run again."
    ends = [i for i, e in enumerate(events) if e["type"] == "item_end"]
    keep = events[:ends[-1] + 1] if ends else events[:1]
    finished = {e["item"] for e in keep if e["type"] == "item_end"}
    run_id = old.stem if old else make_run_id(agent, arm)
    stop_file = folder / f"{run_id}.stop"
    stop_file.unlink(missing_ok=True)
    log = RunLog(folder / f"{run_id}.jsonl", keep, events[-1]["seq"] if events else 0)
    if not keep:
        workflow = next((w for w in workflows if w["id"] == arm), None) or {"id": arm, "name": arm, "nodes": []}
        log("run_start", run=run_id, n_items=len(items), workflow=workflow, target=kind, **identity)
    say(f"run_id {run_id}")

    budget = make_budget(cfg)
    logs_itself = kind == "host" and getattr(target.adapter, "LIVE_EVENTS", False)
    settings = {"seed": cfg.seed, "include_reasoning": True, "temperature": identity["sampling"]["temperature"]}
    for case in items:
        if case["id"] in finished:
            continue
        if stop_file.exists():
            stop_file.unlink()
            log("run_paused", reason="stopped after a question")
            return "paused", "Stopped. Finished questions are kept; Resume carries on from the next one."
        log("item_start", item=case["id"])
        try:
            budget.before(agent)
            if logs_itself:
                row = run_and_grade(target, case, agent, plan, {**settings, "on_event": log})
            else:
                log("node", item=case["id"], node="answer", to="running", attempt=1)
                row = run_and_grade(WatchedTarget(target, log, case["id"]), case, agent, plan, settings)
                log("node", item=case["id"], node="answer", to="done", attempt=1)
                for stage, ok in (row.get("stage_ok") or {}).items():
                    log("contract", item=case["id"], node=stage, name="stage answer", ok=ok, msg="" if ok else "wrong answer at this stage")
        except (ProviderError, BudgetExceeded) as exc:
            log("run_paused", item=case["id"], reason=str(exc)[:300])
            return "paused", f"Paused: {str(exc)[:300]}. Resume carries on from this question."
        except Exception as exc:
            log("run_error", item=case["id"], error=f"{type(exc).__name__}: {exc}"[:300])
            return "failed", f"The product's code failed on {case['id']}: {type(exc).__name__}: {str(exc)[:200]}"
        budget.after(agent, row)
        log("item_end", **result_of(case, row))
    stop_file.unlink(missing_ok=True)  # asked to stop after what turned out to be the last question
    log("run_end")
    return "done", ""


def main() -> int:
    ap = argparse.ArgumentParser(description="run one question set for the lab page")
    ap.add_argument("--config", required=True)
    ap.add_argument("--workdir")
    ap.add_argument("--agent", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--set", dest="qset", required=True)
    ap.add_argument("--resume", help="the run to carry on")
    args = ap.parse_args()
    load_dotenv()
    try:
        cfg = load_config(args.config)
        if args.workdir:
            cfg.workdir = Path(args.workdir)
        status, message = run(cfg, args.agent, args.arm, args.qset, args.resume, say=lambda s: print(s, flush=True))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        status, message = "failed", str(exc) or type(exc).__name__
    print("result " + json.dumps({"status": status, "message": message}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
