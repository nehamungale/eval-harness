"""What the lab page asks the server for: question sets, models, runs, and starting or stopping one.

One run at a time, each in its own process (eval_lab.live). Keys stay in this process and the
run's: the page only learns whether a provider has one.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from .binding import Binding
from .budget import make_budget
from .config import ROOT, LabConfig
from .live import host_items, host_sets, host_workflows, is_finished, load_set, question_sets, runs_dir
from .log import read_jsonl
from .providers import ALIASES
from .questions import WORKFLOWS, sample_items
from .safety import validate_run_id
from .select import DEFAULT_CANDIDATES, OFFLINE_CANDIDATES

KEYS = {"openai": ("OPENAI_API_KEY",), "anthropic": ("ANTHROPIC_API_KEY",), "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
SPEC = re.compile(r"[a-z]+:[\w.\-/:]+")
OLLAMA = "http://127.0.0.1:11434"
UPLOAD_TEST_AGENTS = {"scripted:oracle": "Oracle (always right)", "scripted:bait": "Bait-taker (always wrong)"}
DEFAULT_BAR, MIN_QUESTIONS = 0.8, 10


class ApiError(Exception):
    def __init__(self, status: int, message: str, **more):
        super().__init__(message)
        self.status, self.payload = status, {"error": message, **more}


def _ollama(path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urllib.request.urlopen(urllib.request.Request(OLLAMA + path, data, {"content-type": "application/json"}), timeout=3) as r:
            return json.load(r)
    except (OSError, ValueError):
        return {}


def ollama_models() -> list[dict]:
    out = []
    for m in _ollama("/api/tags").get("models") or []:
        can = _ollama("/api/show", {"model": m["name"]}).get("capabilities")
        if can and "completion" not in can:  # embedding and decision models cannot write an answer
            continue
        out.append({"spec": f"ollama:{m['name']}", "label": m["name"], "gb": round(m.get("size", 0) / 1e9, 1), "cloud": is_ollama_cloud(m["name"])})
    return sorted(out, key=lambda m: (m["cloud"], m["label"]))


def is_ollama_cloud(model: str) -> bool:
    return model.endswith("-cloud") or ":cloud" in model


def may_train_on_prompts(spec: str) -> bool:
    """Free cloud tiers may keep or train on what they are sent."""
    kind, _, model = spec.partition(":")
    return ALIASES.get(kind, kind) == "gemini" or (kind == "ollama" and is_ollama_cloud(model))


def pick_runs(runs: list[dict]) -> list[dict]:
    """For each model, workflow and question set, the one run that counts: a finished reference run first,
    then the one with the most questions done, then the newest."""
    best: dict[tuple, dict] = {}
    for r in sorted(runs, key=lambda r: (r["status"] == "finished" and not r["seed"], r["done"], r["run_id"])):
        if r["done"]:
            best[r["agent"], r["arm"], r["qset"]] = r
    return list(best.values())


class Lab:
    def __init__(self, cfg: LabConfig):
        self.cfg = cfg
        self.runs = runs_dir(cfg)
        self.uploads = question_sets(cfg)
        self.job: dict = {"status": "idle"}
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._binding: Binding | None = None

    # ---- question sets and models ----

    def binding(self) -> Binding:
        if self._binding is None:
            self._binding = Binding(self.cfg)
        return self._binding

    def sets(self) -> dict:
        """Every set that can run now. When the product isn't here, says so instead of failing."""
        out, problem = [], None
        try:
            workflows = host_workflows(self.cfg, self.binding())
            for s in host_sets(self.cfg, self.binding()):
                items = host_items(self.cfg, self.binding(), s["id"])
                allowed = s.get("workflows")
                out.append({"id": f"host/{s['id']}", "name": s["name"], "n": len(items), "target": "host", "shareable": True,
                            "workflows": [w for w in workflows if not allowed or w["id"] in allowed]})
        except Exception as exc:  # the product's own code: any error means its questions can't be listed
            out, problem = [], f"{type(exc).__name__}: {exc}"[:300]
            self._binding = None
        for name in self.uploads.names():
            meta = self.uploads.meta(name)
            host = meta["target"] == "host"
            if host and problem:
                continue
            out.append({"id": f"mine/{name}", "name": f"Your set: {name}", "n": len(self.uploads.items(name)), "target": meta["target"],
                        "shareable": meta["shareable"], "workflows": host_workflows(self.cfg, self.binding()) if host else WORKFLOWS})
        out.append({"id": "sample", "name": "Sample set (made up)", "n": len(sample_items()), "target": "upload", "shareable": True,
                    "workflows": WORKFLOWS})
        return {"sets": out, "project": self.cfg.name, "problem": problem}

    def load(self, qset: str) -> tuple[list[dict], str]:
        try:
            return load_set(self.cfg, qset, self.binding)
        except Exception as exc:
            raise ApiError(404, f"could not open this question set: {exc}") from None

    def items(self, qset: str) -> list[dict]:
        keep = ("id", "pair", "gen", "variant", "edit", "expected", "context", "feature_name")
        return [{**{k: i.get(k) for k in keep}, "question": i.get("question") or i.get("input") or i.get("ticket")} for i in self.load(qset)[0]]

    def models(self) -> dict:
        listed = [c["id"] for c in self.cfg.compare.get("candidates") or DEFAULT_CANDIDATES]
        used = {e["agent"] for e in self._starts()}
        cloud = [{"provider": kind, "ready": any(os.environ.get(k) for k in keys), "key": keys[0],
                  "known": sorted({s.partition(":")[2] for s in {*listed, *used} if s.startswith(f"{kind}:")})} for kind, keys in KEYS.items()]
        offline = [c["id"] for c in self.cfg.compare.get("offline_candidates") or OFFLINE_CANDIDATES]
        host = [{"spec": s, "label": UPLOAD_TEST_AGENTS.get(s, s)} for s in dict.fromkeys(offline)]
        return {"local": ollama_models(), "cloud": cloud,
                "test": {"host": host, "upload": [{"spec": s, "label": label} for s, label in UPLOAD_TEST_AGENTS.items()]}}

    def is_test(self, spec: str) -> bool:
        return spec.partition(":")[0] not in (*KEYS, "ollama")

    def upload(self, body: dict) -> dict:
        try:
            return self.uploads.save(str(body.get("name", "")), str(body.get("text", "")), bool(body.get("shareable")))
        except ValueError as exc:
            raise ApiError(400, str(exc.args[0]), problems=exc.args[1] if len(exc.args) > 1 else []) from None

    def add_to_set(self, body: dict) -> dict:
        """Keep a wrong answer to rerun after each fix."""
        qset = str(body.get("qset", ""))
        items, target = self.load(qset)
        item = next((i for i in items if i["id"] == body.get("item")), None)
        if item is None:
            raise ApiError(404, "question not found")
        name = "regressions" if target == "upload" else "product-regressions"
        shareable = self.uploads.meta(qset[5:])["shareable"] if qset.startswith("mine/") else True
        try:
            return {"name": name, "n": self.uploads.add(name, item, target, shareable)}
        except ValueError as exc:
            raise ApiError(400, str(exc)) from None

    # ---- runs ----

    def _starts(self) -> list[dict]:
        out = []
        for path in self.runs.glob("*.jsonl"):
            with path.open(encoding="utf-8") as f:
                try:
                    out.append(json.loads(f.readline()))
                except ValueError:
                    continue
        return out

    def events(self, run_id: str, after: int = 0) -> list[dict]:
        try:
            path = self.runs / f"{validate_run_id(run_id)}.jsonl"
        except ValueError:
            raise ApiError(404, "no such run") from None
        if not path.exists():
            raise ApiError(404, "no such run")
        return [e for e in read_jsonl(path) if e["seq"] > after]

    def _running(self, run_id: str) -> bool:
        return self.job.get("run_id") == run_id and self.job["status"] in ("running", "stopping")

    def _cost(self, spec: str, ends: list[dict]) -> float | None:
        prices = make_budget(self.cfg).prices
        if prices.unpriced(spec):
            return None
        return sum(prices.spec_cost(spec, {"in": e["tokens_in"], "out": e["tokens_out"]}, e.get("stage_usage")) for e in ends)

    def run_list(self, with_ends: bool = False) -> list[dict]:
        out = []
        for path in sorted(self.runs.glob("*.jsonl"), reverse=True):
            events = read_jsonl(path)
            if not events or events[0].get("type") != "run_start":
                continue
            start, ends = events[0], [e for e in events if e["type"] == "item_end"]
            twins: dict[str, list[bool]] = {}
            for e in ends:
                twins.setdefault(e["pair"], []).append(e["correct"])
            both = [v for v in twins.values() if len(v) == 2]
            seed = start["sampling"].get("seed", 0)
            row = {**{k: start.get(k) for k in ("agent", "arm", "qset", "n_items", "target", "dataset_hash", "plan_hash", "target_hash")},
                   "run_id": path.stem, "workflow": start["workflow"]["name"], "seed": seed, "done": len(ends), "test": self.is_test(start["agent"]),
                   "status": "running" if self._running(path.stem) else "finished" if is_finished(events) else "stopped",
                   "outcomes": {k: sum(e["outcome"] == k for e in ends) for k in ("right", "abstained", "no answer", "wrong")},
                   "twin": sum(all(v) for v in both) / len(both) if both else None,
                   "accuracy": sum(e["correct"] for e in ends) / len(ends) if ends else None}
            if with_ends:
                times: dict[str, float] = {}
                began = {}
                for e in events:
                    if e["type"] == "item_start":
                        began[e["item"]] = e["t"]
                    elif e["type"] == "item_end":
                        times[e["item"]] = e["t"] - began.get(e["item"], e["t"])
                row["ends"], row["times"] = ends, times
            out.append(row)
        return out

    def estimate(self, spec: str, arm: str, qset: str) -> dict:
        """Time and cost per question, from past runs of this model and workflow. The same set is the best guide."""
        past = [r for r in self.run_list(with_ends=True) if r["agent"] == spec and r["arm"] == arm and r["done"]]
        past = [r for r in past if r["qset"] == qset] or past
        budget = make_budget(self.cfg)
        out = {"secs": None, "dollars": None, "limit": budget.max_dollars, "priced": not budget.prices.unpriced(spec)}
        if n := sum(r["done"] for r in past):
            out["secs"] = sum(sum(r["times"].values()) for r in past) / n
            cost = self._cost(spec, [e for r in past for e in r["ends"]])
            out["dollars"] = None if cost is None else cost / n
        return out

    def compare(self, a: str, b: str) -> dict:
        """Two runs, question by question: fixed (wrong in A, right in B), broke, still wrong."""
        logs = [self.events(a), self.events(b)]
        starts = [log[0] for log in logs]
        ends = [{e["item"]: e for e in log if e["type"] == "item_end"} for log in logs]
        questions: dict[str, str] = {}
        for qset in {s["qset"] for s in starts}:
            try:
                questions.update({i["id"]: i["question"] for i in self.items(qset)})
            except ApiError:
                pass  # the set is gone; the answers still compare
        rows = []
        # The same id in two different sets is not the same question.
        same = [i for i in ends[0] if i in ends[1]] if starts[0]["qset"] == starts[1]["qset"] else []
        for item in same:
            x, y = ends[0][item], ends[1][item]
            kind = {(False, True): "fixed", (True, False): "broke", (False, False): "still wrong", (True, True): "still right"}[x["correct"], y["correct"]]
            rows.append({"item": item, "kind": kind, "question": questions.get(item), "expected": y["expected"],
                         "a": {k: x[k] for k in ("answer", "outcome", "severity")}, "b": {k: y[k] for k in ("answer", "outcome", "severity")}})
        names = {"agent": "model", "arm": "workflow", "qset": "question set", "dataset_hash": "questions", "plan_hash": "plan",
                 "target_hash": "product or prompt", "sampling": "repeat"}
        return {"rows": rows, "changed": [name for k, name in names.items() if starts[0][k] != starts[1][k]],
                "only_one": len(set(ends[0]) ^ set(ends[1])) if same else 0, "qset": starts[1]["qset"]}

    # ---- features ----

    @property
    def _bars_path(self) -> Path:
        return self.cfg.workdir / "lab" / "bars.json"

    def _bars(self) -> dict:
        return json.loads(self._bars_path.read_text()) if self._bars_path.exists() else {}

    def save_bars(self, bars: dict) -> dict:
        saved = self._bars()
        for feature, bar in bars.items():
            if not isinstance(bar, (int, float)) or isinstance(bar, bool) or not 0.5 <= bar <= 1:
                raise ApiError(400, "a bar is a number from 50% to 100%")
            saved[str(feature)] = round(float(bar), 3)
        self._bars_path.parent.mkdir(parents=True, exist_ok=True)
        self._bars_path.write_text(json.dumps(saved, indent=1) + "\n")
        return {"ok": True}

    def features(self) -> dict:
        """Per feature and per model with its workflow: right, severe wrong answers, cost and time."""
        declared = []
        try:
            if own := getattr(self.binding().adapter, "features", None):
                declared = own()
        except Exception:
            self._binding = None  # the product isn't here: show only features from uploaded questions
        feats = {f["id"]: {"id": f["id"], "name": f["name"], "why": f.get("why"), "bar": f.get("bar", DEFAULT_BAR),
                           "max_severe": f.get("max_severe", 0), "cells": {}} for f in declared}
        by_name = {f["name"].lower(): f["id"] for f in declared}
        by_kind = {gen: f["id"] for f in declared for gen in f.get("gens") or []}
        totals: dict[tuple, dict] = {}

        def add(cells: dict, run: dict, e: dict) -> None:
            c = cells.setdefault((run["agent"], run["arm"]), {"agent": run["agent"], "workflow": run["workflow"], "test": run["test"],
                                                              "n": 0, "right": 0, "wrong": 0, "severe": 0, "abstained": 0, "secs": 0.0, "ends": []})
            c["n"] += 1
            c["right"] += e["correct"]
            c["wrong"] += e["outcome"] == "wrong"
            c["severe"] += e["severity"] == "severe"
            c["abstained"] += e["outcome"] == "abstained"
            c["secs"] += run["times"][e["item"]]
            c["ends"].append(e)

        def finish(cells: dict) -> list[dict]:
            out = []
            for c in cells.values():
                ends = c.pop("ends")
                cost = self._cost(c["agent"], ends)
                out.append({**c, "secs": c["secs"] / c["n"], "cost_1k": None if cost is None else 1000 * cost / c["n"],
                            "tokens_in": sum(e["tokens_in"] for e in ends) / c["n"], "tokens_out": sum(e["tokens_out"] for e in ends) / c["n"]})
            return out

        for run in pick_runs(self.run_list(with_ends=True)):
            for e in run["ends"]:
                name = e.get("feature_name")
                fid = (by_name.get(name.lower()) or e["feature"]) if name else by_kind.get(e["gen"])
                if fid is None and run["target"] == "host" and not declared:
                    fid, name = "product", self.cfg.name
                if fid is None:
                    continue
                feature = feats.setdefault(fid, {"id": fid, "name": name, "why": None, "bar": DEFAULT_BAR, "max_severe": 0, "cells": {}})
                add(feature["cells"], run, e)
                add(totals, run, e)
        bars = self._bars()
        for f in feats.values():
            f.update(bar=bars.get(f["id"], f["bar"]), min_n=MIN_QUESTIONS, rows=finish(f.pop("cells")))
        return {"features": list(feats.values()),
                "models": finish(totals)}

    # ---- the one run ----

    def start(self, body: dict) -> dict:
        spec, arm, qset = (str(body.get(k, "")) for k in ("agent", "arm", "qset"))
        resume = body.get("resume")
        try:
            seed = int(body.get("seed") or 0)
        except (TypeError, ValueError):
            seed = -1
        if resume:
            start = self.events(str(resume))[0]
            spec, arm, qset, seed = start["agent"], start["arm"], start["qset"], start["sampling"].get("seed", 0)
        chosen = next((s for s in self.sets()["sets"] if s["id"] == qset), None)
        if chosen is None:
            raise ApiError(400, "this question set is not here any more")
        if arm not in {w["id"] for w in chosen["workflows"]}:
            raise ApiError(400, "this question set can't run with that workflow")
        if not 0 <= seed <= 99 or not SPEC.fullmatch(spec):
            raise ApiError(400, "pick a model")
        kind = ALIASES.get(spec.partition(":")[0], spec.partition(":")[0])
        test_agents = {m["spec"] for m in self.models()["test"][chosen["target"]]}
        listed = {c["id"] for c in self.cfg.compare.get("candidates") or []}
        if kind not in (*KEYS, "ollama") and spec not in test_agents and not (chosen["target"] == "host" and spec in listed):
            raise ApiError(400, "that model can't answer this question set")
        if kind in KEYS and not any(os.environ.get(k) for k in KEYS[kind]):
            raise ApiError(400, f"no {KEYS[kind][0]} in .env. Add it, then restart the lab.")
        if not chosen["shareable"] and may_train_on_prompts(spec):
            raise ApiError(400, "This set isn't marked as made-up or public, so it isn't sent to a cloud tier that may keep or train on "
                                "prompts. Run it on a local model, or upload it again marked as made-up or public.")
        budget = make_budget(self.cfg)
        if budget.max_dollars is not None:
            try:
                budget.check_priced(spec)
            except ValueError as exc:
                raise ApiError(400, str(exc)) from None
        env = {**os.environ, "TEMPERATURE": "0.6" if seed else "0", "PYTHONUNBUFFERED": "1",
               "PYTHONPATH": os.pathsep.join(p for p in (os.environ.get("PYTHONPATH"), str(ROOT)) if p)}
        env.setdefault("OLLAMA_NUM_CTX", "8192")
        env.pop("SEED", None)
        if seed:
            env["SEED"] = str(seed)
        cmd = [sys.executable, "-m", "eval_lab.live", "--config", str(self.cfg.path), "--workdir", str(self.cfg.workdir),
               "--agent", spec, "--arm", arm, "--set", qset, *(["--resume", str(resume)] if resume else [])]
        with self._lock:
            if self.job["status"] in ("running", "stopping"):
                raise ApiError(409, "a run is already going: one at a time")
            self._proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.job = {"status": "running", "agent": spec, "arm": arm, "qset": qset, "seed": seed, "run_id": None, "message": ""}
            threading.Thread(target=self._watch, args=(self._proc, self.job), daemon=True).start()
        if sys.platform == "darwin" and shutil.which("caffeinate"):  # no sleep while it runs
            subprocess.Popen(["caffeinate", "-i", "-w", str(self._proc.pid)])
        return self.job

    def _watch(self, proc: subprocess.Popen, job: dict) -> None:
        result, last = None, ""
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("run_id "):
                job["run_id"] = line[7:]
            elif line.startswith("result "):
                result = json.loads(line[7:])
            elif line:
                last = line
        proc.wait()
        if job["agent"].startswith("ollama:"):  # free the memory
            _ollama("/api/generate", {"model": job["agent"].partition(":")[2], "keep_alive": 0})
        with self._lock:
            if result:
                job.update(result)
            elif job["status"] == "stopping":
                job.update(status="paused", message="Stopped. Finished questions are kept; Resume carries on from the next one.")
            else:
                job.update(status="failed", message=last[:300] or f"the run ended early (exit {proc.returncode})")

    def stop(self, now: bool) -> dict:
        with self._lock:
            if self.job["status"] != "running":
                raise ApiError(409, "nothing is running")
            if now:
                self.job["status"] = "stopping"
                self._proc.terminate()
            elif not self.job["run_id"]:
                raise ApiError(409, "the run is still starting; try again in a moment")
            else:
                (self.runs / f"{self.job['run_id']}.stop").touch()
                self.job["stop_after"] = True
        return self.job

    def close(self) -> None:
        """The server is going away: stop the run too. It can be resumed."""
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()

    # ---- routes ----

    def get(self, route: str, q: dict):
        if route == "events":
            after = q.get("after", "0")
            return self.events(q.get("run", ""), int(after) if after.isdigit() else 0)
        calls = {"sets": self.sets, "models": self.models, "job": lambda: self.job, "runs": self.run_list, "features": self.features,
                 "items": lambda: self.items(q.get("set", "")), "compare": lambda: self.compare(q.get("a", ""), q.get("b", "")),
                 "estimate": lambda: self.estimate(q.get("agent", ""), q.get("arm", ""), q.get("set", ""))}
        if route not in calls:
            raise ApiError(404, "not found")
        return calls[route]()

    def post(self, route: str, body: dict):
        calls = {"run": self.start, "stop": lambda b: self.stop(bool(b.get("now", True))), "upload": self.upload,
                 "add": self.add_to_set, "bars": lambda b: self.save_bars(b.get("bars") or {})}
        if route not in calls:
            raise ApiError(404, "not found")
        return calls[route](body)
