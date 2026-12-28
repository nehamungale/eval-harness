"""Record what the product's AI steps did, one JSON line each, for `lab report`.

    log = Recorder("logs/ai.jsonl")

    with log.step("r-812", "triage", "openai:gpt-5.4-mini") as step:
        reply = call_the_model()
        step.usage = {"in": 210, "out": 18}

    log.feedback("r-812", "rejected")   # when the person edits, rejects or redoes the answer

This file needs only Python's standard library, so a product can copy it instead of installing eval-harness.
It never keeps prompts, answers or error messages unless you pass text=True, and a full disk or a bad
path never stops the product: the line is dropped and a warning is logged.
"""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

VERDICTS = ("accepted", "edited", "rejected", "redone")


class Step:
    """What the product fills in while a step runs. All of it is optional."""

    def __init__(self):
        self.usage: dict = {}         # tokens: {"in": 210, "out": 18}
        self.prompt: str | None = None  # a version name such as "v3", never the prompt itself
        # Kept only with text=True. Set them on the last step of a request, for `lab save-failure`.
        self.case: dict | None = None   # everything run_case reads
        self.output: object = None
        self.hide: list[str] = []       # names to take out, such as the client's


class Recorder:
    def __init__(self, path: str | Path, text: bool = False, now=time.time):
        self.path, self.text, self.now = Path(path), text, now

    @contextmanager
    def step(self, request: str, feature: str, model: str):
        """Time one AI step. An error is recorded by its type, then raised as usual."""
        step, started, error = Step(), time.perf_counter(), None
        try:
            yield step
        except BaseException as exc:
            error = type(exc).__name__  # the message could hold client text
            raise
        finally:
            row = {"id": request, "feature": feature, "model": model, "seconds": round(time.perf_counter() - started, 3),
                   "usage": step.usage, "prompt": step.prompt, "error": error}
            if self.text and step.case is not None:
                row.update(case=step.case, output=step.output, hide=step.hide)
            self._write(row)

    def feedback(self, request: str, verdict: str) -> None:
        """What the person did with the final answer. If they change their mind, the last one counts."""
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}")
        self._write({"id": request, "feedback": verdict})

    def _write(self, row: dict) -> None:
        try:
            when = datetime.fromtimestamp(self.now(), timezone.utc).isoformat(timespec="seconds")
            line = json.dumps({"at": when, **{k: v for k, v in row.items() if v is not None}}, ensure_ascii=False) + "\n"
            if not self.path.parent.exists():
                self.path.parent.mkdir(parents=True)
                (self.path.parent / ".gitignore").write_text("*\n")  # logs do not belong in Git
            # One write per line, so several processes can share the file. Only this user can read it.
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line.encode())
            finally:
                os.close(fd)
        except Exception as exc:
            logging.getLogger(__name__).warning("AI step not recorded: %s", type(exc).__name__)
