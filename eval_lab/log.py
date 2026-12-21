"""JSONL event logs and run summaries."""
from __future__ import annotations

import json
import time
from pathlib import Path


class EventLog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive create: a colliding run_id must fail rather than overwrite.
        self.f = path.open("x")
        self.t0 = time.time()
        self.seq = 0

    def __call__(self, type_: str, **kw) -> None:
        self.seq += 1
        rec = {"seq": self.seq, "t": round(time.time() - self.t0, 3), "type": type_, **kw}
        self.f.write(json.dumps(rec, default=str) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            break
    return out
