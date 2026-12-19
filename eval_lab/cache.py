"""Result cache keyed by model, prompt, settings and plan.

Changing one arm re-runs only that arm. Inspect's own generate cache is used
when a call goes through Inspect models.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def cache_key(model: str, prompt: str, settings: dict, plan: str, extra: dict | None = None) -> str:
    blob = json.dumps(
        {"model": model, "prompt": prompt, "settings": settings, "plan": plan, "extra": extra or {}},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


class ResultCache:
    def __init__(self, directory: Path):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def set(self, key: str, value: Any) -> None:
        self._path(key).write_text(json.dumps(value, default=str))
