"""Locate private host checkouts for tests and adapters."""
from __future__ import annotations

import os
from pathlib import Path

from .config import ROOT


def _candidates(env_name: str, default: str, sibling_name: str) -> list[Path]:
    out: list[Path] = []
    env = os.environ.get(env_name)
    if env:
        out.append(Path(env))
    out.append(Path(default))
    out.append(ROOT.parent / sibling_name)
    seen: set[Path] = set()
    unique = []
    for path in out:
        resolved = path.expanduser()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def find_legal_eval() -> Path | None:
    for path in _candidates("LEGAL_EVAL_PATH", "/agent/repos/legal-eval", "legal-eval"):
        if (path / "legaleval").exists() or (path / "data" / "items.json").exists():
            return path
    return None


def find_toy_agent() -> Path | None:
    for path in _candidates("TOY_AGENT_PATH", "/agent/repos/toy-agent-eval", "toy-agent-eval"):
        if (path / "toy_agent").exists():
            return path
    return None


LEGAL_MISSING = (
    "legal-eval checkout missing; set LEGAL_EVAL_PATH to a clone of the private "
    "legal-eval repo (gh repo clone nehamungale/legal-eval)"
)
