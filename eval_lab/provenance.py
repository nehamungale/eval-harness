"""Git, dataset, config and host fingerprints recorded on every run."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from .config import ROOT

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".lab", ".pytest_cache", "runs"}
HASH_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".toml", ".txt", ".md"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_json(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, default=str).encode()
    return sha256_bytes(blob)


def file_sha256(path: Path) -> str | None:
    try:
        return sha256_bytes(path.read_bytes())
    except OSError:
        return None


def display_path(path: Path | str | None) -> str | None:
    if path is None:
        return None
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _git(path: Path, *args: str) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(path), *args],
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.decode("utf-8", "replace")


def git_info(path: Path | str | None) -> dict:
    """Return commit, branch and dirty state, or nulls when git is unavailable."""
    if path is None:
        return {"commit": None, "branch": None, "dirty": None, "diff_hash": None, "note": "no path"}
    root = Path(path).resolve()
    if not root.exists():
        return {"commit": None, "branch": None, "dirty": None, "diff_hash": None, "note": "path missing"}
    commit = _git(root, "rev-parse", "HEAD")
    if commit is None:
        return {
            "commit": None,
            "branch": None,
            "dirty": None,
            "diff_hash": None,
            "note": "not a git checkout or git is unavailable",
        }
    branch = (_git(root, "rev-parse", "--abbrev-ref", "HEAD") or "").strip() or None
    porcelain = _git(root, "status", "--porcelain")
    dirty = bool(porcelain and porcelain.strip())
    diff = _git(root, "diff", "HEAD") or ""
    untracked = _git(root, "ls-files", "--others", "--exclude-standard") or ""
    diff_hash = sha256_bytes((diff + "\n" + untracked).encode()) if dirty else sha256_bytes(b"")
    return {
        "commit": commit.strip(),
        "branch": branch,
        "dirty": dirty,
        "diff_hash": diff_hash,
        "note": None,
    }


def tree_hash(root: Path | str | None) -> str | None:
    """Hash host source and data files so a non-git copy still fingerprints."""
    if root is None:
        return None
    base = Path(root).resolve()
    if not base.exists():
        return None
    digest = hashlib.sha256()
    files: list[Path] = []
    if base.is_file():
        files = [base]
        base = base.parent
    else:
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.suffix.lower() not in HASH_SUFFIXES:
                continue
            files.append(path)
    for path in sorted(files, key=lambda p: str(p.relative_to(base) if p.is_relative_to(base) else p)):
        rel = str(path.relative_to(base)) if path.is_relative_to(base) else path.name
        digest.update(rel.encode())
        digest.update(b"\0")
        try:
            digest.update(path.read_bytes())
        except OSError:
            digest.update(b"<unreadable>")
        digest.update(b"\0")
    return digest.hexdigest()


def module_hash(module: Any) -> str | None:
    path = getattr(module, "__file__", None)
    if not path:
        return None
    return file_sha256(Path(path))


def dataset_hash(cases: list[dict]) -> str:
    rows = sorted(cases, key=lambda c: str(c.get("id")))
    return hash_json(rows)


def case_hash(case: dict) -> str:
    return hash_json(case)


def host_fingerprint(path: Path | str | None) -> dict:
    info = git_info(path)
    info["tree_hash"] = tree_hash(path)
    return info
