"""lab.yaml binding and related config files."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
ENV_REF = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def expand(value: Any) -> Any:
    if isinstance(value, str):
        def repl(m: re.Match[str]) -> str:
            return os.environ.get(m.group(1), m.group(2) if m.group(2) is not None else "")
        return ENV_REF.sub(repl, value)
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    return value


def load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a mapping")
    return expand(data)


def resolve_path(base: Path, value: str | None) -> Path | None:
    if not value:
        return None
    p = Path(value)
    return p if p.is_absolute() else (base / p).resolve()


def default_config_path() -> Path:
    env = os.environ.get("LAB_CONFIG")
    if env:
        return Path(env).resolve()
    for candidate in (Path.cwd() / "lab.yaml", ROOT / "lab.yaml", ROOT / "packs" / "legal" / "lab.yaml"):
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError("no lab.yaml found; pass --config")


class LabConfig:
    def __init__(self, path: Path, data: dict):
        self.path = path
        self.dir = path.parent
        self.data = data
        self.name = data.get("name") or path.parent.name
        host = data.get("host") or {}
        self.host_path = resolve_path(self.dir, host.get("path")) if host.get("path") else None
        self.host_sys_path = bool(host.get("sys_path", True))
        self.target = data.get("target") or {}
        self.dataset = data.get("dataset") or {}
        self.pairs = data.get("pairs") or {}
        self.plans = data.get("plans") or {}
        self.grader = data.get("grader") or {}
        self.metrics = data.get("metrics") or {}
        self.compare = data.get("compare") or {}
        self.check = data.get("check") or {}
        self.providers = data.get("providers") or {}
        self.ui = data.get("ui") or {}
        self.seed = int(data.get("seed", 0))
        work = data.get("workdir") or ".lab"
        self.workdir = resolve_path(ROOT, work) if not Path(work).is_absolute() else Path(work)
        if self.workdir is None:
            self.workdir = ROOT / ".lab"

    @property
    def runs_dir(self) -> Path:
        return self.workdir / "runs"

    @property
    def cache_dir(self) -> Path:
        return self.workdir / "cache"

    @property
    def pinned_path(self) -> Path:
        return self.workdir / "pinned.yaml"

    @property
    def inspect_log_dir(self) -> Path:
        return self.workdir / "inspect"


def load_config(path: str | Path | None = None) -> LabConfig:
    cfg_path = Path(path).resolve() if path else default_config_path()
    return LabConfig(cfg_path, load_yaml(cfg_path))
