"""lab.yaml binding and related config files."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
ENV_REF = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")
# Only host-path variables may be interpolated. Secrets must never land in
# config values, Inspect log names, or recorded paths.
ALLOWED_ENV = {"LEGAL_EVAL_PATH", "TOY_AGENT_PATH"}
SECRET_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")


def _allowed_env(name: str) -> bool:
    if name.endswith(SECRET_SUFFIXES):
        return False
    return name in ALLOWED_ENV or name.endswith("_PATH")


def expand(value: Any) -> Any:
    if isinstance(value, str):
        def repl(m: re.Match[str]) -> str:
            name = m.group(1)
            if not _allowed_env(name):
                raise ValueError(
                    f"refusing to expand ${{{name}}} in lab.yaml: only host path "
                    "variables such as LEGAL_EVAL_PATH and TOY_AGENT_PATH are allowed"
                )
            return os.environ.get(name, m.group(2) if m.group(2) is not None else "")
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
        self.pin = data.get("pin")
        self.pipeline = data.get("pipeline") or {}
        self.check = data.get("check") or {}
        self.providers = data.get("providers") or {}
        self.ui = data.get("ui") or {}
        self.seed = int(data.get("seed", 0))
        work = data.get("workdir") or ".lab"
        self.workdir = _resolve_workdir(path, work)

    @property
    def runs_dir(self) -> Path:
        return self.workdir / "runs"

    @property
    def cache_dir(self) -> Path:
        return self.workdir / "cache"

    @property
    def pinned_path(self) -> Path:
        """Where the chosen setup lives. Set `pin` in lab.yaml to keep it in Git, next to the config."""
        return self.dir / self.pin if self.pin else self.workdir / "pinned.yaml"

    @property
    def saved_cases_path(self) -> Path:
        """Failures saved as must-pass cases, kept in Git next to the config."""
        return self.dir / (self.data.get("saved_cases") or "saved_cases.json")

    @property
    def inspect_log_dir(self) -> Path:
        return self.workdir / "inspect"


def _installed_in_site_packages() -> bool:
    parts = set(ROOT.parts)
    return "site-packages" in parts or "dist-packages" in parts


def _resolve_workdir(config_path: Path, work: str) -> Path:
    """Relative workdir stays at the checkout root so any cwd shares .lab.

    A non-editable install would otherwise write into site-packages, so in that
    case the workdir is resolved next to the config file.
    """
    p = Path(work)
    if p.is_absolute():
        return p
    if _installed_in_site_packages():
        return (config_path.parent / p).resolve()
    return (ROOT / p).resolve()


def load_config(path: str | Path | None = None) -> LabConfig:
    cfg_path = Path(path).resolve() if path else default_config_path()
    return LabConfig(cfg_path, load_yaml(cfg_path))
