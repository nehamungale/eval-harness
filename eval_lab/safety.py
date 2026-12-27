"""Shared validation for names that become file paths or HTML."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

# Arm names become plan filenames and run-log filenames. Keep them to a
# single path segment with no traversal.
ARM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
SLUG_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def validate_arm(arm: str) -> str:
    if not isinstance(arm, str) or not ARM_RE.fullmatch(arm) or ".." in arm:
        raise ValueError(
            f"invalid arm name {arm!r}: use letters, digits, '_' or '-', "
            "and do not include path separators or '..'"
        )
    return arm


def slug(value: str) -> str:
    text = SLUG_RE.sub("_", str(value)).strip("._")
    if len(text) > 80:  # pipeline specs name several models; keep filenames short but distinct
        text = f"{text[:70]}-{hashlib.sha256(str(value).encode()).hexdigest()[:8]}"
    return text or "x"


def validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id) or ".." in run_id:
        raise ValueError(f"invalid run id {run_id!r}")
    return run_id


def contained_path(path: Path, root: Path) -> Path:
    """Resolve path and require it to stay inside root."""
    resolved = path.resolve()
    base = root.resolve()
    if resolved != base and base not in resolved.parents:
        raise ValueError(f"{resolved} is outside {base}")
    return resolved


def append_sys_path(path: Path | str) -> None:
    """Add a host directory at the end of sys.path so it cannot shadow stdlib modules."""
    import sys

    text = str(Path(path).resolve())
    if text not in sys.path:
        sys.path.append(text)
