"""Rough lab init: find host entrypoints, propose a binding, sample cases, draft graders."""
from __future__ import annotations

import ast
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import yaml

ENTRY_NAMES = {
    "load_cases", "load_items", "run_case", "run_item", "run", "grade", "complete",
    "make", "evaluate", "score",
}
CASE_GLOBS = ("**/items.json", "**/cases.json", "**/*dataset*.json", "**/*.jsonl", "**/*.csv")


TEST_GLOBS = ("test_*.py", "*_test.py", "*.test.[jt]s*", "*.spec.[jt]s*")
MODEL_WORDS = re.compile(r"openai|anthropic|gemini|ollama|litellm|langchain|\bllm|prompt|\.complete\(|scripted:", re.I)
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "runs", "ui"}


def _py_files(root: Path) -> list[Path]:
    out = []
    for path in root.rglob("*.py"):
        if SKIP_DIRS & set(path.parts):
            continue
        out.append(path)
    return out


def find_entrypoints(root: Path) -> list[dict]:
    found = []
    for path in _py_files(root):
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in ENTRY_NAMES:
                found.append({
                    "file": str(path.relative_to(root)),
                    "function": node.name,
                    "args": [a.arg for a in node.args.args],
                })
            if isinstance(node, ast.ClassDef) and node.name.lower() in {"agent", "runner", "eval"}:
                found.append({"file": str(path.relative_to(root)), "class": node.name})
    return found


def find_case_files(root: Path) -> list[str]:
    hits = []
    for pattern in CASE_GLOBS:
        for path in root.glob(pattern):
            if any(p in {".git", "runs", "node_modules"} for p in path.parts):
                continue
            hits.append(str(path.relative_to(root)))
    def rank(p: str) -> tuple:
        if p in {"data/items.json", "data/cases.json", "items.json", "cases.json"}:
            return (0, p)
        if "/fresh/" in p or "/probe/" in p or "/legalbench/" in p:
            return (2, p)
        return (1, p)
    return sorted(set(hits), key=rank)[:20]


def find_model_tests(root: Path) -> tuple[int, list[str]]:
    """How many test files the host has, and which of them seem to cover a model step."""
    files = sorted({p for pattern in TEST_GLOBS for p in root.rglob(pattern)
                    if not SKIP_DIRS & set(p.relative_to(root).parts)})
    hits = [str(p.relative_to(root)) for p in files if MODEL_WORDS.search(p.read_text(errors="replace"))]
    return len(files), hits


def sample_cases(root: Path, files: list[str], n: int = 4) -> list[dict]:
    samples = []
    for rel in files:
        path = root / rel
        try:
            if path.suffix == ".json":
                data = json.loads(path.read_text())
                rows = data if isinstance(data, list) else data.get("items") or data.get("cases") or []
            elif path.suffix == ".jsonl":
                rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            else:
                continue
        except (OSError, ValueError):
            continue
        for row in rows[:n]:
            if isinstance(row, dict):
                samples.append({k: row.get(k) for k in ("id", "question", "input", "expected", "pair", "answer") if k in row or k in ("id",)})
        if samples:
            break
    return samples[:n]


def draft_binding(root: Path, entrypoints: list[dict], case_files: list[str]) -> dict:
    funcs = {e.get("function") for e in entrypoints}
    protocol = {"load_cases", "run_case", "grade"} <= funcs
    module = None
    for e in entrypoints:
        if e.get("function") in {"run_case", "load_cases", "grade", "run"}:
            module = e["file"].removesuffix(".py").replace("/", ".")
            break
    return {
        "name": root.name,
        "host": {"path": str(root), "sys_path": True},
        "target": {
            "module": module or "eval_api",
            "load_cases": "load_cases" if protocol or "load_cases" in funcs else "load_items",
            "run_case": "run_case" if "run_case" in funcs else "run",
            "grade": "grade" if "grade" in funcs else "score",
            "protocol": protocol,
        },
        "dataset": {"source": case_files[0] if case_files else None},
        "pairs": {"group_by": "pair", "expect": "flip_or_hold"},
        "grader": {"kind": "host", "draft": True},
        "check": {"metric": "pair_consistency", "threshold": 0.0, "repeats": 3, "passes": 2},
        "_draft": True,
        "_note": "Draft for a person to accept or reject. Nothing here is pinned.",
    }


def draft_grader() -> str:
    return '''"""Draft grader. Accept or reject before using it in lab.yaml."""

def grade(case, output, extra=None):
    got = (output or {}).get("answer")
    expected = case.get("expected")
    correct = got is not None and str(got).strip().lower() == str(expected).strip().lower()
    return {"answer": got, "expected": expected, "correct": correct}
'''


def init_host(host: Path, out_dir: Path | None = None) -> Path:
    host = host.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    dest = out_dir or (Path.cwd() / "drafts" / f"{host.name}-{stamp}")
    dest.mkdir(parents=True, exist_ok=True)
    entrypoints = find_entrypoints(host)
    case_files = find_case_files(host)
    samples = sample_cases(host, case_files)
    n_tests, model_tests = find_model_tests(host)
    binding = draft_binding(host, entrypoints, case_files)
    (dest / "lab.yaml").write_text(yaml.safe_dump(binding, sort_keys=False))
    (dest / "entrypoints.json").write_text(json.dumps(entrypoints, indent=2))
    (dest / "sample_cases.json").write_text(json.dumps(samples, indent=2))
    (dest / "grader_draft.py").write_text(draft_grader())
    template = Path(__file__).resolve().parent / "templates" / "eval-check.yml"
    (dest / "eval-check.yml").write_text(template.read_text())
    report = [
        f"# lab init draft for {host.name}",
        "",
        "Review these drafts. Accept by copying lab.yaml into place; reject by deleting this folder.",
        "",
        f"- Entrypoints found: {len(entrypoints)}",
        f"- Case files found: {', '.join(case_files) or 'none'}",
        f"- Sample cases: {len(samples)}",
        f"- Test files found: {n_tests}, of which {len(model_tests)} mention a model or prompt",
        "",
        "## Existing tests",
        "",
        "Keep a test where it is if it gives the same result with no model involved. Where one of these holds",
        "good inputs and right answers, load that data in load_cases instead of writing it again.",
        "This is a word search, so it can miss tests or list ones that do not matter.",
        "",
        *([f"- {path}" for path in model_tests] or ["- none mention a model or prompt"]),
        "",
        "## Next",
        "",
        "Assumed generic host protocol if those functions exist: load_cases, run_case, grade.",
        "To run the check on every pull request, follow the notes at the top of eval-check.yml.",
        "legal-eval uses a pack adapter instead, because its runner is plan-oriented.",
    ]
    (dest / "REPORT.md").write_text("\n".join(report) + "\n")
    (dest / "STATUS").write_text("pending_review\n")
    return dest
