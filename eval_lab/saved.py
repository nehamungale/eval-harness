"""Saved failures: turn something the product got wrong into a case that must pass.

    lab save-failure LOG --id ID     writes a draft for a person to complete
    lab accept-case DRAFT            checks the draft and adds it to saved_cases.json

LOG is JSON or JSON Lines, one record per run of the product:

    {"id": "...", "case": {everything run_case and grade read}, "output": {"answer": ...},
     "hide": ["names to take out, such as the client's"]}
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from .config import LabConfig
from .provenance import hash_json

# Set by a person or by this module, so never copied from a log.
OWN_FIELDS = {"id", "pair", "variant", "relation", "edit", "expected", "expected_steps", "bait", "bait_steps",
              "split", "must_pass"}
DETAILS = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("link", re.compile(r"https?://\S+")),
    ("phone or account number", re.compile(r"(?<![\w.])(?!\d{4}-\d\d-\d\d)\+?\(?\d(?:[ ().-]?\d){8,}(?!\w)")),
]
# A short number and the word after it. Dates, decimals and years are left alone.
QUANTITY = re.compile(r"(?<![\w\-/.,:])(\d{1,3})(?![\w\-/:]|[.,]\d)(\s+[A-Za-z]+)?")

INSTRUCTIONS = """\
# A draft. Nothing here is tested until you run: lab accept-case {name}
#
# 1. Read every line of `case` and `twin` and take out anything that identifies a client.
#    Emails, links, long numbers and the names in the log were replaced. Others were NOT found for you.
# 2. Set `expected` in `case` to the right answer.
# 3. The twin is the same question with one deciding fact changed, so a product that ignores
#    the fact gets one of them wrong. {twin}
#    Or delete the whole `twin` section.
# 4. Say in one line what went wrong, then set both confirmations at the bottom to true.
"""


def load_saved(cfg: LabConfig) -> list[dict]:
    path = cfg.saved_cases_path
    if not path.exists():
        return []
    cases = json.loads(path.read_text())
    ids = [c.get("id") for c in cases]
    if None in ids or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: every saved case needs its own id")
    return cases


def _map_strings(value: Any, fn) -> Any:
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [_map_strings(v, fn) for v in value]
    if isinstance(value, dict):
        return {k: _map_strings(v, fn) for k, v in value.items()}
    return value


def redact(value: Any, replace: dict[str, str] | None = None) -> Any:
    """Swap the given names, then emails, links and long numbers."""
    def clean(text: str) -> str:
        for name, stand_in in (replace or {}).items():
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", lambda _: stand_in, text, flags=re.IGNORECASE)
        for kind, pattern in DETAILS:
            text = pattern.sub(f"[{kind}]", text)
        return text
    return _map_strings(value, clean)


def find_details(value: Any) -> list[str]:
    found: list[str] = []

    def look(text: str) -> str:
        found.extend(kind for kind, pattern in DETAILS if pattern.search(text))
        return text
    _map_strings(value, look)
    return sorted(set(found))


def _read_record(log: Path, record_id: str) -> dict:
    text = log.read_text()
    try:
        data = json.loads(text)
        records = data if isinstance(data, list) else [data]
    except ValueError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    matches = [r for r in records if isinstance(r, dict) and str(r.get("id")) == record_id]
    if len(matches) > 1:  # a log from Recorder has a line per step, and the text on one of them
        matches = [r for r in matches if "case" in r] or matches[:1]
    if len(matches) != 1:
        raise ValueError(f"{log} has {len(matches)} records with id {record_id!r}; expected one")
    if not isinstance(matches[0].get("case"), dict):
        raise ValueError(f'record {record_id!r} needs a "case" object holding what run_case reads (Recorder keeps it only with text=True)')
    return matches[0]


def _question_field(case: dict) -> str | None:
    for name in ("input", "question", "ticket"):
        if isinstance(case.get(name), str):
            return name
    texts = [name for name, value in case.items() if isinstance(value, str)]
    return max(texts, key=lambda name: len(case[name]), default=None)


def draft_twin(case: dict) -> dict:
    """The case with its first quantity doubled, or an unchanged copy for a person to edit."""
    twin, edit = dict(case), None
    field = _question_field(case)
    found = QUANTITY.search(case[field]) if field else None
    if found:
        number, word = found.group(1), found.group(2) or ""
        other = str(int(number) * 2 or 1)
        twin[field] = case[field][:found.start()] + other + word + case[field][found.end():]
        edit = f"{number}{word} to {other}{word}"
    return {"edit": edit, **twin, "expected": None}


def save_failure(cfg: LabConfig, log: Path, record_id: str, replace: dict[str, str] | None = None) -> Path:
    record = _read_record(log, record_id)
    names = record.get("hide") or []
    if not isinstance(names, list) or not all(isinstance(n, str) and n.strip() for n in names):
        raise ValueError(f'record {record_id!r}: "hide" must be a list of names')
    # Longest first, so "Acme Ltd" goes before "Acme". Names given on the command line win.
    replace = dict(replace or {})
    for i, name in enumerate(sorted(set(names), key=lambda n: (-len(n), n)), 1):
        replace.setdefault(name, f"[name {i}]")
    case = redact({k: v for k, v in record["case"].items() if k not in OWN_FIELDS}, replace)
    output = redact(record.get("output"), replace)
    wrong = output.get("answer", output) if isinstance(output, dict) else output
    case_id = f"saved-{hash_json(case)[:8]}"
    if case_id in {c["id"] for c in load_saved(cfg)} | {f"{c['pair']}" for c in load_saved(cfg) if c.get("pair")}:
        raise ValueError(f"this failure is already saved as {case_id}")
    twin = draft_twin(case)
    folder = cfg.workdir / "drafts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".gitignore").write_text("*\n")  # drafts may still hold client details
    path = folder / f"{case_id}.yaml"
    if path.exists():
        raise ValueError(f"{path} already exists; finish it or delete it first")
    hint = (f'The suggested change is "{twin["edit"]}". Check that it matters, then set `expected`.' if twin["edit"]
            else "Change one fact, say what in `edit`, then set `expected`.")
    path.write_text(INSTRUCTIONS.format(name=path, twin=hint) + "\n" + yaml.safe_dump({
        "id": case_id,
        "wrong_answer": wrong,
        "what_went_wrong": None,
        "case": {**case, "expected": None},
        "twin": twin,
        "right_answers_confirmed": False,
        "client_details_removed": False,
    }, sort_keys=False, allow_unicode=True, width=1000))
    return path


def accept_case(cfg: LabConfig, draft: Path, keep_details: bool = False) -> list[dict]:
    data = yaml.safe_load(draft.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("case"), dict) or not data.get("id"):
        raise ValueError(f"{draft} is not a draft from lab save-failure")
    case, twin = data["case"], data.get("twin")
    problems = []
    if case.get("expected") is None:
        problems.append("set `expected` in `case`")
    if not data.get("what_went_wrong"):
        problems.append("fill in `what_went_wrong`")
    if twin:
        if twin.get("expected") is None:
            problems.append("set `expected` in `twin`, or delete `twin`")
        if not twin.get("edit"):
            problems.append("say what changed in the twin's `edit`")
        if {k: v for k, v in twin.items() if k not in OWN_FIELDS} == {k: v for k, v in case.items() if k not in OWN_FIELDS}:
            problems.append("the twin is the same as the case; change one fact in it")
    for flag in ("right_answers_confirmed", "client_details_removed"):
        if data.get(flag) is not True:
            problems.append(f"set `{flag}` to true once you have checked")
    if not keep_details and (found := find_details(data)):
        problems.append(f"remove what looks like: {', '.join(found)} (or pass --keep-details if it is made up)")
    if problems:
        raise ValueError(f"{draft} is not ready:\n" + "\n".join(f"  - {p}" for p in problems))

    shared = {"what_went_wrong": data["what_went_wrong"], "saved": date.today().isoformat()}
    if twin:
        relation = "flip" if case["expected"] != twin["expected"] else "hold"
        new = [
            {**case, "id": f"{data['id']}-{variant}", "pair": data["id"], "variant": variant, "relation": relation,
             "edit": member.get("edit"), **{k: v for k, v in member.items() if k != "edit"}, **shared}
            for variant, member in (("a", case), ("b", twin))
        ]
    else:
        new = [{**case, "id": data["id"], **shared}]
    new[0]["wrong_answer"] = data.get("wrong_answer")
    for row in new:
        row.setdefault("gen", "saved failure")

    saved = load_saved(cfg)
    if {c["id"] for c in new} & {c["id"] for c in saved}:
        raise ValueError(f"{data['id']} is already saved")
    path = cfg.saved_cases_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([*saved, *new], indent=2, ensure_ascii=False) + "\n")
    draft.unlink()
    return new
