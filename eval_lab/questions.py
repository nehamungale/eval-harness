"""Your own question sets: upload a CSV or JSON in the lab, run a model on it, and grade it by code.

One row per question. Columns (CSV header or JSON keys):
  feature      required. The product feature it tests, e.g. "Returns". Scores are added up per feature.
  question     required.
  answer       required. yes/no, one of the options, a number or a date (YYYY-MM-DD).
  options      for a pick-one question: the choices, separated by |
  context      optional. The text the question is about. Sent with the question.
  id           optional. Made up when missing.
  twin         optional. Give two questions the same twin name to score them as a pair.
  severity     optional: severe or moderate. How bad a confident wrong answer would be.

Sets are saved under the project's workdir (.lab/, which Git ignores), so they are never committed.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
from pathlib import Path

from .providers import make_provider, parse_json
from .provenance import hash_json

NAME = re.compile(r"[a-z0-9][a-z0-9\-]{0,39}")
MAX_ROWS = 2000
UNSURE = "undetermined"
SAMPLE = Path(__file__).resolve().parent / "ui" / "sample-questions.csv"

SYSTEM = ("You answer one question. Use the text provided and any rule stated in the question. "
          "Reply with one JSON object and nothing else.")
ANSWER_FMT = 'Return {"answer": <answer>, "reasoning": "<one to three sentences>"}.'
HINT = {"label": "Answer with exactly one of: {options}.", "yesno": 'Answer "yes" or "no".',
        "number": "Answer with a number only.", "date": "Answer with a date as YYYY-MM-DD."}
ABSTAIN = f' If the text does not let you decide, answer "{UNSURE}".'
STEPS = ("Before answering, work through these steps: 1. Say what exactly is being asked. 2. List the facts that matter, "
         "and leave out anything only claimed. 3. Find the rule or term that applies. 4. Apply it to the facts. "
         "5. Check the answer against the text.")
WORKFLOWS = [
    {"id": "direct", "name": "One call", "nodes": [
        {"id": "answer", "name": "Answer", "tip": "One call: the text and the question in, an answer out. No checks."}]},
    {"id": "plan_prompt", "name": "Steps in prompt", "nodes": [
        {"id": "answer", "name": "Answer", "tip": "One call with five steps written into the prompt. Nothing checks that the model followed them.",
         "inside": ["What is being asked", "Facts that matter", "Rule or term that applies", "Apply it", "Check against the text"]}]},
]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "feature"


def parse(text: str) -> list[dict]:
    """JSON (a list of objects) or CSV with a header row."""
    text = text.lstrip("\ufeff").strip()
    if "\ufffd" in text:
        raise ValueError("some characters are garbled; in Excel, save it as 'CSV UTF-8'")
    if text.startswith(("[", "{")):
        rows = json.loads(text)
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise ValueError("JSON must be a list of objects")
        return rows
    header = text.partition("\n")[0]
    return list(csv.DictReader(io.StringIO(text), delimiter=";" if header.count(";") > header.count(",") else ","))


def _cell(value) -> str:
    if isinstance(value, list):
        return "|".join(str(v) for v in value)
    return "" if value is None else str(value).strip()


def _is_date(text: str) -> bool:
    try:
        return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", text)) and bool(dt.date.fromisoformat(text))
    except ValueError:
        return False


def _kind(answer: str, options: list[str]) -> tuple[str, str, str] | None:
    """(type, right answer, a wrong answer for the bait test agent), or None when code can't grade it."""
    low = answer.lower()
    if options:
        match = next((o for o in options if o.lower() == low), None)
        wrong = next((o for o in options if o.lower() != low), None)
        return ("label", match, wrong) if match and wrong else None
    if low in ("yes", "no"):
        return "yesno", low, "no" if low == "yes" else "yes"
    if low == UNSURE:
        return "yesno", low, "yes"
    if re.fullmatch(r"-?\d+(\.\d+)?", answer):
        return "number", answer, str(float(answer) + 1)
    if _is_date(answer):
        return "date", answer, (dt.date.fromisoformat(answer) - dt.timedelta(days=1)).isoformat()
    return None


def to_items(name: str, rows: list[dict]) -> tuple[list[dict], list[str]]:
    """Check every row. Returns (items, problems)."""
    items, errs, ids, twins = [], [], set(), {}
    if len(rows) > MAX_ROWS:
        return [], [f"{len(rows)} rows: at most {MAX_ROWS}"]
    for n, raw in enumerate(rows, 1):
        where = f"row {n}"
        if raw.get(None):
            errs.append(f"{where}: more columns than the header; put quotes around text that has commas")
            continue
        r = {str(k).strip().lower(): _cell(v) for k, v in raw.items() if k}
        if not any(r.values()):
            continue
        feature, question, answer = r.get("feature", ""), r.get("question", ""), r.get("answer", "")
        if not (feature and question and answer):
            errs.append(f"{where}: feature, question and answer are all needed")
            continue
        options = [o.strip() for o in r.get("options", "").split("|") if o.strip()]
        kind = _kind(answer, options)
        if not kind:
            errs.append(f"{where}: answer '{answer[:40]}' is not one of the options, or there is only one option" if options else
                        f"{where}: answer '{answer[:40]}' can't be graded by code; use yes/no, options, a number or a date")
            continue
        severity = r.get("severity", "").lower() or None
        if severity not in (None, "severe", "moderate"):
            errs.append(f"{where}: severity must be severe or moderate")
            continue
        item_id = r.get("id") or f"{name}-{n:04d}"
        if not re.fullmatch(r"[\w.\-]{1,80}", item_id) or item_id in ids:
            errs.append(f"{where}: id '{item_id[:80]}' is not usable or repeats")
            continue
        ids.add(item_id)
        item = {"id": item_id, "pair": item_id, "variant": None, "gen": slug(feature), "feature": slug(feature),
                "feature_name": feature, "question": question, "context": r.get("context", ""), "answer_type": kind[0],
                "options": options or None, "expected": kind[1], "bait": kind[2], "severity": severity}
        items.append(item)
        if r.get("twin"):
            twins.setdefault(r["twin"].lower(), (r["twin"], []))[1].append(item)
    for twin, members in twins.values():
        if len(members) != 2:
            errs.append(f"twin '{twin}' is used by {len(members)} question(s); it needs exactly 2")
            continue
        for item, variant in zip(members, "ab"):
            item.update(pair=f"twin:{twin.lower()}", variant=variant)
    return items, errs if items or errs else ["no rows"]


# ---- saved sets -----------------------------------------------------------------------------

class Sets:
    """Uploaded sets, one folder each: items.json and meta.json."""

    def __init__(self, folder: Path):
        self.folder = folder

    def _dir(self, name: str) -> Path:
        if not NAME.fullmatch(name):
            raise ValueError("name: lowercase letters, numbers and dashes, up to 40")
        return self.folder / name

    def names(self) -> list[str]:
        return sorted(p.parent.name for p in self.folder.glob("*/items.json") if NAME.fullmatch(p.parent.name))

    def items(self, name: str) -> list[dict]:
        return json.loads((self._dir(name) / "items.json").read_text(encoding="utf-8"))

    def meta(self, name: str) -> dict:
        return json.loads((self._dir(name) / "meta.json").read_text(encoding="utf-8"))

    def _write(self, name: str, items: list[dict], meta: dict) -> None:
        folder = self._dir(name)
        folder.mkdir(parents=True, exist_ok=True)
        # items.json last: a folder without it is not a set.
        (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        (folder / "items.json").write_text(json.dumps(items, indent=1) + "\n", encoding="utf-8")

    def _free_name(self, name: str) -> str:
        """The name, or name-1, name-2 and so on when it is taken, so runs on the first set stay comparable."""
        new, n = name, 0
        while self._dir(new).exists():
            n += 1
            new = f"{name[:39 - len(str(n))]}-{n}"
        return new

    def save(self, name: str, text: str, shareable: bool) -> dict:
        """Save a set. Raises ValueError, whose second argument lists the problems by row."""
        self._dir(name)
        try:
            rows = parse(text)
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"could not read the file: {exc}") from None
        items, errs = to_items(name, rows)
        if errs:
            raise ValueError(f"{len(errs)} problem{'s' if len(errs) > 1 else ''}, nothing saved", errs[:30])
        new = self._free_name(name)
        self._write(new, items, {"target": "upload", "shareable": bool(shareable)})
        return {"name": new, "renamed_from": name if new != name else None, "n": len(items),
                "features": sorted({i["feature_name"] for i in items})}

    def add(self, name: str, item: dict, target: str, shareable: bool) -> int:
        """Copy one question into a set, made if missing. Returns how many it now has."""
        items = self.items(name) if name in self.names() else []
        if any(i["id"] == item["id"] for i in items):
            raise ValueError("already in that set")
        meta = self.meta(name) if items else {"target": target, "shareable": True}
        meta["shareable"] = bool(meta["shareable"] and shareable)  # one private question makes the set private
        items.append({**item, "pair": item["id"], "variant": None})
        self._write(name, items, meta)
        return len(items)


def sample_items() -> list[dict]:
    items, errs = to_items("sample", parse(SAMPLE.read_text(encoding="utf-8")))
    if errs:
        raise ValueError(f"the sample set is broken: {errs}")
    return items


# ---- running and grading --------------------------------------------------------------------

def prompt(item: dict, steps: bool) -> str:
    parts = [f"TEXT:\n{item['context']}"] if item.get("context") else []
    parts.append(f"QUESTION: {item['question']}\n"
                 + HINT[item["answer_type"]].format(options=", ".join(item.get("options") or [])) + ABSTAIN)
    return "\n\n".join([*parts, *([STEPS] if steps else []), ANSWER_FMT])


def normalize(answer, kind: str):
    if answer is None or isinstance(answer, (dict, list)):
        return None
    if isinstance(answer, bool):
        answer = "yes" if answer else "no"
    text = str(answer).strip()
    low = text.lower().rstrip(".")
    if low == UNSURE:
        return UNSURE
    if kind == "number":
        try:
            return float(text.replace(",", ""))
        except ValueError:
            return text or None
    return (text if kind == "date" else low) or None


class UploadTarget:
    """Runs and grades uploaded questions, with the same methods as a Binding to a product."""

    grade_stage = None

    def make_agent(self, spec: str):
        return make_provider(spec)

    def load_plan(self, arm: str) -> dict:
        if arm not in {w["id"] for w in WORKFLOWS}:
            raise ValueError(f"uploaded questions run with {' or '.join(w['name'] for w in WORKFLOWS)}")
        return {"plan_id": arm}

    def run_case(self, case: dict, *, agent, plan: dict, settings: dict) -> dict:
        text, usage = agent.complete(SYSTEM, prompt(case, plan["plan_id"] == "plan_prompt"), case, "answer")
        try:
            output, error = parse_json(text), None
        except ValueError:
            output, error = {}, "reply cut off by the output limit" if usage.get("truncated") else "no JSON answer in the reply"
        return {"output": output, "usage": usage, "extra": {"error": error}}

    def grade(self, case: dict, output: dict, extra: dict | None = None) -> dict:
        kind = case["answer_type"]
        got = normalize(output.get("answer"), kind)
        correct = got is not None and got == normalize(case["expected"], kind)
        return {"answer": output.get("answer"), "expected": case["expected"], "correct": correct,
                "outcome": "right" if correct else "abstained" if got == UNSURE else "no answer" if got is None else "wrong",
                "tag": (extra or {}).get("error")}

    def fingerprint(self) -> str:
        """Changes when the prompt text does, so runs on different prompts are never mixed up."""
        return hash_json([SYSTEM, ANSWER_FMT, HINT, ABSTAIN, STEPS])[:12]
