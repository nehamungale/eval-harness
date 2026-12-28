"""lab report: what the recorded AI steps say about speed, cost, errors and answers people changed."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from math import sqrt
from pathlib import Path
from statistics import mean, median

from .budget import Prices

ENOUGH = 20  # fewer steps than this in either period is too few to call a change


def read_log(path: Path) -> tuple[list[dict], dict[str, str], int]:
    """(steps, {request: what the person did}, lines that could not be read)."""
    steps, verdicts, bad = [], {}, 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            row["at"] = datetime.fromisoformat(row["at"]).astimezone(timezone.utc)
            row["id"]
            if "feedback" in row:
                verdicts[row["id"]] = row["feedback"]
            else:
                row["feature"], row["model"], float(row["seconds"])
                steps.append(row)
        except (ValueError, KeyError, TypeError):
            bad += 1  # for example a line cut off by a crash
    return steps, verdicts, bad


def measure(steps: list[dict], prices: Prices) -> dict:
    good = [s for s in steps if not s.get("error")]
    final = [s for s in steps if s["final"]]
    priced = all(prices.rates(s["model"]) for s in steps) and all(s.get("usage") for s in good)
    return {
        "steps": len(steps),
        "errors": sum(bool(s.get("error")) for s in steps),
        "error_types": dict(Counter(s["error"] for s in steps if s.get("error")).most_common()),
        "seconds": median(s["seconds"] for s in good) if good else None,
        "per_1000": 1000 * mean(prices.cost(s["model"], s.get("usage") or {}) for s in steps) if priced and steps else None,
        "answers": len(final),  # the last step of a request gives the answer a person sees
        "changed": sum(s["verdict"] not in (None, "accepted") for s in final),
    }


def _rate_up(bad: int, n: int, bad_before: int, n_before: int) -> bool:
    """Up by at least 2 points, and by more than chance usually gives (about 1 in 40)."""
    if min(n, n_before) < ENOUGH:
        return False
    now, before, both = bad / n, bad_before / n_before, (bad + bad_before) / (n + n_before)
    spread = sqrt(both * (1 - both) * (1 / n + 1 / n_before))
    return now - before >= 0.02 and now - before > 2 * spread


def got_worse(now: dict, before: dict) -> list[str]:
    found = []
    for name, count, total in (("errors", "errors", "steps"), ("answers people changed", "changed", "answers")):
        if _rate_up(now[count], now[total], before[count], before[total]):
            found.append(f"{name} up from {before[count] / before[total]:.0%} to {now[count] / now[total]:.0%}")
    if min(now["steps"], before["steps"]) >= ENOUGH:
        for name, key, show in (("time", "seconds", "{:.1f}s"), ("cost per 1,000", "per_1000", "${:.2f}")):
            if now[key] and before[key] and now[key] >= 1.25 * before[key] and (key != "seconds" or now[key] - before[key] >= 0.1):
                found.append(f"{name} up from {show.format(before[key])} to {show.format(now[key])}")
    return found


def report(path: Path, prices: Prices, days: int = 7) -> dict:
    """The latest `days` days in the log against the same length of time before them."""
    if days < 1:
        raise ValueError("--days must be 1 or more")
    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    steps, verdicts, bad = read_log(path)
    if not steps:
        raise ValueError(f"{path} has no recorded steps")
    last = {s["id"]: i for i, s in enumerate(steps)}
    for i, s in enumerate(steps):
        s["final"] = last[s["id"]] == i and not s.get("error")
        s["verdict"] = verdicts.get(s["id"]) if s["final"] else None
    end = max(s["at"] for s in steps)
    start = end - timedelta(days=days)
    now = [s for s in steps if s["at"] > start]
    before = [s for s in steps if start - timedelta(days=days) < s["at"] <= start]

    by_row, by_feature, old_feature = defaultdict(list), defaultdict(list), defaultdict(list)
    for s in now:
        by_row[s["feature"], s["model"]].append(s)
        by_feature[s["feature"]].append(s)
    for s in before:
        old_feature[s["feature"]].append(s)
    worse, swapped = {}, []
    for feature, rows in by_feature.items():  # across models, so swapping the model is compared too
        if found := got_worse(measure(rows, prices), measure(old_feature[feature], prices)):
            worse[feature] = found
        for name in ("model", "prompt"):  # listed for every feature: a bad answer often starts in an earlier step
            was, is_ = (sorted({str(s[name]) for s in group if s.get(name)}) for group in (old_feature[feature], rows))
            if was and is_ and was != is_:
                swapped.append(f"{feature}: {name} was {', '.join(was)}, now {', '.join(is_)}")
    return {
        "from": start, "to": end, "days": days, "unreadable": bad,
        "rows": [{"feature": f, "model": m, **measure(rows, prices)} for (f, m), rows in by_row.items()],
        "worse": worse,
        "swapped": swapped,
        "too_few": sorted(f for f in by_feature if min(len(by_feature[f]), len(old_feature[f])) < ENOUGH),
        "changed": [{"id": s["id"], "verdict": s["verdict"], "text": isinstance(s.get("case"), dict)}
                    for s in reversed(now) if s["verdict"] not in (None, "accepted")],
    }


def show(result: dict, log: Path) -> str:
    lines = [f"{result['from']:%d %b} to {result['to']:%d %b}, against the {result['days']} days before", ""]
    table = [("feature", "model", "steps", "errors", "time", "per 1,000", "changed")]
    for r in result["rows"]:
        table.append((r["feature"], r["model"], str(r["steps"]),
                      f"{r['errors']}" + (f" ({', '.join(r['error_types'])})" if r["errors"] else ""),
                      "n/a" if r["seconds"] is None else f"{r['seconds']:.1f}s",
                      "n/a" if r["per_1000"] is None else f"${r['per_1000']:.2f}",
                      f"{r['changed']} of {r['answers']}" if r["answers"] else "-"))
    widths = [max(map(len, column)) for column in zip(*table)]
    lines += ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in table]
    lines += ["", "Got worse:" if result["worse"] else "Nothing got clearly worse."]
    lines += [f"  {feature}: {'; '.join(found)}" for feature, found in result["worse"].items()]
    if result["swapped"]:
        lines += ["What changed in the setup, which may be why:" if result["worse"] else "What changed in the setup:",
                  *(f"  {change}" for change in result["swapped"])]
    if result["too_few"]:
        lines.append(f"Too few steps to compare (under {ENOUGH} in one of the periods): {', '.join(result['too_few'])}")
    if changed := result["changed"]:
        lines += ["", f"Answers people changed ({len(changed)}, newest first):"]
        lines += [f"  {c['id']}  {c['verdict']}{'' if c['text'] else '  (text not recorded)'}" for c in changed[:10]]
        if with_text := next((c for c in changed if c["text"]), None):
            lines.append(f"Turn one into a test: lab save-failure {log} --id {with_text['id']}")
    if result["unreadable"]:
        lines.append(f"\n{result['unreadable']} lines could not be read and were left out")
    return "\n".join(lines)
