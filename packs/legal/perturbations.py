"""Legal pack supplies which edits make a twin. The core only scores flip/hold."""
from __future__ import annotations

# Mirrors legaleval.generators twin edits. The host already materialises pairs
# in items.json; this table is the pack's record of which edit belongs to which trap.
EDITS = {
    "version_in_force": "move the event date across the statute-version boundary",
    "deadline": "move the event date across the statute-version boundary",
    "tempting_newer": "move the event date across the commencement boundary",
    "overruled_case": "move the request date across the overruling date",
    "forum_scope": "switch which agreement the question is about",
    "defined_term": "switch which agreement's definition applies",
    "role_tracking": "swap who holds the role",
    "source_discipline": "change the fact from alleged to established, or the reverse",
}


def edit_for(gen: str) -> str | None:
    return EDITS.get(gen)


def annotate(item: dict) -> dict:
    row = dict(item)
    row.setdefault("perturbation", edit_for(item.get("gen") or ""))
    return row
