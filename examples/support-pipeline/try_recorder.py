"""Two made-up weeks of the support product, to see the recorder and the report work.

    python3 examples/support-pipeline/try_recorder.py

In the second week someone moves the policy step to a cheaper model, which ignores the refund limit.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

from support_pipeline import DemoModel, handle_ticket, load_cases  # noqa: E402

from eval_lab.cli import main  # noqa: E402
from eval_lab.record import Recorder  # noqa: E402

DAY = 24 * 60 * 60


class Product:
    """Each step's model, as the product would have it configured."""

    def __init__(self, **models):
        self.sizes = models

    def name_for(self, stage):
        return f"demo:{self.sizes[stage]}"

    def complete(self, system, user, case, stage):
        return DemoModel(self.sizes[stage]).complete(system, user, case, stage)


def two_weeks(path: Path) -> None:
    clock = [1_790_000_000.0]
    log = Recorder(path, text=True, now=lambda: clock[0])  # the tickets are made up, so keeping them is fine
    weeks = [Product(triage="small", policy="large", decide="medium"), Product(triage="small", policy="medium", decide="medium")]
    cases = load_cases()
    for n in range(14 * 10):
        product, case = weeks[n // 70], cases[n % len(cases)]
        request = {"id": f"r-{n + 1}", "input": case["input"]}
        answer = handle_ticket(product, request, log)["decide"]["action"]
        log.feedback(request["id"], "accepted" if answer == case["expected"] else "rejected")
        clock[0] += DAY / 10


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else ".lab/try-recorder/ai.jsonl")
    path.unlink(missing_ok=True)
    two_weeks(path)
    raise SystemExit(main(["--config", str(HERE / "lab.yaml"), "report", str(path)]))
