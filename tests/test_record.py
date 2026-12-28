"""The recorder, the report, and turning a recorded bad answer into a must-pass case."""
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from eval_lab.budget import Prices
from eval_lab.check import CheckFailed, check
from eval_lab.cli import main
from eval_lab.config import load_config
from eval_lab.record import Recorder
from eval_lab.report import report, show
from eval_lab.saved import accept_case, save_failure

ROOT = Path(__file__).resolve().parent.parent
PRICES = Prices([{"id": "m:big", "price": 5}, {"id": "m:small", "price": 1}])
DAY = 24 * 60 * 60


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _write(path, day, n, **fields):
    with path.open("a") as f:
        for i in range(n):
            row = {"at": f"2026-05-{day:02d}T10:00:{i % 60:02d}+00:00", "id": f"d{day}-{i}", "feature": "triage", "model": "m:big",
                   "seconds": 1.0, "usage": {"in": 100, "out": 0}, **fields}
            f.write(json.dumps(row) + "\n")


def _feedback(path, day, n, verdict="rejected"):
    with path.open("a") as f:
        for i in range(n):
            f.write(json.dumps({"at": f"2026-05-{day:02d}T11:00:00+00:00", "id": f"d{day}-{i}", "feedback": verdict}) + "\n")


def test_no_text_is_kept_unless_asked_for(tmp_path):
    for text in (False, True):
        path = tmp_path / str(text) / "ai.jsonl"
        log = Recorder(path, text=text)
        with log.step("r-1", "triage", "m:big") as step:
            step.usage = {"in": 5, "out": 2}
            step.case, step.output, step.hide = {"input": "Acme secret"}, {"answer": "Acme no"}, ["Acme"]
        with pytest.raises(RuntimeError, match="Acme"):  # the product still sees its own error
            with log.step("r-2", "triage", "m:big"):
                raise RuntimeError("Acme secret")
        first, second = _lines(path)
        assert first["usage"] == {"in": 5, "out": 2} and second["error"] == "RuntimeError"
        assert "Acme" not in json.dumps(second)
        assert ("Acme" in json.dumps(first)) is text
        assert path.stat().st_mode & 0o077 == 0
        assert (path.parent / ".gitignore").read_text() == "*\n"


def test_an_existing_folder_is_not_hidden_from_git(tmp_path):
    Recorder(tmp_path / "ai.jsonl").feedback("r-1", "edited")
    assert not (tmp_path / ".gitignore").exists()


def test_a_broken_log_never_stops_the_product(tmp_path, caplog):
    (tmp_path / "file").write_text("")
    log = Recorder(tmp_path / "file" / "ai.jsonl")  # a file where a folder should be
    with caplog.at_level(logging.WARNING), log.step("r-1", "triage", "m:big") as step:
        step.usage = {"in": object()}
    assert "not recorded" in caplog.text


def test_the_recorder_can_be_copied_on_its_own(tmp_path):
    (tmp_path / "record.py").write_text((ROOT / "eval_lab" / "record.py").read_text())
    code = "from record import Recorder; Recorder('ai.jsonl').feedback('r-1', 'edited')"
    subprocess.run([sys.executable, "-S", "-c", code], cwd=tmp_path, check=True)  # -S: no installed packages
    assert _lines(tmp_path / "ai.jsonl")[0]["feedback"] == "edited"


def test_report_finds_what_got_worse_and_names_the_swap(tmp_path):
    path = tmp_path / "ai.jsonl"
    _write(path, 3, 40)
    _write(path, 10, 40, model="m:small", seconds=2.0, usage={"in": 1000, "out": 0})
    _write(path, 10, 10, error="TimeoutError", model="m:small")
    _feedback(path, 10, 30)
    with path.open("a") as f:
        f.write('{"at": "2026-05-1')  # cut off by a crash
    result = report(path, PRICES)
    found = "; ".join(result["worse"]["triage"])
    assert "errors up from 0% to 20%" in found and "time up from 1.0s to 2.0s" in found
    assert "answers people changed up from 0%" in found and "cost per 1,000 up from $0.50" in found
    assert result["swapped"] == ["triage: model was m:big, now m:small"] and result["unreadable"] == 1
    assert "(text not recorded)" in show(result, path) and "save-failure" not in show(result, path)


def test_small_or_steady_numbers_are_not_called_worse(tmp_path):
    few, steady = tmp_path / "few.jsonl", tmp_path / "steady.jsonl"
    _write(few, 3, 10)
    _write(few, 10, 10, seconds=9.0)
    result = report(few, PRICES)
    assert not result["worse"] and result["too_few"] == ["triage"]
    for day, bad in ((3, 4), (10, 6)):  # 8% then 12% of 50 is well within chance
        _write(steady, day, 50)
        _feedback(steady, day, bad)
    assert not report(steady, PRICES)["worse"]


def test_the_last_verdict_counts_and_a_failed_request_has_no_answer(tmp_path):
    path = tmp_path / "ai.jsonl"
    _write(path, 10, 3)
    _feedback(path, 10, 2)
    _feedback(path, 10, 1, "accepted")
    log = path.open("a")
    log.write(json.dumps({"at": "2026-05-10T12:00:00+00:00", "id": "x", "feature": "triage", "model": "m:new",
                          "seconds": 1, "error": "TimeoutError"}) + "\n")
    log.close()
    rows = {r["model"]: r for r in report(path, PRICES)["rows"]}
    assert (rows["m:big"]["changed"], rows["m:big"]["answers"]) == (1, 3)
    assert rows["m:new"]["answers"] == 0 and rows["m:new"]["per_1000"] is None  # no price, so no guess


def test_the_whole_loop_on_the_sample_product(tmp_path, capsys):
    path = tmp_path / "ai.jsonl"
    demo = ROOT / "examples" / "support-pipeline"
    out = subprocess.run([sys.executable, str(demo / "try_recorder.py"), str(path)], capture_output=True, text=True, check=True).stdout
    assert "decide: answers people changed up from 0%" in out and "policy: model was demo:large, now demo:medium" in out
    record_id = out.split("--id ")[1].split()[0]

    cfg = load_config(demo / "lab.yaml")
    cfg.workdir, cfg.pin = tmp_path / "lab", None
    cfg.data = {**cfg.data, "saved_cases": str(tmp_path / "saved.json")}
    draft = save_failure(cfg, path, record_id)
    data = yaml.safe_load(draft.read_text())
    assert data["case"]["input"].startswith("My package is 6 days late")
    del data["twin"]
    data["case"]["expected"] = "resend"
    data.update(what_went_wrong="ignored the limit", right_answers_confirmed=True, client_details_removed=True)
    draft.write_text(yaml.safe_dump(data))
    accept_case(cfg, draft)
    for policy, passes in (("medium", False), ("large", True)):
        cfg.pinned_path.write_text(yaml.safe_dump({"agent": f"pipeline:*=demo:medium,policy=demo:{policy}", "arm": "direct"}))
        if passes:
            check(cfg)
        else:
            with pytest.raises(CheckFailed, match="saved-"):
                check(cfg)


def test_report_explains_a_log_it_cannot_use(tmp_path, capsys):
    path = tmp_path / "ai.jsonl"
    path.write_text("not json\n")
    assert main(["--config", str(ROOT / "examples/support-pipeline/lab.yaml"), "report", str(path)]) == 2
    assert "no recorded steps" in capsys.readouterr().out
    assert main(["--config", str(ROOT / "examples/support-pipeline/lab.yaml"), "report", str(tmp_path / "none")]) == 2
