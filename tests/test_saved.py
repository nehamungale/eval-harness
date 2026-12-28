"""Must-pass cases, repeats in check, and saving a real failure."""
import json

import pytest
import yaml

import eval_lab.check as check_module
from eval_lab.check import CheckFailed, check, run_pinned
from eval_lab.cli import main
from eval_lab.compare import compare
from eval_lab.config import load_config
from eval_lab.pairs import repeat_until_decided
from eval_lab.saved import accept_case, draft_twin, redact, save_failure

DEMO = "examples/support-pipeline/lab.yaml"
GOOD = "pipeline:triage=demo:small,policy=demo:large,decide=demo:medium"
# Ignores the refund limit, so it gets the logged ticket below wrong.
WEAK = "pipeline:*=demo:medium"
RECORD = {
    "id": "r-812",
    "case": {"input": "Jo Field (jo@field.com, +44 20 7946 0958) wants money back. I bought it 31 days ago, on 2026-03-01."},
    "output": {"answer": "refund"},
}


@pytest.fixture
def demo(tmp_path):
    cfg = load_config(DEMO)
    cfg.workdir = tmp_path / "lab"
    cfg.pin = None
    cfg.data = {**cfg.data, "saved_cases": str(tmp_path / "saved_cases.json")}
    return cfg


def _pin(cfg, agent):
    cfg.workdir.mkdir(exist_ok=True)
    cfg.pinned_path.write_text(yaml.safe_dump({"agent": agent, "arm": "direct"}))


def _draft(cfg, tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"id": "other", "case": {}}) + "\n" + json.dumps(RECORD) + "\n")
    return save_failure(cfg, log, "r-812", {"Jo Field": "the customer"})


def _complete(path, **changes):
    data = yaml.safe_load(path.read_text())
    data["case"]["expected"] = "deny"
    data["what_went_wrong"] = "Refunded after the 30 day limit"
    data["twin"].update(input=data["twin"]["input"].replace("62 days", "12 days"), edit="31 days to 12 days", expected="refund")
    data.update(right_answers_confirmed=True, client_details_removed=True, **changes)
    path.write_text(yaml.safe_dump(data))


def test_draft_hides_details_and_suggests_a_twin(demo, tmp_path):
    draft = yaml.safe_load(_draft(demo, tmp_path).read_text())
    assert draft["case"]["input"] == ("the customer ([email], [phone or account number]) wants money back. "
                                      "I bought it 31 days ago, on 2026-03-01.")
    assert draft["wrong_answer"] == "refund" and draft["case"]["expected"] is None
    assert draft["twin"]["edit"] == "31 days to 62 days" and "62 days ago, on 2026-03-01" in draft["twin"]["input"]
    assert (demo.workdir / "drafts" / ".gitignore").read_text() == "*\n"
    assert not demo.saved_cases_path.exists()


def test_twin_leaves_dates_and_decimals_alone():
    case = {"input": "Signed 12/03/2026 at 4.5% for 1,000 units."}
    assert draft_twin(case)["edit"] is None
    assert redact(["Paid on 2026-03-01 14:30", 5]) == ["Paid on 2026-03-01 14:30", 5]


def test_names_in_the_log_are_hidden(demo, tmp_path):
    log = tmp_path / "log.json"
    record = {"id": "1", "hide": ["Al", "Acme", "Acme Ltd"], "output": {"answer": "ACME is final"},
              "case": {"input": "Al at Acme Ltd asks about the final Acme bill."}}
    log.write_text(json.dumps(record))
    draft = yaml.safe_load(save_failure(demo, log, "1").read_text())
    assert draft["case"]["input"] == "[name 3] at [name 1] asks about the final [name 2] bill."
    assert draft["wrong_answer"] == "[name 2] is final"
    log.write_text(json.dumps({**record, "hide": "Acme"}))
    with pytest.raises(ValueError, match="must be a list"):
        save_failure(demo, log, "1")


def test_unfinished_draft_is_refused(demo, tmp_path):
    path = _draft(demo, tmp_path)
    with pytest.raises(ValueError) as refused:
        accept_case(demo, path)
    for part in ("`expected` in `case`", "`expected` in `twin`", "what_went_wrong", "right_answers_confirmed"):
        assert part in str(refused.value)
    _complete(path, wrong_answer="mail jo@field.com")
    with pytest.raises(ValueError, match="looks like: email"):
        accept_case(demo, path)
    assert path.exists() and not demo.saved_cases_path.exists()


def test_saved_failure_blocks_the_check_until_fixed(demo, tmp_path):
    demo.check = {"metric": "pair_consistency"}  # no threshold: only the saved case can fail this
    path = _draft(demo, tmp_path)
    _complete(path)
    new = accept_case(demo, path)
    assert [c["relation"] for c in new] == ["flip", "flip"] and not path.exists()
    _pin(demo, WEAK)
    with pytest.raises(CheckFailed) as failed:
        check(demo)
    assert str(failed.value) == f"must-pass case {new[0]['id']} is wrong"
    _pin(demo, GOOD)
    record = check(demo)
    assert record["score"] == 1.0 and [c["ok"] for c in record["must_pass"]] == [True, True]
    only_saved = check(demo, items="saved-*")
    assert only_saved["score"] is None and only_saved["ok"]
    assert check_module.previous_score(demo, "pair_consistency", {"agent": GOOD, "arm": "direct"}) == 1.0
    with pytest.raises(ValueError, match="already saved"):
        _draft(demo, tmp_path)


def test_must_pass_catches_a_swap_the_score_hides(demo):
    demo.check = {"metric": "pair_consistency", "must_pass": ["refund-2-*"]}
    _pin(demo, WEAK)
    with pytest.raises(CheckFailed, match="^must-pass case refund-2-b is wrong$"):
        check(demo)
    demo.check["must_pass"] = ["refnd-*"]
    with pytest.raises(ValueError, match="no case matches 'refnd-"):
        check(demo)


def _runner(answers):
    """answers: {item: [right in run 1, right in run 2, ...]}"""
    asked = []

    def run_once(cases, attempt):
        asked.append([c["id"] for c in cases])
        rows = [{"item": c["id"], "pair": "p", "correct": answers[c["id"]][attempt],
                 "answer": c["id"] if answers[c["id"]][attempt] else "wrong"} for c in cases]
        return {"run_id": str(attempt), "results": rows, "pairs": [{"pair": "p", "relation": "flip"}]}
    return run_once, asked


def test_repeats_stop_when_the_outcome_is_settled():
    cases = [{"id": i, "pair": "p"} for i in ("steady", "unlucky", "broken")]
    run_once, asked = _runner({"steady": [1, 1], "unlucky": [0, 1, 1], "broken": [0, 0]})
    result = repeat_until_decided(run_once, cases, 3, 2)
    assert asked == [["steady", "unlucky", "broken"]] * 2 + [["unlucky"]]
    rows = {r["item"]: (bool(r["correct"]), r["right_runs"]) for r in result["results"]}
    assert rows == {"steady": (True, [2, 2]), "unlucky": (True, [2, 3]), "broken": (False, [0, 2])}
    assert result["accuracy"] == pytest.approx(2 / 3) and result["pair_consistency"] == 0
    with pytest.raises(ValueError, match="check.passes"):
        repeat_until_decided(run_once, cases, 2, 3)


def test_check_runs_repeats_and_reports_unsteady_cases(demo, monkeypatch):
    demo.check = {"metric": "pair_consistency", "repeats": 3}
    _pin(demo, GOOD)
    real, runs = check_module.run_arm, []

    def flaky(*args, **kwargs):
        summary = real(*args, **kwargs)
        runs.append(len(summary["results"]))
        if len(runs) == 1:
            summary["results"][0].update(correct=False, answer="wrong")
        return summary

    monkeypatch.setattr(check_module, "run_arm", flaky)
    record = check(demo)
    assert runs == [16, 16, 1]
    assert record["ok"] and record["score"] == 1.0 and len(record["unsteady"]) == 1


def test_compare_warns_when_the_pick_gets_a_saved_case_wrong(demo):
    demo.saved_cases_path.write_text(json.dumps([{"id": "s1", "input": "Hello, bought it 9 days ago", "expected": "deny"}]))
    assert [(c["id"], c["ok"]) for c in compare(demo)["must_pass"]] == [("s1", False)]


def test_commands_from_log_to_saved_case(tmp_path, capsys):
    host = load_config(DEMO).host_path
    config = tmp_path / "lab.yaml"
    config.write_text(open(DEMO).read().replace("workdir: .lab/support-pipeline", f"workdir: {tmp_path / 'lab'}")
                      .replace("path: .", f"path: {host}"))
    log = tmp_path / "log.json"
    log.write_text(json.dumps([RECORD]))
    base = ["--config", str(config)]
    assert main([*base, "save-failure", str(log), "--id", "nope"]) == 2
    assert main([*base, "save-failure", str(log), "--id", "r-812", "--replace", "Jo Field=the customer"]) == 0
    draft = next((tmp_path / "lab" / "drafts").glob("*.yaml"))
    assert main([*base, "accept-case", str(draft)]) == 2
    _complete(draft)
    assert main([*base, "accept-case", str(draft)]) == 0
    assert "Field" not in (tmp_path / "saved_cases.json").read_text()
