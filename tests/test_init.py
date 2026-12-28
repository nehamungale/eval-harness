import pytest

from eval_lab.hosts import LEGAL_MISSING, find_legal_eval
from eval_lab.init_cmd import find_entrypoints, find_model_tests, init_host
from pathlib import Path


def test_init_drafts_legal_eval(tmp_path):
    host = find_legal_eval()
    if host is None:
        pytest.skip(LEGAL_MISSING)
    entries = find_entrypoints(host)
    names = {e.get("function") for e in entries}
    assert "grade" in names or "run" in names
    dest = init_host(host, tmp_path / "draft")
    assert (dest / "lab.yaml").exists()
    assert (dest / "grader_draft.py").exists()
    assert (dest / "STATUS").read_text().strip() == "pending_review"


def test_init_drafts_toy_fixture(tmp_path):
    host = Path("examples/toy-agent")
    dest = init_host(host, tmp_path / "toy")
    text = (dest / "lab.yaml").read_text()
    assert "load_cases" in text
    assert (dest / "sample_cases.json").exists()
    assert "lab --config" in (dest / "eval-check.yml").read_text()


def test_init_lists_tests_that_cover_a_model_step(tmp_path):
    host = tmp_path / "product"
    for name, text in {"tests/test_dates.py": "assert add_days(1) == 2", "tests/test_reply.py": "client = FakeOpenAI()",
                       "web/chat.spec.ts": "expect(prompt)", "node_modules/x/a.test.js": "openai"}.items():
        (host / name).parent.mkdir(parents=True, exist_ok=True)
        (host / name).write_text(text)
    assert find_model_tests(host) == (3, ["tests/test_reply.py", "web/chat.spec.ts"])
    assert "- web/chat.spec.ts" in (init_host(host, tmp_path / "draft") / "REPORT.md").read_text()
