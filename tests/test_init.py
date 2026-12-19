from pathlib import Path

from eval_lab.init_cmd import find_entrypoints, init_host


def test_init_drafts_legal_eval(tmp_path):
    host = Path("/agent/repos/legal-eval")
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
