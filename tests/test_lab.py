"""The lab page's server side: uploads, runs that stop and carry on, and what it refuses."""
import json
import threading
import time
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import pytest

from eval_lab import live
from eval_lab.config import load_config
from eval_lab.lab_api import ApiError, Lab
from eval_lab.log import read_jsonl
from eval_lab.providers import ProviderError, ScriptedProvider
from eval_lab.questions import UploadTarget, normalize, parse, sample_items, to_items
from eval_lab.serve import make_handler

CSV = "feature,question,answer,twin\nReturns,Late?,yes,t\nReturns,Late?,no,t\n"


@pytest.fixture
def lab(tmp_path, monkeypatch):
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("eval_lab.lab_api._ollama", lambda *a: {})
    cfg = load_config("examples/support-pipeline/lab.yaml")
    cfg.workdir = tmp_path
    lab = Lab(cfg)
    yield lab
    lab.close()


def wait(lab):
    for _ in range(300):
        if lab.job["status"] not in ("running", "stopping"):
            return lab.job
        time.sleep(0.1)
    raise AssertionError(lab.job)


def run(lab, agent="scripted:oracle", qset="sample", **kw):
    return live.run(lab.cfg, agent, "direct", qset, say=lambda s: None, **kw)


def test_upload_reports_every_bad_row_and_saves_nothing(lab):
    text = "feature,question,answer,options\nA,Q,maybe,\nA,,yes,\nA,Q,x,y|z\nA,Q, with a comma,yes,extra\n"
    with pytest.raises(ApiError) as caught:
        lab.upload({"name": "bad", "text": text})
    assert len(caught.value.payload["problems"]) == 4
    assert lab.uploads.names() == []


@pytest.mark.parametrize("name", ["../x", "", "A b", "x" * 41])
def test_upload_names_stay_in_the_folder(lab, name):
    with pytest.raises(ApiError):
        lab.upload({"name": name, "text": CSV})


def test_a_taken_name_gets_a_number(lab):
    lab.upload({"name": "mine", "text": CSV})
    assert lab.upload({"name": "mine", "text": CSV})["name"] == "mine-1"


def test_file_formats():
    assert parse("\ufefffeature;question;answer\nA;Q, really;yes")[0]["question"] == "Q, really"
    items, errs = to_items("s", parse('[{"feature": "A", "question": "Q", "answer": 3, "options": [3, 4]}]'))
    assert not errs and items[0]["options"] == ["3", "4"] and items[0]["bait"] == "4"
    assert to_items("s", parse("feature,question,answer,twin\nA,Q,yes,t"))[1]


def test_grading():
    assert normalize("Yes.", "yesno") == "yes" and normalize(True, "yesno") == "yes"
    assert normalize("1,000", "number") == normalize(1000.0, "number")
    target, item = UploadTarget(), sample_items()[0]
    outcomes = [target.grade(item, {"answer": a})["outcome"] for a in (item["expected"], "undetermined", None, "2025-01-01")]
    assert outcomes == ["right", "abstained", "no answer", "wrong"]


def test_a_run_carries_on_after_a_failed_call_and_is_not_repeated(lab, monkeypatch):
    calls, real = [], ScriptedProvider.complete

    def flaky(self, system, user, item=None, stage="answer"):
        calls.append(item["id"])
        if len(calls) == 4:
            raise ProviderError("HTTP 429")
        return real(self, system, user, item, stage)

    monkeypatch.setattr(ScriptedProvider, "complete", flaky)
    assert run(lab)[0] == "paused"
    assert lab.run_list()[0]["status"] == "stopped" and lab.run_list()[0]["done"] == 3
    assert run(lab, resume=lab.run_list()[0]["run_id"])[0] == "done"
    assert len(calls) == 11  # ten questions, one of them tried twice
    assert run(lab)[0] == "already"
    events = lab.events(lab.run_list()[0]["run_id"])
    assert [e["seq"] for e in events] == sorted({e["seq"] for e in events})
    assert sum(e["type"] == "item_end" for e in events) == 10


def test_a_changed_set_is_not_carried_on(lab, monkeypatch):
    lab.upload({"name": "mine", "text": CSV})
    monkeypatch.setattr(ScriptedProvider, "complete", lambda *a: (_ for _ in ()).throw(ProviderError("down")))
    run(lab, qset="mine/mine")
    items = lab.uploads.items("mine")
    items[0]["question"] = "Changed?"
    lab.uploads._write("mine", items, lab.uploads.meta("mine"))
    with pytest.raises(ValueError, match="questions changed"):
        run(lab, qset="mine/mine", resume=lab.run_list()[0]["run_id"])


def test_product_run_shows_stages_and_compares(lab):
    run(lab, "demo:large", "host/cases")
    run(lab, "demo:small", "host/cases")
    small, large = lab.run_list()
    assert large["accuracy"] == 1 and small["accuracy"] < 1
    events = lab.events(small["run_id"])
    assert {e["node"] for e in events if e["type"] == "llm"} == {"triage", "policy", "decide"}
    assert any(e["type"] == "contract" and not e["ok"] for e in events)
    kinds = [r["kind"] for r in lab.compare(large["run_id"], small["run_id"])["rows"]]
    assert kinds.count("broke") == small["outcomes"]["wrong"]
    feature = lab.features()["features"][0]
    assert {r["agent"]: r["right"] for r in feature["rows"]}["demo:large"] == 16


def test_start_and_stop_a_real_process(lab):
    lab.start({"agent": "scripted:oracle", "arm": "direct", "qset": "sample"})
    with pytest.raises(ApiError, match="one at a time"):
        lab.start({"agent": "scripted:bait", "arm": "direct", "qset": "sample"})
    lab.stop(True)
    assert wait(lab)["status"] == "paused"
    lab.start({"agent": "scripted:oracle", "arm": "direct", "qset": "sample"})
    assert wait(lab)["status"] == "done"
    assert lab.run_list()[0]["done"] == 10


def test_stop_after_this_question(lab, monkeypatch):
    real = ScriptedProvider.complete

    def ask_to_stop(self, *a):
        (lab.runs / f"{lab.run_list()[0]['run_id']}.stop").touch()
        return real(self, *a)

    monkeypatch.setattr(ScriptedProvider, "complete", ask_to_stop)
    assert run(lab)[0] == "paused"
    assert lab.run_list()[0]["done"] == 1


def test_private_sets_stay_off_free_cloud_tiers(lab, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    lab.cfg.data.pop("budget")
    lab.upload({"name": "client", "text": CSV})
    for agent in ("gemini:gemini-2.5-flash", "google:gemini-2.5-flash", "ollama:big:cloud", "ollama:big-cloud"):
        with pytest.raises(ApiError, match="made-up or public"):
            lab.start({"agent": agent, "arm": "direct", "qset": "mine/client"})
    # A question copied out of a private set keeps the restriction.
    lab.add_to_set({"qset": "mine/client", "item": "client-0001"})
    assert lab.uploads.meta("regressions")["shareable"] is False


def test_what_start_refuses(lab):
    for body, why in (({"agent": "openai:gpt-5.5"}, "OPENAI_API_KEY"), ({"agent": "demo:large"}, "can't answer"),
                      ({"arm": "../x"}, "workflow"), ({"qset": "mine/none"}, "not here"), ({"agent": "scripted:oracle", "seed": "x"}, "pick a model")):
        with pytest.raises(ApiError, match=why):
            lab.start({"agent": "scripted:oracle", "arm": "direct", "qset": "sample", **body})


def test_missing_product_still_leaves_the_sample(tmp_path, monkeypatch):
    cfg = load_config("examples/support-pipeline/lab.yaml")
    cfg.workdir, cfg.target = tmp_path, {"module": "no_such_product"}
    data = Lab(cfg).sets()
    assert [s["id"] for s in data["sets"]] == ["sample"] and "no_such_product" in data["problem"]


def test_only_the_page_can_post(lab):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(lab.cfg, lab))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def post(headers, body=json.dumps({"name": "mine", "text": CSV})):
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/api/lab/upload", body, headers)
        return conn.getresponse().status

    js = {"content-type": "application/json"}
    try:
        assert post({"content-type": "text/plain"}) == 403
        assert post({**js, "Origin": "https://evil.example"}) == 403
        assert post({**js, "Host": "evil.example"}) == 403
        assert post(js, "[]") == 400
        assert lab.uploads.names() == []
        assert post({**js, "Origin": f"http://127.0.0.1:{port}"}) == 200
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/lab/events?run=../secret")
        assert conn.getresponse().status == 404
    finally:
        httpd.shutdown()


def test_legal_steps_are_live_and_match_the_host(tmp_path):
    from eval_lab.hosts import LEGAL_MISSING, find_legal_eval
    if find_legal_eval() is None:
        pytest.skip(LEGAL_MISSING)
    cfg = load_config("packs/legal/lab.yaml")
    cfg.workdir = tmp_path
    lab = Lab(cfg)
    assert {"host/dev", "host/heldout"} <= {s["id"] for s in lab.sets()["sets"]}
    assert live.run(cfg, "scripted:oracle", "fixed_plan", "host/dev", say=lambda s: None)[0] == "done"
    row = lab.run_list()[0]
    assert row["accuracy"] == 1
    nodes = {e["node"] for e in read_jsonl(lab.runs / f"{row['run_id']}.jsonl") if e["type"] == "node"}
    assert nodes == {"frame", "roles", "law", "apply", "draft", "check"}
