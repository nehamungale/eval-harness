import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

from eval_lab.config import load_config
from eval_lab.serve import counts, make_handler


def _serve(cfg):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cfg))
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def test_ui_binds_and_serves_observe(tmp_path):
    cfg = load_config("packs/toy/lab.yaml")
    cfg.workdir = tmp_path
    httpd, port = _serve(cfg)
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/lab.html")
        page = conn.getresponse()
        body = page.read().decode()
        assert page.status == 200
        assert "How it was picked" in body
        assert page.getheader("Content-Security-Policy")
        assert page.getheader("X-Content-Type-Options") == "nosniff"
        assert page.getheader("X-Frame-Options") == "DENY"
        conn.request("GET", "/lab.js")
        script = conn.getresponse()
        js = script.read().decode()
        assert script.status == 200
        assert "const esc" in js
        conn.request("GET", "/api/observe")
        data = json.loads(conn.getresponse().read().decode())
        assert "runs" in data
    finally:
        httpd.shutdown()


def test_foreign_host_is_rejected(tmp_path):
    cfg = load_config("packs/toy/lab.yaml")
    cfg.workdir = tmp_path
    httpd, port = _serve(cfg)
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/observe", headers={"Host": "evil.example"})
        resp = conn.getresponse()
        assert resp.status == 403
        resp.read()
    finally:
        httpd.shutdown()


def test_run_endpoint_filters_summary_fields(tmp_path):
    cfg = load_config("packs/toy/lab.yaml")
    cfg.workdir = tmp_path
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "demo.summary.json").write_text(json.dumps({
        "run_id": "demo",
        "agent": "scripted:oracle",
        "arm": "direct",
        "accuracy": 1.0,
        "results": [{"output": {"answer": "MODEL_OUTPUT"}}],
        "leak": "secret",
    }))
    httpd, port = _serve(cfg)
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/run/demo")
        payload = json.loads(conn.getresponse().read().decode())
        assert payload["run_id"] == "demo"
        assert "results" not in payload
        assert "leak" not in payload
        assert "MODEL_OUTPUT" not in json.dumps(payload)
    finally:
        httpd.shutdown()


def test_counts_behind_each_score(tmp_path):
    cfg = load_config("packs/toy/lab.yaml")
    cfg.workdir = tmp_path
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "demo.summary.json").write_text(json.dumps({
        "pairs": [{"consistent": True}, {"consistent": False}],
        "results": [
            {"correct": True, "stage_ok": {"a": True, "b": True}},
            {"correct": True, "stage_ok": {"a": True, "b": False}},
            {"correct": False, "stage_ok": {"a": False}},
        ],
    }))
    assert counts(cfg, "demo", "pair_consistency") == {"final": [1, 2], "stages": {"a": [2, 3], "b": [1, 2]}}
    assert counts(cfg, "demo", "accuracy")["final"] == [2, 3]
    assert counts(cfg, "gone", "accuracy") == {} == counts(cfg, "../demo", "accuracy")
