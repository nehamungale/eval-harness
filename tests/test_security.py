import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from eval_lab.config import expand, load_config
from eval_lab.providers import ProviderError, default_http, require_safe_base_url
from eval_lab.run import run_arm
from eval_lab.safety import validate_arm
from eval_lab.binding import Binding


def test_arm_names_reject_path_traversal():
    for bad in ("../etc", "..", "a/b", "a\\b", "foo/../../x", ""):
        with pytest.raises(ValueError):
            validate_arm(bad)
    assert validate_arm("direct") == "direct"
    assert validate_arm("fixed_plan") == "fixed_plan"


def test_run_arm_rejects_traversal_and_stays_in_runs_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("TOY_AGENT_PATH", raising=False)
    cfg = load_config("packs/toy/lab.yaml")
    cfg.workdir = tmp_path / "toy"
    binding = Binding(cfg)
    cases = binding.load_cases()[:2]
    with pytest.raises(ValueError, match="invalid arm"):
        run_arm(cfg, binding, agent_spec="scripted:oracle", arm="../../tmp/pwn", cases=cases, use_inspect=False)
    summary = run_arm(cfg, binding, agent_spec="scripted:oracle", arm="direct", cases=cases, use_inspect=False)
    written = list((cfg.runs_dir).glob("*"))
    assert written
    for path in written:
        path.resolve().relative_to(cfg.runs_dir.resolve())
    assert summary["run_id"]


def test_legal_plan_path_stays_inside_plans(tmp_path):
    from eval_lab.hosts import LEGAL_MISSING, find_legal_eval
    legal = find_legal_eval()
    if legal is None:
        pytest.skip(LEGAL_MISSING)
    from packs.legal.target import bind_config, load_plan

    class Cfg:
        host_path = legal

    bind_config(Cfg())
    with pytest.raises(ValueError):
        load_plan("../../probe_plan")
    plan = load_plan("direct")
    assert plan["plan_id"] == "direct" or "nodes" in plan


def test_env_expansion_refuses_secrets(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-FAKE123")
    monkeypatch.setenv("LEGAL_EVAL_PATH", "/tmp/legal")
    assert expand("${LEGAL_EVAL_PATH}") == "/tmp/legal"
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        expand("name-${OPENAI_API_KEY}")


def test_https_required_off_loopback():
    with pytest.raises(ProviderError):
        require_safe_base_url("http://api.openai.com/v1")
    assert require_safe_base_url("http://127.0.0.1:9/v1")


class _RedirectHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.send_response(302)
        self.send_header("Location", f"http://127.0.0.1:{self.server.sink_port}/stolen")
        self.end_headers()

    def log_message(self, fmt, *args):
        return


class _SinkHandler(BaseHTTPRequestHandler):
    seen = []

    def do_GET(self):
        self._record()

    def do_POST(self):
        self._record()

    def _record(self):
        length = int(self.headers.get("content-length") or 0)
        if length:
            self.rfile.read(length)
        type(self).seen.append({k: v for k, v in self.headers.items()})
        body = b'{"ok": true}'
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class _ErrorHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        if length:
            self.rfile.read(length)
        payload = json.dumps({
            "error": {"message": "bad key", "echo_headers": {"Authorization": self.headers.get("Authorization")}},
        }).encode()
        self.send_response(401)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        return


def _start(handler):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def test_redirects_do_not_forward_api_keys():
    _SinkHandler.seen = []
    sink = _start(_SinkHandler)
    redirect = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    redirect.sink_port = sink.server_address[1]
    thread = threading.Thread(target=redirect.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{redirect.server_address[1]}/v1/chat/completions"
        with pytest.raises(ProviderError, match="HTTP 302"):
            default_http(url, b"{}", {"authorization": "Bearer sk-test-FAKE123", "content-type": "application/json"}, 5)
        assert _SinkHandler.seen == []
    finally:
        redirect.shutdown()
        sink.shutdown()


def test_http_error_does_not_echo_body(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-FAKE123")
    httpd = _start(_ErrorHandler)
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"
        with pytest.raises(ProviderError) as caught:
            default_http(url, b"{}", {"authorization": "Bearer sk-test-FAKE123", "content-type": "application/json"}, 5)
        text = str(caught.value)
        assert "sk-test-FAKE123" not in text
        assert "echo_headers" not in text
        assert "HTTP 401" in text
    finally:
        httpd.shutdown()


def test_host_sys_path_is_appended(tmp_path, monkeypatch):
    import sys
    host = tmp_path / "host"
    host.mkdir()
    (host / "json.py").write_text("SHADOW = True\n")
    monkeypatch.delenv("TOY_AGENT_PATH", raising=False)
    cfg = load_config("packs/toy/lab.yaml")
    cfg.host_path = host
    cfg.workdir = tmp_path / "lab"
    Binding(cfg)
    resolved = str(host.resolve())
    assert resolved in sys.path
    assert sys.path.index(resolved) > 0
