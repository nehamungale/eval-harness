"""Retries, the spending limit, and resuming after a stop."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from eval_lab import providers
from eval_lab.binding import Binding
from eval_lab.budget import Budget, BudgetExceeded, Prices
from eval_lab.check import CheckFailed, check
from eval_lab.cli import main
from eval_lab.compare import compare
from eval_lab.config import load_config
from eval_lab.providers import ProviderError, default_http
from eval_lab.run import run_arm

DEMO = "examples/support-pipeline/lab.yaml"
LARGE = "pipeline:*=demo:large"
# One case on the large model: 1,560 tokens at $5 per million.
CASE_COST = 1560 * 5 / 1e6


@pytest.fixture
def waits(monkeypatch):
    seen = []
    monkeypatch.setattr(providers.time, "sleep", seen.append)
    return seen


@pytest.fixture
def server():
    """Answers with the queued (status, headers, body) replies in order."""
    replies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            status, headers, body = replies.pop(0)
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            if "content-length" not in headers:
                self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield replies, f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()
    httpd.server_close()


OK = (200, {}, b'{"ok": true}')


def test_temporary_failures_are_retried(server, waits):
    replies, url = server
    cut_off = (200, {"content-length": "500"}, b'{"ok"')
    replies += [(429, {"retry-after": "7"}, b""), (529, {}, b""), cut_off, OK]
    assert default_http(url, b"{}", {}, 5) == {"ok": True}
    assert waits[0] == 7.0
    assert 3 <= waits[1] <= 5 and 6 <= waits[2] <= 10


def test_a_server_that_never_answers_is_given_up_on(waits):
    with pytest.raises(ProviderError, match="tried 5 times"):
        default_http("http://127.0.0.1:9/", b"{}", {}, 1)
    assert len(waits) == 4


@pytest.mark.parametrize("reply, message", [
    ((401, {}, b""), "HTTP 401"),
    ((400, {}, b""), "HTTP 400"),
    ((429, {"retry-after": "3600"}, b""), "asked to wait 3600 seconds"),
    ((429, {}, b'{"error": {"code": "insufficient_quota"}}'), "out of credit"),
])
def test_failures_that_waiting_cannot_fix_stop_at_once(server, waits, reply, message):
    replies, url = server
    replies.append(reply)
    with pytest.raises(ProviderError, match=message):
        default_http(url, b"{}", {}, 5)
    assert waits == []


def test_requests_leave_out_what_newer_models_reject(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    sent = {}

    def http(url, body, headers, timeout):
        sent.update(json.loads(body))
        return {}

    providers.OpenAIProvider("gpt-5.5", http=http).complete("s", "u")
    assert "temperature" not in sent and "max_tokens" not in sent and sent["max_completion_tokens"] >= 16000
    sent.clear()
    providers.AnthropicProvider("claude-opus-5-5", http=http).complete("s", "u")
    assert "temperature" not in sent and sent["max_tokens"] >= 16000


def test_prices_tell_input_from_output():
    prices = Prices([{"id": "a", "price_in": 4, "price_out": 20}, {"id": "b", "price": 1}])
    million = {"in": 1_000_000, "out": 1_000_000}
    assert prices.spec_cost("a", million) == 24
    assert prices.spec_cost("pipeline:x=a,*=b", {}, {"x": million, "y": million}) == 26
    assert prices.spec_cost("pipeline:x=a,*=b", million) == 24  # no tokens per stage: assume the dearest
    assert prices.unpriced("pipeline:x=a,y=scripted:oracle,z=openai:new") == ["openai:new"]


@pytest.fixture
def demo(tmp_path):
    cfg = load_config(DEMO)
    cfg.workdir = tmp_path / "lab"
    cfg.pin = None
    return cfg


def _budget(cfg, dollars):
    return Budget(Prices(cfg.compare["candidates"]), dollars)


@pytest.mark.parametrize("use_inspect", [True, False])
def test_limit_stops_before_going_over_and_a_new_run_carries_on(demo, use_inspect):
    binding = Binding(demo)
    cases = binding.load_cases()

    def run(budget):
        return run_arm(demo, binding, agent_spec=LARGE, arm="direct", cases=cases, budget=budget, use_inspect=use_inspect)

    first = _budget(demo, 5.5 * CASE_COST)
    with pytest.raises(BudgetExceeded, match="5 new cases"):
        run(first)
    assert first.dollars == pytest.approx(5 * CASE_COST)
    second = _budget(demo, 1)
    assert run(second)["accuracy"] == 1.0
    assert second.cases == len(cases) - 5


def test_model_without_a_price_is_refused_before_it_runs(demo):
    demo.compare["candidates"] = [{"id": "demo:large", "price": 5}, {"id": "demo:small"}]
    with pytest.raises(ValueError, match="no price for demo:small"):
        compare(demo)
    assert not list(demo.runs_dir.glob("*")) if demo.runs_dir.exists() else True


def test_a_failing_model_is_not_called_again_for_every_case(demo, monkeypatch):
    binding = Binding(demo)
    calls = []

    def broken(case, **kwargs):
        calls.append(case["id"])
        raise ProviderError("HTTP 401 from example")

    monkeypatch.setattr(binding, "run_case", broken)
    with pytest.raises(ProviderError):
        run_arm(demo, binding, agent_spec=LARGE, arm="direct", cases=binding.load_cases())
    assert len(calls) == 1


def test_command_line_limit_explains_how_to_carry_on(tmp_path, capsys):
    text = open(DEMO).read().replace("workdir: .lab/support-pipeline", f"workdir: {tmp_path / 'lab'}")
    config = tmp_path / "lab.yaml"
    host = str((load_config(DEMO)).host_path)
    config.write_text(text.replace("path: .", f"path: {host}"))
    assert main(["--config", str(config), "run", "--agent", LARGE, "--max-dollars", "0.02"]) == 3
    out = capsys.readouterr().out
    assert "spending limit of $0.02" in out and "carry on from here" in out


def test_offline_compare_leaves_the_committed_pick_alone(demo, tmp_path):
    demo.pin = str(tmp_path / "pinned.yaml")
    compare(demo)
    committed = (tmp_path / "pinned.yaml").read_text()
    assert str(tmp_path) not in committed
    compare(demo, offline=True)
    assert (tmp_path / "pinned.yaml").read_text() == committed


def test_check_writes_the_github_summary(demo, tmp_path, monkeypatch):
    compare(demo)
    page = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page))
    demo.check["threshold"] = 1.1
    with pytest.raises(CheckFailed):
        check(demo)
    text = page.read_text()
    assert "Failed: support-pipeline" in text and "100% (was 100% when chosen)" in text and "below threshold" in text
