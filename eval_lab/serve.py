"""Local lab UI. Binds 127.0.0.1 only. Keys never leave the server."""
from __future__ import annotations

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .config import LabConfig, load_config
from .dotenv import load_dotenv
from .safety import validate_run_id

UI = Path(__file__).resolve().parent / "ui"

SAFE_RUN_FIELDS = (
    "run_id",
    "agent",
    "arm",
    "accuracy",
    "pair_consistency",
    "pair_consistency_ci",
    "both_correct",
    "relation_consistent",
    "hold_pass",
    "n_items",
    "n_pairs",
    "tokens_in",
    "tokens_out",
    "cost_tokens",
    "by_gen",
    "plan_hash",
    "seed",
    "served_model",
    "temperature",
    "seed_sent",
)

SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def _read_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def public_run(data: dict | None) -> dict:
    data = data or {}
    return {key: data.get(key) for key in SAFE_RUN_FIELDS}


def observe_payload(cfg: LabConfig) -> dict:
    runs = []
    if cfg.runs_dir.exists():
        for path in sorted(cfg.runs_dir.glob("*.summary.json")):
            runs.append(public_run(_read_json(path)))
    history = []
    hist = cfg.workdir / "check_history.jsonl"
    if hist.exists():
        for line in hist.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            history.append({
                "run_id": row.get("run_id"),
                "metric": row.get("metric"),
                "score": row.get("score"),
                "interval": row.get("interval"),
                "previous": row.get("previous"),
                "baseline": row.get("baseline"),
                "ok": row.get("ok"),
                "verdict": row.get("verdict"),
                "failures": row.get("failures"),
                "notes": row.get("notes"),
            })
    pinned = _read_json_yaml(cfg.pinned_path)
    if isinstance(pinned, dict):
        pinned = {"agent": pinned.get("agent"), "arm": pinned.get("arm")}
    return {"runs": runs, "history": history, "pinned": pinned}


def _read_json_yaml(path: Path):
    if not path.exists():
        return None
    import yaml
    return yaml.safe_load(path.read_text())


def host_allowed(host_header: str | None, port: int) -> bool:
    if not host_header:
        return False
    host = host_header.strip().lower()
    allowed = {
        "127.0.0.1",
        "localhost",
        f"127.0.0.1:{port}",
        f"localhost:{port}",
    }
    return host in allowed


def make_handler(cfg: LabConfig):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(UI), **kwargs)

        def log_message(self, fmt, *args):
            return

        def end_headers(self):
            for key, value in SECURITY_HEADERS.items():
                self.send_header(key, value)
            super().end_headers()

        def _port(self) -> int:
            return int(self.server.server_address[1])

        def _reject_host(self) -> bool:
            if host_allowed(self.headers.get("Host"), self._port()):
                return False
            self._json({"error": "invalid host"}, 403)
            return True

        def _json(self, payload, status=200):
            body = json.dumps(payload, default=str).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self._reject_host():
                return
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html", "/lab.html"):
                self.path = "/lab.html"
                return SimpleHTTPRequestHandler.do_GET(self)
            if parsed.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if parsed.path == "/api/observe":
                return self._json(observe_payload(cfg))
            if parsed.path == "/api/compare":
                return self._json(_read_json(cfg.workdir / "selection.json") or {})
            if parsed.path == "/api/picked":
                return self._json(_read_json(cfg.workdir / "selection.json") or {})
            if parsed.path == "/api/runs":
                return self._json(observe_payload(cfg)["runs"])
            if parsed.path.startswith("/api/run/"):
                run_id = parsed.path.rsplit("/", 1)[-1]
                try:
                    validate_run_id(run_id)
                except ValueError:
                    return self._json({}, 404)
                data = _read_json(cfg.runs_dir / f"{run_id}.summary.json")
                return self._json(public_run(data) if data else {})
            return SimpleHTTPRequestHandler.do_GET(self)

        def do_POST(self):
            if self._reject_host():
                return
            self._json({"error": "read-only lab UI"}, 405)

        def do_HEAD(self):
            if self._reject_host():
                return
            return SimpleHTTPRequestHandler.do_HEAD(self)

    return Handler


def serve(cfg: LabConfig | None = None, host: str = "127.0.0.1", port: int = 8766) -> None:
    load_dotenv()
    cfg = cfg or load_config()
    if host not in {"127.0.0.1", "localhost"}:
        raise SystemExit("the lab binds to 127.0.0.1 only")
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(cfg))
    print(f"eval lab on http://127.0.0.1:{port}")
    httpd.serve_forever()
