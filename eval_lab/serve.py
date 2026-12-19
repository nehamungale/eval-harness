"""Local lab UI. Binds 127.0.0.1 only. Keys never leave the server."""
from __future__ import annotations

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .config import LabConfig, load_config
from .dotenv import load_dotenv

UI = Path(__file__).resolve().parent / "ui"


def _read_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def observe_payload(cfg: LabConfig) -> dict:
    runs = []
    if cfg.runs_dir.exists():
        for path in sorted(cfg.runs_dir.glob("*.summary.json")):
            data = _read_json(path) or {}
            runs.append({
                "run_id": data.get("run_id"),
                "agent": data.get("agent"),
                "arm": data.get("arm"),
                "accuracy": data.get("accuracy"),
                "pair_consistency": data.get("pair_consistency"),
                "n_items": data.get("n_items"),
                "tokens_in": data.get("tokens_in"),
                "tokens_out": data.get("tokens_out"),
                "by_gen": data.get("by_gen"),
                "plan_hash": data.get("plan_hash"),
                "seed": data.get("seed"),
            })
    history = []
    hist = cfg.workdir / "check_history.jsonl"
    if hist.exists():
        for line in hist.read_text().splitlines():
            try:
                history.append(json.loads(line))
            except ValueError:
                continue
    return {"runs": runs, "history": history, "pinned": _read_json_yaml(cfg.pinned_path)}


def _read_json_yaml(path: Path):
    if not path.exists():
        return None
    import yaml
    return yaml.safe_load(path.read_text())


def make_handler(cfg: LabConfig):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(UI), **kwargs)

        def log_message(self, fmt, *args):
            return

        def _json(self, payload, status=200):
            body = json.dumps(payload, default=str).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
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
                return self._json(_read_json(cfg.runs_dir / f"{run_id}.summary.json") or {})
            return SimpleHTTPRequestHandler.do_GET(self)

        def do_POST(self):
            self._json({"error": "read-only lab UI"}, 405)

    return Handler


def serve(cfg: LabConfig | None = None, host: str = "127.0.0.1", port: int = 8766) -> None:
    load_dotenv()
    cfg = cfg or load_config()
    if host not in {"127.0.0.1", "localhost"}:
        raise SystemExit("the lab binds to 127.0.0.1 only")
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(cfg))
    print(f"eval lab on http://127.0.0.1:{port}")
    httpd.serve_forever()
