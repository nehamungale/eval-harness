"""Local lab UI. Binds 127.0.0.1 only. Keys never leave the server."""
from __future__ import annotations

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlparse

from .config import LabConfig, load_config
from .dotenv import load_dotenv
from .lab_api import ApiError, Lab
from .safety import validate_run_id

UI = Path(__file__).resolve().parent / "ui"
MAX_BODY = 4_000_000

SAFE_RUN_FIELDS = (
    "run_id",
    "agent",
    "arm",
    "accuracy",
    "pair_consistency",
    "n_items",
    "tokens_in",
    "tokens_out",
    "by_gen",
    "by_stage",
    "first_fault",
    "plan_hash",
    "seed",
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
                "previous": row.get("previous"),
                "ok": row.get("ok"),
                "failures": row.get("failures"),
                "must_pass": row.get("must_pass") or [],
                "unsteady": row.get("unsteady") or [],
            })
    pinned = _read_json_yaml(cfg.pinned_path)
    if isinstance(pinned, dict):
        pinned = {"agent": pinned.get("agent"), "arm": pinned.get("arm")}
    return {"project": cfg.name, "runs": runs, "history": history, "pinned": pinned}


def counts(cfg: LabConfig, run_id: str | None, metric: str) -> dict:
    """[right, total] for a run's final answer and each stage, so the page can show how sure a score is."""
    try:
        run = _read_json(cfg.runs_dir / f"{validate_run_id(run_id or '')}.summary.json")
    except ValueError:
        run = None
    if not run:
        return {}
    results = run.get("results") or []
    stages: dict[str, list[int]] = {}
    for row in results:
        for stage, ok in (row.get("stage_ok") or {}).items():
            tally = stages.setdefault(stage, [0, 0])
            tally[0] += bool(ok)
            tally[1] += 1
    if metric == "accuracy":
        final = [sum(bool(r.get("correct")) for r in results), len(results)]
    else:
        pairs = run.get("pairs") or []
        final = [sum(bool(p.get("consistent")) for p in pairs), len(pairs)]
    return {"final": final, "stages": stages}


def pipeline_payload(cfg: LabConfig) -> dict:
    data = _read_json(cfg.workdir / "pipeline.json")
    if not data:
        return {}
    for row in [data["pick"], data["best_single_model"], *data["combinations"]]:
        row["counts"] = counts(cfg, row.get("run_id"), data["metric"])
    return {**data, "bar": cfg.check.get("threshold")}


def picked_payload(cfg: LabConfig) -> dict:
    data = _read_json(cfg.workdir / "selection.json")
    if not data:
        return {}
    for row in (data.get("summaries") or {}).get("stage1") or []:
        row["counts"] = counts(cfg, row.get("run_id"), "pair_consistency")
    return {**data, "bar": cfg.check.get("threshold")}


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


def make_handler(cfg: LabConfig, lab: Lab | None = None):
    lab = lab or Lab(cfg)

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

        def _lab(self, call, *args):
            try:
                return self._json(call(*args))
            except ApiError as exc:
                return self._json(exc.payload, exc.status)
            except Exception as exc:  # answer, so the page can say what went wrong
                return self._json({"error": f"{type(exc).__name__}: {exc}"[:300]}, 500)

        def do_GET(self):
            if self._reject_host():
                return
            parsed = urlparse(self.path)
            if parsed.path.startswith("/api/lab/"):
                return self._lab(lab.get, parsed.path.removeprefix("/api/lab/"), dict(parse_qsl(parsed.query)))
            if parsed.path in ("/", "/index.html", "/lab.html"):
                self.path = "/lab.html"
                return SimpleHTTPRequestHandler.do_GET(self)
            if parsed.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if parsed.path == "/api/observe":
                return self._json(observe_payload(cfg))
            if parsed.path in ("/api/compare", "/api/picked"):
                return self._json(picked_payload(cfg))
            if parsed.path == "/api/pipeline":
                return self._json(pipeline_payload(cfg))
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
            # Only this page may post. A JSON content type makes a browser ask first when another
            # site's page tries, and the answer is always no.
            json_body = (self.headers.get("content-type") or "").startswith("application/json")
            if not json_body or self.headers.get("Origin", f"http://{self.headers['Host']}") != f"http://{self.headers['Host']}":
                return self._json({"error": "posts only from the lab page"}, 403)
            if not self.path.startswith("/api/lab/"):
                return self._json({"error": "not found"}, 404)
            length = self.headers.get("content-length") or "0"
            if not length.isdigit() or int(length) > MAX_BODY:
                self.close_connection = True  # the body is left unread
                return self._json({"error": "too big: 4 MB at most"}, 413)
            try:
                body = json.loads(self.rfile.read(int(length)) or b"{}")
            except ValueError:
                body = None
            if not isinstance(body, dict):
                return self._json({"error": "expected a JSON object"}, 400)
            return self._lab(lab.post, self.path.removeprefix("/api/lab/"), body)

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
    lab = Lab(cfg)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(cfg, lab))
    print(f"eval lab on http://127.0.0.1:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        lab.close()
