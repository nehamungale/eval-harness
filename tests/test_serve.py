import json
import threading
from http.client import HTTPConnection

from eval_lab.config import load_config
from eval_lab.serve import make_handler
from http.server import ThreadingHTTPServer


def test_ui_binds_and_serves_observe(tmp_path):
    cfg = load_config("packs/toy/lab.yaml")
    cfg.workdir = tmp_path
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cfg))
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/lab.html")
        page = conn.getresponse()
        body = page.read().decode()
        assert page.status == 200
        assert "How it was picked" in body
        conn.request("GET", "/api/observe")
        data = json.loads(conn.getresponse().read().decode())
        assert "runs" in data
    finally:
        httpd.shutdown()
