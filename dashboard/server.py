"""NEUROGENESIS research dashboard: read-only local HTTP server.

    python -m dashboard                    # real results, http://127.0.0.1:8765
    python -m dashboard --port 9000
    python -m dashboard --fixtures DIR     # TEST FIXTURE data (banner on every page and API response)

- Binds to 127.0.0.1 only. There is no option to bind elsewhere.
- GET and HEAD only; every other method returns 405. No endpoint starts, stops, reruns or modifies anything.
- Requests whose Host header is not 127.0.0.1 or localhost are refused (DNS-rebinding protection).
- Raw files are served only from the data root and docs/, by whitelisted extension, without path traversal.
- Uses the Python standard library only; works offline (no CDN).
"""
from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import data

HOST = "127.0.0.1"
STATIC = Path(__file__).resolve().parent / "static"
RAW_SUFFIXES = {".json", ".jsonl", ".md", ".png", ".csv", ".txt"}
CSP = "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'"


def make_handler(src: data.Source):
    class Handler(BaseHTTPRequestHandler):
        server_version = "neurogenesis-dashboard/1"

        def log_message(self, fmt, *args):          # quiet; this is an observer
            pass

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            return host in ("127.0.0.1", "localhost")

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj, code=200):
            obj = dict(obj) if isinstance(obj, dict) else {"data": obj}
            obj["_mode"] = "fixture" if src.fixture else "real"
            if src.fixture:
                obj["_banner"] = "TEST FIXTURE — NOT RESEARCH DATA"
            self._send(code, json.dumps(obj, default=str).encode(), "application/json; charset=utf-8")

        def _refuse(self):
            self._send(405, b"read-only dashboard: method not allowed\n", "text/plain; charset=utf-8")

        do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _refuse

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if not self._host_ok():
                return self._send(403, b"forbidden host\n", "text/plain; charset=utf-8")
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            p = u.path
            try:
                if p in ("/", "/index.html"):
                    return self._static("index.html")
                if p.startswith("/static/"):
                    return self._static(p[len("/static/"):])
                if p == "/api/state":
                    return self._json(data.state(src))
                if p == "/api/run":
                    d = data.run_detail(src, q.get("id", ""))
                    return self._json(d) if d else self._json({"error": "unknown run"}, 404)
                if p == "/api/compare":
                    return self._json(data.compare(src, q.get("a", ""), q.get("b", "")))
                if p.startswith("/raw/"):
                    return self._raw(unquote(p[len("/raw/"):]))
            except Exception as e:                     # report, never crash the observer
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            return self._send(404, b"not found\n", "text/plain; charset=utf-8")

        def _static(self, name: str):
            f = (STATIC / name).resolve()
            if f.parent != STATIC or not f.is_file():
                return self._send(404, b"not found\n", "text/plain; charset=utf-8")
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            self._send(200, f.read_bytes(), ctype)

        def _raw(self, rel: str):
            if rel.startswith("results/"):
                root, sub = src.data_root, rel[len("results/"):]
            elif rel.startswith("docs/"):
                root, sub = (data.REPO / "docs").resolve(), rel[len("docs/"):]
            else:
                return self._send(404, b"not found\n", "text/plain; charset=utf-8")
            f = (root / sub).resolve()
            if root not in f.parents or f.suffix.lower() not in RAW_SUFFIXES or not f.is_file():
                return self._send(404, b"not found\n", "text/plain; charset=utf-8")
            ctype = mimetypes.guess_type(f.name)[0] or "text/plain"
            if f.suffix in (".jsonl", ".md", ".csv", ".txt", ".json"):
                ctype = "text/plain; charset=utf-8"
            self._send(200, f.read_bytes(), ctype)

    return Handler


def make_server(port: int = 8765, data_root: Path | None = None) -> ThreadingHTTPServer:
    src = data.Source(data_root)
    srv = ThreadingHTTPServer((HOST, port), make_handler(src))
    srv.daemon_threads = True
    srv.source = src
    return srv


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="NEUROGENESIS read-only research dashboard (localhost only)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--fixtures", type=Path, default=None,
                    help="serve a TEST FIXTURE data root instead of results/ (clearly bannered)")
    a = ap.parse_args(argv)
    srv = make_server(a.port, a.fixtures)
    mode = "TEST FIXTURE — NOT RESEARCH DATA" if srv.source.fixture else "real results"
    print(f"NEUROGENESIS dashboard (read-only, {mode}): http://{HOST}:{srv.server_address[1]}/  Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
