"""Mock Stencil Spotlight endpoint: logs every request, replies from /tmp/spotresp.json."""
import gzip
import http.server
import json
import os
import subprocess
import time

LOG = "/tmp/spotcap.log"
RESP = "/tmp/spotresp.json"
STATUS = "/tmp/spotstatus.txt"
GETSTATUS = "/tmp/spotgetstatus.txt"
HEADERS = "/tmp/spotheaders.json"
SLEEP = "/tmp/spotsleep.txt"
GZIPRESP = "/tmp/spotgzipresp.txt"


def auto_reply(entry):
    """Reply in the accepted shape: one ramp score per item, for every question asked."""
    try:
        request = json.loads(entry["decoded"])
    except Exception:  # noqa: BLE001
        return {"answers": {}}
    items = request.get("items") or []
    n = max(len(items), 1)
    answers = {}
    for qid in (request.get("questions") or {}):
        answers[qid] = {"scores": [round((n - i) / n, 6) for i in range(n)]}
    return {"answers": answers, "usage": {"input_tokens": sum(len(i) // 4 for i in items) or 1}}


def decode(body: bytes, enc: str) -> bytes:
    if enc == "gzip":
        try:
            return gzip.decompress(body)
        except Exception as exc:  # noqa: BLE001
            return f"<gzip fail {exc}>".encode()
    if enc == "zstd":
        try:
            return subprocess.run(["zstd", "-d", "-c"], input=body, capture_output=True, check=True).stdout
        except Exception as exc:  # noqa: BLE001
            return f"<zstd fail {exc}>".encode()
    return body


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _record(self):
        n = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(n) if n else b""
        enc = (self.headers.get("content-encoding") or "").lower()
        entry = {
            "method": self.command,
            "path": self.path,
            "headers": dict(self.headers),
            "contentEncoding": enc,
            "wireBytes": len(body),
            "decoded": decode(body, enc).decode("utf-8", "replace"),
        }
        with open(LOG, "a") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def _status(self, default, method=None):
        path = GETSTATUS if method == "GET" else STATUS
        try:
            return int(open(path).read().strip() or default)
        except Exception:  # noqa: BLE001
            return default

    @staticmethod
    def _extra_headers():
        try:
            return json.loads(open(HEADERS).read())
        except Exception:  # noqa: BLE001
            return {}

    def do_GET(self):
        self._record()
        status = self._status(204, "GET")
        self.send_response(status)
        self.send_header("content-length", "0")
        self.end_headers()

    def do_POST(self):
        entry = self._record()
        try:
            time.sleep(float(open(SLEEP).read().strip() or 0))
        except Exception:  # noqa: BLE001
            pass
        status = self._status(200)
        payload = b"{}"
        if os.path.exists(RESP):
            payload = open(RESP, "rb").read()
        if payload.strip() == b"auto":
            payload = json.dumps(auto_reply(entry)).encode()
        gz = False
        try:
            gz = open(GZIPRESP).read().strip() == "1"
        except Exception:  # noqa: BLE001
            pass
        if gz and status == 200:
            payload = gzip.compress(payload)
        self.send_response(status)
        self.send_header("content-type", "application/json")
        if gz and status == 200:
            self.send_header("content-encoding", "gzip")
        self.send_header("stencil-cost-usd", "0.0000412")
        self.send_header("x-request-id", "mock-req-0001")
        for name, value in self._extra_headers().items():
            self.send_header(name, str(value))
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", 8077), Handler).serve_forever()
