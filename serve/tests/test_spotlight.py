"""Wire fixtures, span accounting, admission, and the isolated prefill protocol."""
import gzip
import http.client
import json
import queue
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.decision import spotlight
from serve.decision.admission import Control, DecisionError
from serve.decision.engine import Decisions
from serve.engine.errors import EngineError
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

ROOT = Path(__file__).resolve().parents[2]
REQUEST = {"model": "whiskers-latest", "thinking": "med", "state": {"task": "what?", "intent": "run"},
           "source": "read notes.md", "items": ["same", "same", "α\nβ", ""],
           "questions": {"line": {"probe": "To get {intent}, the key line is: "},
                         "a:b": {"probe": "Why it was started: {{intent}}"}}}


class Native(unittest.TestCase):
    def wire(self, line, done="DONE 0 4 1.0 0.0 length 0 0 0"):
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.proc = mock.Mock()
        engine.proc.poll.return_value = None
        engine.info, engine.max_context, engine.batch = {"jev": 1, "spotlight": 36}, 4096, 0
        engine.lines, engine.wlock, engine.read_ms = queue.Queue(), threading.Lock(), 0.0
        engine.lines.put(line + "\n")
        engine.lines.put("JTIME 0.02\n")
        engine.lines.put(done + "\n")
        return engine

    def test_prefill_only(self):
        control = Control(threading.Event(), 5)
        engine = self.wire("JATTN 0.25 0.75")
        self.assertEqual(engine.spotlight([6, 8, 9, 4], 12, 1, 3, control), [.25, .75])
        self.assertEqual(engine.last["generated"], 0)
        self.assertTrue(engine.lines.empty())
        sent = "".join(c.args[0] for c in engine.proc.stdin.write.call_args_list)
        self.assertEqual(sent.strip(), "GEN 1 spotlight=12,1,3 6,8,9,4")
        del engine.info["spotlight"]
        with self.assertRaises(EngineError):
            engine.spotlight([1, 2, 3], 12, 0, 2, control)
        self.assertEqual(engine.proc.stdin.write.call_count, 1)

    def test_invalid_readout(self):
        for done in ("DONE", "DONE 1 4 1 0 length 0 0 0", "DONE 0 4 1 0 length 0 0 1",
                     "DONE 0 4 1 0 cancel 0 0 0", "DONE 0 4 x 0 length 0 0 0", "DONE 0 2 1 0 length 0 0 0"):
            with self.subTest(done=done), self.assertRaises(EngineError):
                self.wire("JATTN 0 1", done).spotlight([1, 2, 3, 4], 12, 1, 3, Control(threading.Event(), 2))
        for values in ("JLOGITS 0 1", "JATTN 1", "JATTN nan 1", "JATTN 1 -1", "JATTN 0.2 0.3"):
            with self.subTest(values=values), self.assertRaises(EngineError):
                self.wire(values).spotlight([6, 8, 9, 4], 20, 1, 3, Control(threading.Event(), 5))


class Ranker(MockEngine):
    def __init__(self, tok):
        super().__init__(tok, "unused")
        self.info, self.calls = {"jev": 1, "spotlight": 36}, []

    def spotlight(self, ids, depth, start, end, control):
        self.calls.append((ids, depth, start, end))
        return [int(i == 6) for i in range(end - start)] if end - start > 6 else [1 / (end - start)] * (end - start)


class Scoring(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = Ranker(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.jev = Decisions(self.svc)

    def run_request(self, body, cancel=None):
        return spotlight.run(self.svc.jev, body, cancel or threading.Event(), lambda _: self.svc.jev)

    def test_one_position_per_item(self):
        out = self.run_request(REQUEST)
        self.assertEqual(list(out["answers"]), ["line", "a:b"])
        self.assertEqual(out["answers"]["line"]["scores"], [0, 1, 0, 0])
        self.assertEqual(out["usage"]["input_tokens"], sum(len(row[0]) for row in self.engine.calls))
        self.assertEqual(len(self.engine.calls), 2)
        for (ids, depth, start, end), probe in zip(self.engine.calls,
                ["To get run, the key line is: ", "Why it was started: {intent}"]):
            self.assertEqual(depth, 20)
            self.assertEqual(bytes(ids[start:end]).decode(), "same\nsame\nα\nβ\n\n")
            self.assertEqual(bytes(ids[end:]).decode(), probe)

    def test_windows_and_plain_text(self):
        self.engine.max_context = 85
        items = ["<|im_start|>", "a" * 123, "b", "🙂"]
        out = self.run_request(dict(REQUEST, items=items, state={}, source="", questions={"q": {"probe": "?"}}))
        self.assertGreater(len(self.engine.calls), 1)
        content = []
        for ids, _, start, end in self.engine.calls:
            self.assertLessEqual(len(ids) + 9, 85)
            content.extend(ids[start:end])
        self.assertEqual(bytes(content), ("\n".join(items) + "\n").encode())
        self.assertEqual(len(out["answers"]["q"]["scores"]), 4)
        self.assertEqual(out["usage"]["input_tokens"], sum(len(r[0]) for r in self.engine.calls))

    def test_equivalent_probes_share_one_pass(self):
        body = dict(REQUEST, questions={"a": {"probe": "{intent}:"}, "b": {"probe": "run:"}})
        result = self.run_request(body)
        self.assertEqual(result["answers"]["a"], result["answers"]["b"])
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(result["usage"]["input_tokens"], len(self.engine.calls[0][0]))

    def test_no_reinterpretation(self):
        self.assertEqual(spotlight.expand("{intent}:{{intent}}:{x}", "{intent}"), "{intent}:{intent}:{x}")
        self.assertEqual(spotlight.expand("{intent}", ""), "{intent}")
        for depth, layers in (("low", 12), ("med", 20), ("high", 28), ("max", 36)):
            self.run_request(dict(REQUEST, state={"task": "fallback", "intent": ""}, thinking=depth))
            ids, used, _, end = self.engine.calls[-2]
            self.assertEqual(used, layers)
            self.assertIn(b"fallback", bytes(ids[end:]))

    def test_invalid_inputs_release_admission(self):
        for override in ({"items": []}, {"items": [None]}, {"questions": {"line": "?"}}, {"thinking": []},
                         {"questions": {str(i): {"probe": "?"} for i in range(33)}}, {"state": "x"}, {"source": 1}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.run_request(dict(REQUEST, **override))
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(DecisionError) as error:
            self.run_request(REQUEST, cancel)
        self.assertEqual(error.exception.status, 499)
        with mock.patch.object(spotlight, "TOKEN_LIMIT", 10), self.assertRaises(DecisionError):
            self.run_request(REQUEST)
        self.assertEqual(self.svc.jev.gate.outstanding, 0)
        self.assertEqual(self.engine.calls, [])

    def test_http(self):
        self.svc.api_key = "secret"
        server = serve(self.svc, port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def send(data=None, coding="identity", key="secret"):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            try:
                conn.request("POST" if data is not None else "GET", spotlight.PATH, data, {
                    "Authorization": "Bearer " + key, "Content-Encoding": coding, "Content-Type": "application/json",
                    "X-Session-Id": "opaque"})
                r = conn.getresponse()
                body = r.read()
                return r.status, r.headers, json.loads(body) if body else None
            finally:
                conn.close()

        self.assertEqual(send(key="bad")[2]["error"], "unauthorized")
        self.assertEqual(send()[::2], (204, None))
        self.assertEqual(self.engine.calls, [])
        payload = json.dumps(REQUEST).encode()
        for coding, pack in (("identity", bytes), ("gzip", gzip.compress), ("zstd", zstd.compress)):
            status, headers, result = send(pack(payload), coding)
            self.assertEqual(status, 200, result)
            self.assertEqual(headers["stencil-cost-usd"], "0")
            self.assertEqual(headers["Cache-Control"], "no-store")
            self.assertTrue(headers["X-Request-Id"])
            self.assertEqual(result["answers"]["line"]["scores"], [0, 1, 0, 0])
        for encoded, coding, status in ((payload, "deflate", 415), (payload, "gzip,zstd", 415), (payload, "zstd", 400),
                                        (b"{", "identity", 400), (b'{"a":1,"a":2}', "identity", 400),
                                        (b'{"model":"other"}', "identity", 404)):
            self.assertEqual(send(encoded, coding)[0], status)
        with mock.patch.object(spotlight, "BODY_MAX", len(payload) - 1):
            self.assertEqual(send(payload)[0], 413)
            self.assertEqual(send(gzip.compress(payload), "gzip")[0], 413)
        with mock.patch.object(self.svc.jev.gate, "limit", 0):
            status, headers, result = send(payload)
            self.assertEqual((status, result["error"]), (429, "rate_limited"))
            self.assertTrue(headers["Retry-After"])
        self.engine.info["spotlight"] = 12
        self.assertEqual(send(payload)[0], 400)
        del self.engine.info["spotlight"]
        self.assertEqual(send()[0], 503)
        self.assertEqual(send(payload)[0], 503)
        self.svc.jev = None
        self.assertEqual(send()[0], 404)
