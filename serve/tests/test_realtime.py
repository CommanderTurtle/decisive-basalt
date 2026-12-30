"""Exercise the real upgrade, microphone turns and System One hand-off over loopback."""
import base64
import json
import unittest
from unittest import mock

from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from serve import ROOT
from serve.decision.engine import Decisions
from serve.engine.audio import AudioError
from serve.engine.errors import EngineError
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.tests.test_decision import Scorer
from serve.tests.test_endpointing import quiet, signal
from serve.util.text import ByteTokenizer

QUESTIONS = {"question": {"type": "noul", "instructions": "Is this a question?"},
             "tone": {"type": "choice", "criteria": {"neutral": "factual", "unclear": "uncertain"}}}


def packet(data):
    return json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(data).decode()})


def send(ws, kind, **fields):
    ws.send(json.dumps({"type": kind, **fields}))


def service(name):
    tok = ByteTokenizer()
    svc = Service(Scorer(tok), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name=name)
    svc.jev = Decisions(svc)
    svc.audio = mock.Mock()
    return svc


class Realtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = service("local")
        cls.httpd = serve(cls.svc, port=0)
        cls.addClassCleanup(cls.httpd.server_close)
        cls.addClassCleanup(cls.httpd.shutdown)

    def setUp(self):
        self.audio = self.svc.audio = mock.Mock()
        self.audio.transcribe_pcm.return_value = "is it ready"
        self.svc.engine.calls.clear()

    def receive(self, ws, kind):
        obj = json.loads(ws.recv(timeout=4))
        self.assertEqual(obj["type"], kind, obj)
        return obj

    def open(self, httpd=None, query="", **kwargs):
        port = (httpd or self.httpd).server_port
        url = f"ws://127.0.0.1:{port}/v1/realtime{query}"
        ws = self.enterContext(connect(url, proxy=None, open_timeout=3, close_timeout=1, **kwargs))
        self.assertEqual(self.receive(ws, "session.created")["sample_rate"], 16000)
        return ws

    def test_automatic_turns_release_router_and_only_score_final_text(self):
        ws = self.open()
        send(ws, "session.update", model="local", questions=QUESTIONS)
        self.receive(ws, "session.updated")
        with mock.patch.object(self.svc.jev, "run", wraps=self.svc.jev.run) as decide:
            for number in (1, 2):
                message = packet(signal(1100) + quiet(480))
                ws.send([message[:2000], message[2000:]])
                self.assertEqual(self.receive(ws, "input_audio_buffer.speech_started")["item_id"], number)
                self.assertEqual(self.httpd.router.running, 0)
                self.assertEqual(self.audio.transcribe_pcm.call_count, number - 1)
                ws.send(packet(quiet(20)))
                self.receive(ws, "input_audio_buffer.speech_stopped")
                self.assertEqual(self.receive(ws, "transcription.delta")["delta"], "is it ready")
                done = self.receive(ws, "transcription.done")
                self.assertEqual((done["item_id"], done["active_ms"], done["reason"]), (number, 1100, "silence"))
                result = self.receive(ws, "transcription.decisions")
                self.assertEqual(result["item_id"], number)
                self.assertEqual(result["answers"].keys(), QUESTIONS.keys())
                self.assertIn("noul", result["answers"]["question"])
                self.assertEqual(self.httpd.router.running, 0)
                self.assertEqual(self.svc.jev.gate.outstanding, 0)
                self.assertEqual(decide.call_count, number)
                state = decide.call_args.args[0]["state"]
                self.assertEqual(state["transcript"], done["text"])
                self.assertEqual(state["whitespace_terms_per_second"], 2.73)
            self.assertTrue(self.svc.engine.calls)
            send(ws, "input_audio_buffer.commit", final=True)
            self.assertEqual(self.receive(ws, "session.done")["duration_ms"], 3200)
            self.assertEqual(decide.call_count, 2)

    def test_clear_then_manual_commit_and_empty_commit(self):
        ws = self.open(query="?model=local")
        send(ws, "session.update", turn_detection=None)
        self.receive(ws, "session.updated")
        send(ws, "input_audio_buffer.commit")
        ws.send(packet(signal(10)))
        self.receive(ws, "input_audio_buffer.speech_started")
        send(ws, "input_audio_buffer.clear")
        self.receive(ws, "input_audio_buffer.cleared")
        data = quiet(800) + signal(55) + quiet(600)
        ws.send(packet(data))
        self.assertEqual(self.receive(ws, "input_audio_buffer.speech_started")["audio_start_ms"], 10)
        send(ws, "input_audio_buffer.commit", final=True)
        self.receive(ws, "input_audio_buffer.speech_stopped")
        self.receive(ws, "transcription.delta")
        self.assertEqual(self.receive(ws, "transcription.done")["reason"], "commit")
        self.assertEqual(self.receive(ws, "session.done")["duration_ms"], 1465)
        self.audio.transcribe_pcm.assert_called_once_with(data)
        self.assertFalse(self.svc.engine.calls)

    def test_silence_and_empty_transcript_skip_decisions(self):
        ws = self.open()
        self.audio.transcribe_pcm.return_value = ""
        send(ws, "session.update", questions=QUESTIONS)
        self.receive(ws, "session.updated")
        ws.send(packet(quiet(600) + signal(120) + quiet(500)))
        send(ws, "input_audio_buffer.commit", final=True)
        self.receive(ws, "input_audio_buffer.speech_started")
        self.receive(ws, "input_audio_buffer.speech_stopped")
        self.assertEqual(self.receive(ws, "transcription.done")["text"], "")
        self.receive(ws, "session.done")
        self.assertFalse(self.svc.engine.calls)

    def test_malformed_and_unsupported_requests_fail_before_asr(self):
        for event in ["[]", b"binary", packet(b"x"), packet(quiet(2001)),
                      '{"type":"input_audio_buffer.append","audio":"-!"}',
                      '{"type":"input_audio_buffer.commit","final":1}',
                      '{"type":"session.update","turn_detection":{"threshold":true}}',
                      '{"type":"session.update","questions":{"location":{"type":"box"}}}',
                      '{"type":"session.update","model":"missing"}']:
            with self.subTest(event=event[:60]), self.open() as ws:
                ws.send(event)
                self.assertEqual(self.receive(ws, "error")["code"], 400)
        self.audio.transcribe_pcm.assert_not_called()

    def test_configuration_is_bound_before_capture(self):
        with mock.patch.object(self.svc, "jev", None), self.open() as ws:
            send(ws, "session.update", questions=QUESTIONS)
            self.assertEqual(self.receive(ws, "error")["code"], 400)
        with self.open() as ws:
            ws.send(packet(signal(100)))
            self.receive(ws, "input_audio_buffer.speech_started")
            send(ws, "session.update", turn_detection=None)
            self.assertEqual(self.receive(ws, "error")["code"], 400)
        with mock.patch("serve.realtime.UPLOAD_SECONDS", 1), self.open() as ws:
            ws.send(packet(quiet(740)))
            send(ws, "input_audio_buffer.clear")
            self.receive(ws, "input_audio_buffer.cleared")
            ws.send(packet(signal(400)))
            self.assertEqual(self.receive(ws, "error")["code"], 400)
        self.audio.transcribe_pcm.assert_not_called()

    def test_access_checked_before_upgrade(self):
        for kwargs in [{"origin": "http://foreign.example"}, {"additional_headers": {"Sec-Fetch-Site": "cross-site"}}]:
            with self.assertRaises(InvalidStatus) as err:
                self.open(**kwargs)
            self.assertEqual(err.exception.response.status_code, 403)
        with mock.patch.object(self.httpd.router.shared, "api_key", "test"):
            with self.assertRaises(InvalidStatus) as err:
                self.open(query="?key=test")
            self.assertEqual(err.exception.response.status_code, 401)
            self.open(additional_headers={"Authorization": "Bearer test"}).close()
        with mock.patch.object(self.svc, "audio", None):
            with self.assertRaises(InvalidStatus) as err:
                self.open()
            self.assertEqual(err.exception.response.status_code, 501)

    def test_limit_and_busy_encoder(self):
        with self.open() as ws:
            ws.send("x" * 100000)
            with self.assertRaises(ConnectionClosed) as closed:
                ws.recv(timeout=3)
            self.assertEqual(closed.exception.rcvd.code, 1009)
        self.audio.transcribe_pcm.side_effect = AudioError(429, "busy")
        with self.open() as ws:
            ws.send(packet(signal(160) + quiet(500)))
            self.receive(ws, "input_audio_buffer.speech_started")
            self.receive(ws, "input_audio_buffer.speech_stopped")
            self.assertEqual(self.receive(ws, "error")["code"], 429)
        self.assertFalse(self.svc.engine.calls)

    def listen(self, ws):
        send(ws, "session.update", model="local", questions=QUESTIONS)
        self.receive(ws, "session.updated")
        ws.send(packet(signal(200) + quiet(500)))
        for kind in ("input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped",
                     "transcription.delta", "transcription.done"):
            self.receive(ws, kind)

    def test_decision_error_after_text_releases_the_turn(self):
        with self.open() as ws, mock.patch.object(self.svc.engine, "score", side_effect=EngineError("test")):
            self.listen(ws)
            self.assertEqual(self.receive(ws, "error")["code"], 500)
            self.assertEqual(self.httpd.router.running, 0)
            self.assertEqual(self.svc.jev.gate.outstanding, 0)

    def test_disconnect_cancels_queued_decision(self):
        other = service("other")
        target = service("local")
        target.audio = self.audio
        router = Router([other, target])
        router.current = other
        self.addCleanup(router.stop)
        held = router.join(other)
        self.addCleanup(router.leave, held)
        httpd = serve(router, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        with self.open(httpd) as ws:
            self.listen(ws)
            with router.cv:
                self.assertTrue(router.cv.wait_for(lambda: len(router.queue) == 1, 3))
        with router.cv:
            self.assertTrue(router.cv.wait_for(lambda: not router.queue, 3))
        self.assertFalse(target.engine.calls)
        self.assertEqual(target.jev.gate.outstanding, 0)
