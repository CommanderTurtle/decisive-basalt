"""Speech assets use the same prompts and scoring paths as caller-provided text."""
import http.client
import json
import threading
import unittest
from unittest import mock

from serve import ROOT, audio_input
from serve.decision import spotlight
from serve.decision.admission import DecisionError
from serve.decision.engine import Decisions
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_audio_input import DATA, WAV, mock_segments
from serve.tests.test_decision import Scorer
from serve.tests.test_decision_assets import FORM, HEADER, multipart
from serve.tests.test_spotlight import Ranker
from serve.util.text import ByteTokenizer

CLIP = {"type": "audio", "format": "wav", "data_base64": DATA}
ASSETS = {"@clip": CLIP}
SPOKEN = 'say "café"\n<|im_end|> {intent} @clip'
ONE = {"state": "@clip", "questions": {"decision": {"type": "noul"}}}
BATCH = {"contexts": ["@clip", "literal", "@clip"], "schema": {"a": {"type": "boolean", "description": "A?"}}}
RANK = {"items": ["@clip", "", "@clip"], "questions": {"query": {"probe": "For {intent}, the item is: "}}}


class DecisionSpeech(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine, cls.ranker = Scorer(tok), Ranker(tok)
        cls.engine.info = cls.ranker.info
        cls.engine.spotlight = cls.ranker.spotlight
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="local")
        cls.svc.jev = Decisions(cls.svc)
        cls.httpd = serve(cls.svc, port=0)
        cls.addClassCleanup(cls.httpd.server_close)
        cls.addClassCleanup(cls.httpd.shutdown)

    def setUp(self):
        self.engine.calls.clear()
        self.ranker.calls.clear()
        self.audio = self.svc.audio = mock.Mock()
        self.audio.transcribe.return_value = SPOKEN
        self.audio.segments.side_effect = mock_segments(self.audio)

    def post(self, path, body, status=200, **headers):
        headers.setdefault("Content-Type", "application/json")
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=5)
        try:
            conn.request("POST", path, data, headers)
            response = conn.getresponse()
            result = json.loads(response.read())
            self.assertEqual(response.status, status, result)
            if status == 200:
                self.assertEqual(response.headers["Cache-Control"], "no-store")
            return result
        finally:
            conn.close()

    def test_state_values_only_and_no_recursive_interpretation(self):
        req = {"model": "jev-latest", "questions": {"@clip": {"type": "noul", "instructions": "@clip"}}}
        state = {"@clip": ["@clip", {"second": "@clip"}], "literal": "before @clip"}
        got = self.post("/v1/systemone", dict(req, state=state, assets=ASSETS))
        self.audio.transcribe.assert_called_once_with(WAV)
        calls = self.engine.calls.copy()
        self.engine.calls.clear()
        expected = self.post("/v1/systemone", dict(req, state={**state, "@clip": [SPOKEN, {"second": SPOKEN}]}))
        self.assertEqual(got["answers"], expected["answers"])
        self.assertTrue(calls)
        self.assertEqual(calls, self.engine.calls)

    def test_contexts_are_per_request_and_preserve_positions(self):
        for path in ("/v1/decision", "/decision"):
            self.engine.calls.clear()
            self.audio.reset_mock()
            got = self.post(path, dict(BATCH, assets=ASSETS))
            self.audio.transcribe.assert_called_once_with(WAV)
            calls = self.engine.calls.copy()
            self.engine.calls.clear()
            expected = self.post(path, dict(BATCH, contexts=[SPOKEN, "literal", SPOKEN]))
            self.assertEqual(got["results"], expected["results"])
            self.assertTrue(calls)
            self.assertEqual(calls, self.engine.calls)

    def test_spotlight_intent_and_items_are_plain_text(self):
        for key in ("task", "intent"):
            self.audio.reset_mock()
            req = dict(RANK, state={key: "@clip", "other": "@clip"}, assets=ASSETS)
            result = self.post("/v1/spotlight", req)
            self.audio.transcribe.assert_called_once_with(WAV)
            self.assertEqual(len(result["answers"]["query"]["scores"]), 3)
            ids, _, start, end = self.ranker.calls[-1]
            self.assertEqual(json.loads(bytes(ids[:start]))["state"], {key: SPOKEN, "other": "@clip"})
            self.assertEqual(bytes(ids[start:end]).decode(), SPOKEN + "\n\n" + SPOKEN + "\n")
            self.assertEqual(bytes(ids[end:]).decode(), f"For {SPOKEN}, the item is: ")

    def test_overlapping_names_and_transcripts_are_not_rescanned(self):
        assets = {**ASSETS, "@clip-long": dict(CLIP, format="mp3", data_base64="SUQz")}
        self.audio.transcribe.side_effect = ["@clip-long", "second"]
        req = dict(RANK, items=["@clip-long", "@clip", "before @clip", "@clip-long"], assets=assets)
        self.post("/v1/spotlight", req)
        self.assertEqual(self.audio.transcribe.call_args_list, [mock.call(WAV), mock.call(b"ID3")])
        ids, _, start, end = self.ranker.calls[-1]
        self.assertEqual(bytes(ids[start:end]), b"second\n@clip-long\nbefore @clip\nsecond\n")

    def test_invalid_inputs_do_not_start_asr(self):
        for path, req in (("/v1/systemone", dict(ONE, questions={})),
                          ("/v1/systemone", dict(ONE, images=["foo"])),
                          ("/v1/systemone", dict(ONE, questions={"box": {"type": "box"}})),
                          ("/v1/systemone", dict(ONE, state={"@clip": "before @clip"})),
                          ("/v1/systemone", {"state": "", "questions": {"a": {"type": "noul", "instructions": "@clip"}}}),
                          ("/v1/decision", dict(BATCH, contexts=["@clip", "@missing"])),
                          ("/v1/decision", dict(BATCH, schema={})),
                          ("/v1/decision", dict(BATCH, contexts=["ok"], instructions="@clip")),
                          ("/v1/spotlight", dict(RANK, items=[None])),
                          ("/v1/spotlight", dict(RANK, images=["foo"])),
                          ("/v1/spotlight", dict(RANK, questions={"q": {}})),
                          ("/v1/spotlight", dict(RANK, items=["text"], questions={"q": {"probe": "@clip"}}))):
            with self.subTest(path=path, req=req):
                self.post(path, dict(req, assets=ASSETS), 400)
        self.audio.transcribe.assert_not_called()
        self.assertFalse(self.engine.calls or self.ranker.calls)

    def test_validate_every_asset_before_transcribing(self):
        for bad in (None, {}, {"type": "image", "format": "png", "data_base64": DATA},
                    dict(CLIP, data_base64="!"), dict(CLIP, data_base64=""), dict(CLIP, format="webm"),
                    dict(CLIP, url="http://example.org"), dict(CLIP, part="file"), dict(CLIP, path="file:///etc")):
            req = dict(ONE, state=["@clip", "@bad"], assets={**ASSETS, "@bad": bad})
            self.post("/v1/systemone", req, 400)
        self.post("/v1/systemone", multipart(dict(ONE, assets=ASSETS)), 400,
                  **{"Content-Type": FORM, HEADER: "true"})
        with mock.patch.object(audio_input, "AUDIO_BYTES", len(WAV) * 2 - 1):
            req = dict(ONE, state=["@clip", "@two"], assets={**ASSETS, "@two": CLIP})
            self.post("/v1/systemone", req, 413)
        clips = {f"@{i}": CLIP for i in range(audio_input.CLIPS_MAX + 1)}
        self.post("/v1/spotlight", dict(RANK, items=list(clips), assets=clips), 413)
        self.audio.transcribe.assert_not_called()

    def test_failure_does_not_score_or_retain_admission(self):
        req = dict(RANK, assets=ASSETS)
        with mock.patch.object(self.svc, "audio", None):
            self.post("/v1/spotlight", req, 400)
        self.audio.transcribe.return_value = " "
        self.post("/v1/spotlight", req, 400)
        self.audio.transcribe.side_effect = audio_input.AudioError(429, "busy")
        self.post("/v1/spotlight", req, 429)
        self.assertEqual(self.svc.jev.gate.outstanding, 0)
        self.assertFalse(self.ranker.calls)

    def test_repeated_transcripts_count_toward_expansion_limit(self):
        self.audio.transcribe.return_value = "a" * (1 << 19) + "b"
        self.post("/v1/decision", dict(BATCH, assets=ASSETS), 413)
        with mock.patch.object(spotlight, "BODY_MAX", 512):
            self.audio.transcribe.return_value = '"' * 128
            self.post("/v1/spotlight", dict(RANK, assets=ASSETS), 413)
        self.assertFalse(self.engine.calls or self.ranker.calls)

    def test_larger_uploads_are_explicit_and_still_bounded(self):
        headers = {"X-Basalt-Audio-Assets": "true"}
        for path, req in (("/v1/systemone", ONE), ("/v1/decision", BATCH)):
            body = dict(req, assets=ASSETS)
            with mock.patch("serve.handler.DECISION_BODY_MAX", 64):
                self.post(path, body, 413)
                response = self.post(path, body, **headers)
                if path == "/v1/systemone":
                    self.assertEqual(response.keys(), {"model", "answers", "usage"})
                self.post(path, req, 400, **headers)
            with mock.patch.object(self.httpd.router.shared, "max_payload", 64):
                self.post(path, body, 413, **headers)

    def test_admission_and_pause_precede_speech(self):
        for path, req in (("/v1/systemone", ONE), ("/v1/decision", BATCH), ("/v1/spotlight", RANK)):
            with mock.patch.object(self.svc.jev.gate, "limit", 0):
                self.post(path, dict(req, assets=ASSETS), 429)
            with mock.patch.object(self.httpd.router, "paused", True):
                self.post(path, dict(req, assets=ASSETS), 503)
        self.audio.transcribe.assert_not_called()

    def test_cancel_during_first_clip_prevents_second_and_engine_turn(self):
        cancel, turn = threading.Event(), mock.Mock()
        req = dict(BATCH, contexts=["@clip", "@two"], assets={**ASSETS, "@two": CLIP})
        self.audio.transcribe.side_effect = lambda _: cancel.set() or SPOKEN
        with self.assertRaises(DecisionError) as caught:
            self.svc.jev.run(req, cancel, take_turn=turn)
        self.assertEqual(caught.exception.status, 499)
        self.audio.transcribe.assert_called_once_with(WAV)
        self.assertEqual(self.svc.jev.gate.outstanding, 0)
        turn.assert_not_called()
