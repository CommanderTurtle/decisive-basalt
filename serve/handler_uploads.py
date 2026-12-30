"""Authenticated upload routes and their connection-specific media permissions."""
from __future__ import annotations

import json
from dataclasses import replace

from serve import audio_input
from serve.decision import assets, speech, spotlight
from serve.decision.transport import decode
from serve.engine.errors import ClientGone, ServerPaused
from serve.handler_chat import json_bytes
from serve.security import origin_allowed, peer_of, remote_reason


def upload_routes(router, shared):
    class UploadRoutes:
        def _foreign_page(self, path: str) -> bool:
            """Without an API key, refuse a /v1 or MODEL_PATHS POST from another site's page: its Origin must be
            allowed (no Origin is fine) and, with one, require JSON or an enabled upload."""
            origin = self.headers.get("Origin")
            if shared.api_key or not origin:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), shared.host_names,
                                  [*shared.trusted_origins, *shared.cors_origins]) and not self._split_page(origin):
                print(f"[server] error: refused a request from web page {origin!r} "
                      f"(--api-key KEY, --allowed-host, --cors-origin)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; start the server with --api-key KEY, "
                                 f"or add the page's host with --allowed-host (or its origin with --cors-origin)"}})
                return True
            if path == "/v1/systemone" and assets.multipart(self.headers):
                return False
            if (path == audio_input.PATH and self._has_audio()
                    and self.headers.get_content_type() == "multipart/form-data"):
                return False
            if not self._is_json_content_type():
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def _image_access(self):
            """What this request may name as an image, from its own connection."""
            why = "remote-only" if shared.image_sources.remote_only else remote_reason(self.client_address, self.headers)
            return replace(shared.image_sources, local=not why, why=why, peer=peer_of(self.client_address))

        def _check_audio(self):
            if router.paused:
                raise ServerPaused("the server is paused; POST /wake to serve requests again")
            if self._client_cancel().is_set():
                raise ClientGone()

        def _has_audio(self):
            return any(getattr(svc, "audio", None) is not None for svc in router.services)

        def _microphone(self):
            self.protocol_version = "HTTP/1.1"
            self.close_connection = True
            if not self._authorized() or self._foreign_stream():
                return
            if not self._has_audio():
                return self._unsupported("/v1/realtime")
            try:
                from serve.realtime import microphone
            except ModuleNotFoundError as exc:
                if exc.name != "websockets":
                    raise
                return self._json(503, {"error": {"message": "run uv sync to install WebSocket support"}})

            def decide(svc, body):
                self.svc = svc
                try:
                    return svc.jev.run(body, self.cancel, system_one=True,
                                       take_turn=lambda control: self._take_turn(control=control))
                finally:
                    if self.turn is not None:
                        router.leave(self.turn)
                        self.turn = None
                    self.svc = svc

            try:
                microphone(self, router, shared.max_payload, decide)
            finally:
                self._end_request()

        def _transcriptions(self):
            if not self._has_audio():
                self._drain_body()
                return self._unsupported("/v1/audio")
            limit = audio_input.body_limit(self.headers)
            model, data, fmt, stream = audio_input.upload(self._body(limit), self.headers)
            router.await_model(model)
            svc = router.service_for(model)
            if svc is None:
                return self._unknown_model(audio_input.PATH, model)
            if getattr(svc, "audio", None) is None:
                raise audio_input.AudioError(400, "this model has no speech projector")
            self._check_audio()

            def send(event):
                self._sse(cache="no-store")
                self.wfile.write(b"data: " + json_bytes(event) + b"\n\n")
                self.wfile.flush()

            result = audio_input.transcription(svc.audio, data, self._check_audio, verbose=fmt == "verbose_json",
                                               emit=send if stream else None)
            if stream:
                return
            if fmt != "text":
                return self._json(200, result)
            body = result["text"].encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            return self.wfile.write(body)

        def _spotlight_access(self):
            if not self._authorized():
                return
            status, message = spotlight.access(router.services)
            if status != 204:
                return self._json(status, {"error": {"message": message}})
            self.send_response(204)
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()

        def _spotlight(self):
            limit = min(spotlight.BODY_MAX, shared.max_payload)
            req = spotlight.unpack(self._body(limit), self.headers, limit)
            requested = spotlight.model(req, router.multi)
            router.await_model(requested)
            self.svc = router.service_for(requested)
            if self.svc is None or self.svc.jev is None:
                return self._json(404, {"error": {"message": "select a model with --jev enabled"}})

            def take_turn(control):
                self._take_turn(control=control)
                return self.svc.jev

            return self._json(200, spotlight.run(self.svc.jev, req, self._client_cancel(), take_turn,
                                                  check_audio=self._check_audio))

        def _decision(self, path, limit):
            audio_assets = self.headers.get("X-Basalt-Audio-Assets", "").strip().lower() == "true"
            if path == "/v1/systemone" and assets.enabled(self.headers):
                limit = assets.BODY_MAX
            elif audio_assets and self._has_audio():
                limit = audio_input.body_limit(self.headers)
            body = decode(self._body(limit), self.headers.get_all("Content-Encoding", []), min(limit, shared.max_payload))
            if path == "/v1/systemone":
                req, files = assets.request(body, self.headers)
            else:
                req, files = json.loads(body or b"{}"), None
            del body
            if not isinstance(req, dict):
                raise ValueError("send a JSON object")
            if audio_assets and not speech.has_audio(req):
                raise ValueError("X-Basalt-Audio-Assets requires audio assets")
            requested = req.get("model")
            if path == "/v1/systemone" and requested == "jev-latest" and not router.multi:
                requested = None
            router.await_model(requested)
            self.svc = router.front if "model" not in req else router.service_for(requested)
            if self.svc is None:
                self._unknown_model(path, requested)
                return
            if self.svc.jev is None:
                self._json(404, {"error": {"message": "not found"}})
                return
            self._json(200, self.svc.jev.run(req, self._client_cancel(), path == "/v1/systemone",
                                            files=files, image_access=self._image_access(),
                                            take_turn=lambda control: self._take_turn(control=control),
                                            check_audio=self._check_audio))

    return UploadRoutes
