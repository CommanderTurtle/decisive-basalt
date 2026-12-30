"""Position-preserving Spotlight requests over resident prefill attention."""
from __future__ import annotations

import json
import math
import re
from array import array
from uuid import uuid4

from serve.decision import speech
from serve.decision.admission import Control, DecisionError
from serve.decision.transport import BodyError, decode
from serve.engine.errors import EngineError

PATH = "/v1/spotlight"
BODY_MAX = 32 << 20
TOKEN_LIMIT = 1 << 20
WINDOW = 8192
DEPTHS = {"low": 12, "med": 20, "high": 28, "max": 36}
ALIASES = ("whiskers-latest", "whiskers-1.0.0", "basalt-spotlight")
_PLACEHOLDER = re.compile(r"{{|}}|{intent}")


def _invalid_number(_):
    raise ValueError("send finite JSON numbers")


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def unpack(body, headers, limit):
    codings = headers.get_all("Content-Encoding", [])
    if codings and codings[0].strip().lower() not in ("identity", "gzip", "zstd"):
        raise BodyError(415, "use identity, gzip or zstd")
    data = decode(body, codings, limit)
    try:
        return json.loads(data.decode("utf-8"), parse_constant=_invalid_number, object_pairs_hook=_unique)
    except RecursionError:
        raise ValueError("Spotlight JSON nesting is too deep") from None


def _string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    value.encode("utf-8")
    return value


def model(req, multi):
    if not isinstance(req, dict):
        raise ValueError("send a Spotlight JSON object")
    name = _string(req.get("model", ALIASES[0]), "model")
    return None if not multi and name in ALIASES else name


def parse(req):
    state, source = req.get("state", {}), req.get("source", "")
    items, questions = req.get("items"), req.get("questions")
    thinking = _string(req.get("thinking", "med"), "thinking")
    if thinking not in DEPTHS:
        raise ValueError("thinking must be low, med, high or max")
    if not isinstance(state, dict) or not isinstance(source, str):
        raise ValueError("state must be an object and source a string")
    if not isinstance(items, list) or not items or not all(isinstance(item, str) for item in items):
        raise ValueError("items must be a non-empty string array")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= 32:
        raise ValueError("send 1 to 32 questions")
    if len(items) * len(questions) > TOKEN_LIMIT * 2:
        raise DecisionError(413, "response exceeds 2,097,152 scores")
    intent = next((s for s in (state.get("intent"), state.get("task")) if isinstance(s, str) and s.strip()), "")
    probes = {}
    for qid, question in questions.items():
        _string(qid, "question id")
        probes[qid] = _string(question.get("probe") if isinstance(question, dict) else None, "probe")
    try:
        prefix = json.dumps({"state": state, "source": source}, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except RecursionError:
        raise ValueError("state nesting is too deep") from None
    return prefix + "\n", intent, items, probes, DEPTHS[thinking]


def expand(probe, intent):
    substitutions = {"{{": "{", "}}": "}", "{intent}": intent or "{intent}"}
    if len(probe) + probe.count("{intent}") * max(0, len(intent) - 8) > WINDOW * 256:
        raise DecisionError(413, "expanded probe exceeds the window")
    return _PLACEHOLDER.sub(lambda m: substitutions[m[0]], probe)


def _tokens(tok, text, budget, control):
    ids = []
    for start in range(0, len(text), 16384):
        control.check()
        part = text[start:start + 16384]
        ids.extend(tok.encode(part, plain=((0, len(part)),)))
        if len(ids) > budget:
            raise DecisionError(413, "Spotlight token budget exceeded")
    return ids


def _prepare(tok, parsed, window, control):
    prefix, intent, items, probes, depth = parsed
    head = _tokens(tok, prefix, window - 2, control)
    tails = {qid: _tokens(tok, expand(probe, intent), window - len(head) - 1, control)
             for qid, probe in probes.items()}
    if not all(tails.values()):
        raise ValueError("each probe must yield at least one token")
    room = window - len(head) - max(map(len, tails.values()))
    budget = TOKEN_LIMIT - (window - room)
    tokens, ends = array("i"), array("I")
    for item in items:
        # Each item's terminal newline belongs to its own span, including an empty line.
        span = _tokens(tok, item + "\n", budget - len(tokens), control)
        if not span:
            raise ValueError("each item must yield at least one token")
        tokens.extend(span)
        ends.append(len(tokens))
    if len(tokens) > room and room < window // 4:
        raise DecisionError(413, "leave a quarter of the window for items in a multi-window request")
    return head, tokens, ends, tails, depth


def _score(decisions, control, depth, head, tokens, ends, tail, window):
    size = window - len(head) - len(tail)
    windows = (len(tokens) + size - 1) // size
    scores = []
    mass = 0.0
    item_start = left = 0
    for index in range(windows):
        control.check()
        # Balance the final window as well. One item can cover several windows.
        right = (index + 1) * len(tokens) // windows
        ids = head + tokens[left:right].tolist() + tail
        with decisions.lease(control):
            values = decisions.svc.engine.spotlight(ids, depth, len(head), len(ids) - len(tail), control)
        if len(values) != right - left:
            raise EngineError("Spotlight returned an incomplete window")
        start = left
        while start < right:
            end = min(ends[len(scores)], right)
            mass += len(values) * math.fsum(values[start - left:end - left])
            if end == ends[len(scores)]:
                scores.append(mass / (end - item_start))
                item_start, mass = end, 0.0
            start = end
        left = right
    peak = max(scores)
    if peak <= 0 or not math.isfinite(peak):
        raise EngineError("invalid Spotlight attention mass")
    return {"scores": [s / peak for s in scores]}, len(tokens) + windows * (len(head) + len(tail))


def access(services):
    enabled = [svc for svc in services if svc.jev is not None]
    if not enabled:
        return 404, "enable Spotlight with --jev N"
    if any(not svc.loaded() or getattr(svc.engine, "info", {}).get("spotlight") for svc in enabled):
        return 204, ""
    return 503, "load an engine with Spotlight support"


def run(decisions, body, cancel, take_turn, *, check_audio=None):
    control = Control(cancel, decisions.timeout)
    with decisions.gate.admit():
        if "assets" in body:
            body = speech.resolve(body, "items", parse, decisions.svc, control, check_audio, BODY_MAX)
        parsed = parse(body)
        selected = take_turn(control)
        if selected is None:
            raise DecisionError(503, "Spotlight requires a decision-enabled replica")
        with selected.lease(control):
            engine = selected.svc.engine
            depth_limit = getattr(engine, "info", {}).get("spotlight", 0)
            if not depth_limit:
                raise DecisionError(503, "load a Spotlight-capable engine with --jev enabled")
            if parsed[-1] > depth_limit:
                raise ValueError(f"choose a thinking depth up to {depth_limit} layers")
            window = min(WINDOW, engine.max_context - 9)
        head, tokens, ends, tails, depth = _prepare(selected.svc.tok, parsed, window, control)
        answers, computed, usage = {}, {}, 0
        for qid, tail in tails.items():
            key = tuple(tail)
            if key not in computed:
                computed[key], count = _score(selected, control, depth, head, tokens, ends, tail, window)
                usage += count
            answers[qid] = computed[key]
        control.check()
        return {"answers": answers, "usage": {"input_tokens": usage}}


def response(status, body, headers):
    headers = {**(headers or {}), "X-Request-Id": uuid4().hex, "Cache-Control": "no-store"}
    if status == 200:
        headers["stencil-cost-usd"] = "0"
    else:
        if status in (429, 503):
            headers.setdefault("Retry-After", "1")
        codes = {401: "unauthorized", 403: "forbidden", 404: "not_found", 413: "payload_too_large",
                 415: "unsupported_encoding", 429: "rate_limited", 499: "request_aborted", 504: "timeout"}
        error = body.get("error", {})
        message = error.get("message", "") if isinstance(error, dict) else body.get("message", str(error))
        body = {"error": codes.get(status, "server_error" if status >= 500 else "invalid_request"),
                "message": message}
    return body, headers
