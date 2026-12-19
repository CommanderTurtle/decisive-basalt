# Spotlight • experimental attention ranking

Give the server an ordered list of items and a question phrased as the start of an answer.
Read one score per item. Typical items are lines from a tool, paths in a repository, or
blocks from earlier turns. Your client chooses the token budget and which items to keep.

[Quick start](#quick-start) · [OMP](#oh-my-pi) · [Request](#request) · [Probes](#probes)
· [Response](#response) · [Examples](#examples) · [Readout](#readout)
· [Limits](#limits) · [Errors](#errors) · [Validation](#validation) · [References](#references)

| Task | Endpoint | Output |
| --- | --- | --- |
| Rank a list | `POST /v1/spotlight` | Positional scores per question |
| Check access | `GET /v1/spotlight` | HTTP 204, empty body |
| Choose an answer or locate an object | [System One](decisions/system-one.md) | Typed answers and confidence |
| Apply a finite schema to many inputs | [Jev decisions](decisions.md) | Field values per context |

## Quick start

Build the native engine and use the server from the same checkout. Select a Qwen3.8-Flash-Next pack.
The existing `--jev` switch enables both APIs. Start with one lane:

```sh
bin/basalt serve model.basalt --jev 1 --port 8080
```

In a second terminal:

```sh
url=http://127.0.0.1:8080/v1/spotlight
curl -i "$url"
curl -sS "$url" -H 'Content-Type: application/json' -d '{
  "model": "whiskers-latest",
  "thinking": "med",
  "state": {"intent": "find the port setting"},
  "source": "read server.py",
  "items": ["import os", "PORT = 8080", "print(PORT)"],
  "questions": {"line": {"probe": "To get {intent}, the key line is: "}}
}'
```

The examples use the default local listener. With `--api-key`, send
`Authorization: Bearer KEY` or `x-api-key: KEY` on both methods. A GET checks authorization
and route configuration without loading the pack or ranking any items. A loaded engine
without support returns 503. A successful POST exercises the native readout.

## Oh My Pi

Set the **full URL** for Spotlight. System One takes a base URL instead.
Use a shell-local credential matching the server. For a keyless loopback instance,
OMP still expects a credential, so a local placeholder works.

```sh
export PI_SPOTLIGHT_EXPERIMENT=1
export STENCIL_SPOTLIGHT_URL=http://127.0.0.1:8080/v1/spotlight
export STENCIL_API_KEY=local-only
omp spot README.md --query 'how do I start the server?' --json
```

<details>
<summary>Session settings, tool output, find and compaction</summary>

Equivalent settings in OMP's settings file:

```yaml
spotlight:
  experiment:
    enabled: true
  url: http://127.0.0.1:8080/v1/spotlight
  model: whiskers-latest
  thinking: med
  timeoutMs: 5000
```

- Use `omp spot` to inspect raw scores. In an interactive session the client may experiment
  with holding a session out or shaping output with a score-free policy. To exercise scoring
  consistently in a new session, set `PI_SPOTLIGHT_HOLDOUT=0` and `PI_SPOTLIGHT_SCORE_FREE=0`.
- With tool output, OMP maps scores back to its original lines. With `find`, it ranks paths.
  `/compact spotlight` selects earlier context blocks. The client owns all three presentation policies.
- `spotlight.timeoutMs` controls the tool deadline. Size it for the local model, cold starts
  and the longest input you plan to read. Start with a short file and check the server log.
- For an OMP auth gateway, point the gateway's Stencil Cloud origin at the server and grant
  the client access to the Stencil provider. Direct clients can use the URL above.

</details>

## Request

Send UTF-8 JSON with `Content-Type: application/json`. For compressed JSON, choose a single
`Content-Encoding: zstd` or `gzip`. Identity is the default. Optional `X-Session-Id` identifies
the caller's session; the model receives only the state, source, items and rendered probe.

| Key | Type | Meaning |
| --- | --- | --- |
| `model` | string | Defaults to `whiskers-latest`. Aliases: `whiskers-latest`, `whiskers-1.0.0`, `basalt-spotlight`. |
| `state` | object | Defaults to `{}`. Include `task`, `intent`, `commands`, `said` and any additional JSON context. |
| `source` | string | Defaults to the empty string. A command, path or tool description. |
| `items` | string array | Required, at least one. Position distinguishes duplicates. An empty string and a multiline block each occupy one slot. |
| `questions` | object | Required, 1–32 unique nonblank keys. Each value contains a nonblank string `probe`. |
| `thinking` | string | Depth preset: `low`, `med` (default), `high`, `max`. |

Aliases select the local pack and its attention heads. They provide wire compatibility with
Whiskers clients. The published Whiskers weights, calibration and benchmark figures belong to
the hosted model. You can also use the model ID from `GET /v1/models` or the pack filename.

## Probes

A probe is a sentence prefix. The final token, including a trailing space when supplied,
is the query position. Choose words that point at evidence in the list.

| Goal | Example probe |
| --- | --- |
| Tool output | `To get {intent}, the key line is: ` |
| Source paths | `The source file that implements this is ` |
| Context | `The turn explaining why the test failed was: ` |

`{intent}` uses a nonblank `state.intent`, then `state.task`, then the literal placeholder.
`{{intent}}` yields literal `{intent}`. Expansion runs once. A value containing braces stays
intact. Every question uses the same algorithm; keys such as `files` and `line` label answers.

## Response

Illustrative shape for a three-item request:

```json
{"answers":{"line":{"scores":[0.17,1.0,0.36]}},"usage":{"input_tokens":72}}
```

Each score is a finite number from 0 through 1. A score of 1 marks a peak within a question.
Treat scores as relative relevance; use Jev for finite answer probabilities. To show
a selected subset in source order, pick the highest-scoring indices and sort the indices.

`usage.input_tokens` sums actual input lengths, including repeated state and probes across
windows. Identical tokenized probes share one computation. Output token count is zero.
POST responses include `X-Request-Id`, `Cache-Control: no-store` and, on success, `stencil-cost-usd: 0`.

## Examples

<details>
<summary>Python: rank repository paths for two goals with gzip</summary>

```python
import gzip
import json
import urllib.request

paths = ["lib/parse.py", "server/http.py", "tests/test_auth.py"]
body = {
    "source": "git ls-files",
    "items": paths,
    "state": {"intent": "validate a bearer token", "commands": ["git ls-files"]},
    "questions": {
        "implementation": {"probe": "The source file that implements this is "},
        "tests": {"probe": "To get {intent}, the test I would read is "},
    },
}
request = urllib.request.Request(
    "http://127.0.0.1:8080/v1/spotlight",
    data=gzip.compress(json.dumps(body).encode()),
    headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
)
with urllib.request.urlopen(request, timeout=60) as response:
    reply = json.load(response)
for name, answer in reply["answers"].items():
    scores = answer["scores"]
    assert len(scores) == len(paths)
    top = sorted(range(len(paths)), key=lambda i: -scores[i])[:2]
    print(name, [(paths[i], scores[i]) for i in sorted(top)])
print(reply["usage"]["input_tokens"])
```

</details>

<details>
<summary>curl: rank multiline turns with zstd</summary>

```sh
printf '%s' '{"state":{},"source":"compact","items":["user:\nfix auth","assistant:\nadded checks","test:\n401 expected, got 200"],"questions":{"failure":{"probe":"The failing assertion is: "}},"thinking":"low"}' |
  zstd -qc | curl -sS -i http://127.0.0.1:8080/v1/spotlight \
    -H 'Content-Type: application/json' -H 'Content-Encoding: zstd' --data-binary @-
```

</details>

## Readout

The resident model runs a fresh text prefill for each unique probe and window.
It reads a compact JSON prefix containing `state` and `source`, a newline, every item with
its own terminal newline, and the expanded probe. These parts are encoded separately as
plain text. This keeps BPE merges inside their spans and preserves literal control strings.

| `thinking` | Transformer layers | Attention layers sampled (zero-based) |
| --- | ---: | --- |
| `low` | 12 | 3, 7, 11 |
| `med` | 20 | through 19, every fourth layer |
| `high` | 28 | through 27, every fourth layer |
| `max` | 36 | through 35, every fourth layer |

1. At each sampled layer, take the final probe query and each item's keys after
   normalization and rotary embedding, before cache rotation and packing.
2. For each query head, compute `dot(query, grouped_key) / sqrt(256)` per item token.
   Apply a stable softmax over item tokens only. Average across query heads and sampled layers.
3. Multiply each window's token weights by its item-token count. This gives uniform attention
   a baseline of 1, even across different window lengths. Sum by item across window boundaries
   and divide by that item's token count, including its newline.
4. Divide by the question's peak item score. A uniform result yields ties at 1.

The CUDA side uses linear scratch space in the window length. A single-chunk prompt reads
keys directly. For a chunked prefill, the tap saves the item keys on the device until the
final query arrives. Only one vector of token weights returns to the host. The scoring
request skips sampling, generation and speculative draft work. Its partial-depth state
is discarded. The server releases the exclusive engine lease between windows.

## Limits

- 32 MiB each for the uploaded and decompressed body. The zstd window limit is 8 MiB.
- Up to 1,048,576 rendered tokens per question, counting the prefix and probe once.
  Up to 2,097,152 output scores across questions.
- Each native window holds up to `min(8192, context - 9)` tokens. For a multi-window list,
  reserve at least a quarter of that window for items. The service partitions the token
  stream evenly, carrying split item spans across windows. Windows share the state and
  probe; the context available to a given token begins at the start of its window.
  With `parallel`, the engine context is per slot. See [parallel slots](index.md#parallel-slots).
- Use a single full model stage and in-memory KV. Choose a depth supported by the pack.
  Start with the default KV configuration.
- `--jev-max-pending` and `--jev-timeout` bound concurrent requests and serving time.
  A disconnect or deadline triggers cancellation; OMP can set a shorter client timeout.

## Errors

Errors use `{"error":"rate_limited","message":"decision queue is full"}` style JSON.

| HTTP | Action |
| --- | --- |
| 400 | Check UTF-8 JSON, unique keys, string items, probe values and depth. Check compressor integrity. |
| 401 / 403 | Check credentials and allowed origins. OMP can cache a forbidden access result for six hours. |
| 404 | Check the full URL, model name and `--jev` switch. |
| 413 | Shorten the source, state or probes, or split a large request. |
| 415 | Use JSON with a single supported encoding. |
| 429 / 503 | Respect `Retry-After`; verify engine and server came from the same build. |
| 499 / 504 | Check client cancellation and both deadlines. |
| 500 | Check the server's native message, stage arrangement, model geometry and memory. |

## Validation

Run `python -m pytest serve/tests/test_spotlight.py` in the test environment for protocol
and span checks. On a CUDA host, run the Spotlight parity test from the native test build.
For a live smoke test, try the quick start at all four depths, follow it with a chat turn
and a Jev question, then repeat with a long list. Compare recall at a fixed retained token
budget on your own tool outputs. Record the pack, depth, KV mode and window count with timings.

## References

- [Stencil's attention-model design](https://stencil.so/blog/spotlight)
- [OMP client](https://github.com/can1357/oh-my-pi/blob/214b023/packages/coding-agent/src/spotlight/client.ts)
  and [settings](https://github.com/can1357/oh-my-pi/blob/214b023/packages/coding-agent/src/spotlight/settings.ts)
- [System One concepts](https://docs.typesafe.ai/concepts/system-one)
