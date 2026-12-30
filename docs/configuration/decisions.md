# Jev decisions

Ask the loaded Qwen4Exp model to choose among allowed answers. The engine scores tokens directly;
there is no generated response to parse. The model is your local pack, not a hosted Jev model.

| Send | Route | Read |
| --- | --- | --- |
| One state with named questions, optionally including images | `POST /v1/systemone` | `answers` keyed by question ID |
| One schema for one or more text inputs | `POST /v1/decision` or `POST /decision` | `results` in input order |
| Rank items using an attention probe | [`POST /v1/spotlight`](spotlight.md) | Scores in input order |

[Quick start](#quick-start) · [System One](decisions/system-one.md) · [Finite fields](#finite-fields) ·
[Settings](#runtime-and-settings) · [Limits and HTTP errors](#limits-and-http-errors) · [Status and controls](#status-and-controls)

## Quick start

[Build](../building.md) the engine from this checkout and start it with a Qwen3.8-Flash-Next or
Qwen4-35B-A3B pack. Substitute your pack path. Jev is off by default; `--jev 1` enables solo scoring.

```sh
bin/basalt serve model.basalt --jev 1
```

From a second terminal, ask for a yes probability. The examples use the default loopback address
without an API key. If you set one, add `Authorization: Bearer KEY` or `x-api-key: KEY`.

```sh
curl -sS http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":"I was billed twice.","questions":{"duplicate":{"type":"noul","instructions":"Does the message report a duplicate charge?"}}}'
```

Read `answers.duplicate.noul` as the probability of **yes**, not the probability of whichever answer won.
For example, `0.08` means a strong no. Use the [System One reference](decisions/system-one.md)
for Choice, Score, Noul and Box, or [finite fields](#finite-fields) for a batch of messages.

<details>
<summary>Enable Jev in a config file or select one model on a shared server</summary>

In an existing v2 config, add `"jev": 1` to `server` or to an individual `models` entry, not `engine`.
Here only `triage` accepts decisions:

```json
{
  "version": 2,
  "server": {"jev": 0},
  "models": [
    {"model": "qwen.basalt", "alias": "triage", "jev": 4},
    {"model": "other.basalt", "alias": "chat"}
  ]
}
```

Start with `bin/basalt serve --config basalt_config.json`. An entry overrides the server default;
`--jev 0` overrides the file for all models. Leave Jev disabled on other architectures.
Send `"model": "triage"` in the request. Omit `model` to use the first model. Check the selected
name with `GET /v1/models`.

The engine reads version 2 and 3 `.basalt` packs. [Migrate older packs](../../tools/migrations/README.md)
without changing the weights or quantization.

</details>

## Runtime and settings

`jev` is a decision lane limit from 0 to 8. It does not set the chat concurrency (`max-running`),
divide the context, or load a second model. Start at 1. Allow more lanes if several questions
or contexts share a long prefix; check the actual batch size in `timings.largest_batch`.

<details>
<summary>How Jev shares weights, memory and time with chat</summary>

| Setting or component | Interaction |
| --- | --- |
| One chat session | Set `"max-running": 1` in the model entry to admit one chat at a time. Jev adds no chat slots and never divides the context. |
| Multiple chat sessions | Existing chat parallelism remains. A decision wave waits for active chats, then leases the verifier exclusively. Native chat and decision work exclude each other at lease boundaries. |
| Weights | Uses the loaded `.basalt` pack and its tokenizer/template. Experts, dense tensors, PLE/n-gram table, MTP and vision weights keep their stored formats. |
| KV | Keeps the selected `kv` format, including `fp16`, and the existing context and memory policies. |
| Experts and prefill | Uses the shared expert placement, resident experts, auto-sizing and prefill policy. Solo/prefix and segmented decision windows advance the same adaptive-tier maintenance as chat batch windows, honoring the existing adaptive settings. |
| MTP | Keeps chat `spec` and the drafter. Decisions prepare target state only; the scorer releases its temporary checkpoints before chat resumes. Parked chat conversations keep their ordinary draft state. |
| Prompt cache | Shared prefixes use existing checkpoints, including recurrent state, indexer tails and PLE history. Their count remains bounded by `prompt-cache`; `0` works by recomputing prefixes. More checkpoints improve reuse at the existing RAM cost. |
| Conversation cache | Follows the existing RAM/disk policy; chat conversations can be parked or evicted as with other requests. Enabling Jev reserves no extra conversation pool. |
| Sampling and grammar | Chat settings remain unchanged. Decision rows use allowed-token probabilities, independently of chat temperature, top-k, penalties, relaxed drafting and output grammar. |
| Vision | With `vision` on, SystemOne accepts SDK image `assets` or the local `images` list. |
| Speech | With an embedded speech projector, reference [speech assets](../audio.md#speech-assets-for-jev-and-spotlight) in SystemOne state or decision contexts. |
| Dictation | Ask [per-turn questions](dictation.md#decisions-after-speech) on finalized microphone transcripts. |

Native `INFO` reports the supported lanes and row capacity. The solo path reserves no GPU KV
for branches. Additional lanes can advance independent suffixes through batch windows with up to
eight rows of target scratch, without changing chat speculation length.

Compatible rows fork from their longest shared prefix. Each suffix consumes its own token rows, advancing across
as many bounded windows as needed. Resident unrotated FP16 and INT8 KV support these waves. Other KV layouts and
layer-split stages use exact solo scoring. A wave that exceeds workspace is split into smaller waves,
down to solo scoring when necessary. Peer expert tiers remain available.
For two independent scoring replicas, use `--gpu-mode pool`. Qwen4's two-card
`--gpu-mode tensor` shares a single chat model and exposes neither decision nor Spotlight scoring.

Short waves share read-only GDN recurrence and copy only writable QSA KV/indexer state and PLE history. Continuing
waves also copy FP32 recurrence per lane, so each sequence can commit intermediate windows independently. For
the model's default geometry this recurrence is about 112 MiB per lane, in addition to prompt-sized KV/PLE.
The arena is allocated on demand against actual available memory and the server's native free-memory floor,
rather than a fixed arena ceiling. Allocations include a staging allowance and recheck free memory afterward.
Buffers and graphs are reused between decisions and released before chat work. Expert placement, chat KV
precision and context capacity remain unchanged; limited free memory can reduce effective decision width.

After 60 seconds without decision work, the native event loop releases Jev's branch buffers, graphs and prefix
checkpoints, reclaiming unused pooled checkpoint blocks too. Its excess elastic KV backing returns to the ordinary engine baseline; fixed session allocations
remain part of the loaded model. Chat work and model sleep release this temporary state immediately. Parked
conversations and other chat slots keep their caches. Cleanup waits on a deadline, with no Jev polling thread.

The host submits independent tree nodes together; greedy paths proceed in dependent waves. Requests already
queued at an engine boundary may share a sequence batch, with no collection timer or identical-request fan-out.
Short prefix reads and intermediate branch windows advance target state without computing discarded vocabulary
outputs. Final decisions still use the exact output head.
Each caller completes when its own rows finish, rather than waiting for unrelated groups. Cache-opt-out rows
establish their fresh prefix in a separate transaction.
Forced single-token edges need no target score. Prefix checkpoints remain
bounded by the existing host cache budget; the branch KV prefix is copied, rather than copy-on-write mapped.

</details>

These optional settings belong in `server`, not in the request body:

| Server setting | Default | Range | Meaning |
| --- | --- | --- | --- |
| `jev-max-pending` | `16` | `0..256` | Concurrent decisions beside one admitted caller; excess receives HTTP 429. |
| `jev-timeout` | `300` | `1..3600` seconds | Queue/scoring deadline. Cold load or wake uses the existing bounded engine lifecycle; an expired request stops when that operation returns. |
| `jev-max-nodes` | `8192` | `1..65536` | Total compiled divergent nodes across contexts and fields. |
| `jev-tree-max` | `128` | `1..255` | Largest domain evaluated exhaustively in automatic mode. |

Disconnects and deadlines remove queued callers; shared work stops when no unfinished caller still needs it.
Native continuing waves check `STOP` between windows and drain the reply. An engine that fails to stop within ten seconds
is ended so the next request starts a synchronized process.

## Finite fields

Send one `schema` and a list of `contexts`. Use this route for text-only batches and numeric grids.
For per-option probabilities use [System One Choice](decisions/system-one.md#choice) instead.

<details open>
<summary>Classify two messages in one call</summary>

```sh
curl -sS http://127.0.0.1:8080/v1/decision \
  -H 'Content-Type: application/json' \
  -d '{
    "instructions": "Classify each message.",
    "contexts": ["I was billed twice.", "Where is my parcel?"],
    "schema": {
      "urgent": {"type": "boolean", "description": "Needs immediate action?"},
      "topic": {"type": "enum", "description": "Main topic", "choices": ["billing", "shipping", "other"]}
    },
    "mode": "auto",
    "cache_prompt": true
  }'
```

`results[0].decision.topic` is the first label, `results[1].decision.urgent` the second boolean.
Each `fields` entry explains one selection. For example, a possible `results[0].fields.topic` is:

```json
{"value":"billing","probability":0.8,"scored_nodes":1,"tree":true}
```

`probability` belongs to the returned value. `scored_nodes` counts token positions where allowed
continuations diverged, not choices. A one-value field needs no scoring row.

</details>

### Field types

- `boolean`: `true` or `false`.
- `enum`/`choice`/`selection`: `choices`, 1..255 distinct strings. JSON Schema `enum` works too.
- `integer`: inclusive `minimum` and `maximum`, at most 255 values, signed 64-bit bounds.
- `number`: inclusive bounds and positive `step`, at most 255 grid points and nine decimal places. Both endpoints
  must lie on the grid and survive JSON number conversion exactly.

A JSON Schema object wrapper with `properties` is accepted. In that form number grids use `multipleOf`, aligned
to zero, instead of `step`. Only finite scalar fields are supported; nested objects, arbitrary strings and arrays
are rejected. Compact fields require `description`; wrapper fields may omit it. Limits: 32 fields, 256 contexts,
1 MiB combined context text and 1 MiB combined instructions/schema. Field names are 1..4096 UTF-8 bytes;
each choice is at most 4096 bytes.

<details>
<summary>Use a JSON Schema wrapper and a numeric grid</summary>

This `/v1/decision` body asks for an integer and a median on a five-point scale. All properties
are answered, even if `required` is omitted.

```json
{
  "contexts": ["Two of four parcels arrived."],
  "mode": "tree",
  "schema": {
    "type": "object",
    "properties": {
      "arrived": {"type": "integer", "minimum": 0, "maximum": 4},
      "fraction": {"type": "number", "minimum": 0, "maximum": 1, "multipleOf": 0.25, "x-aggregate": "median"}
    }
  }
}
```

Each field is scored separately. If the fraction must agree with the count, ask only for
`arrived` and compute the fraction in your application.

</details>

### Mode and caching

`tree` evaluates every divergent node and returns the normalized constrained distribution's winning value.
`greedy` walks the locally strongest allowed edge; its probability is the chosen path's probability, not an
exhaustive distribution. `auto` uses tree mode up to `tree_max` (request override), greedy above it. Numeric fields
can set `aggregate: "mean"` or `"median"` (`x-aggregate` in a wrapper); these require tree mode and select the nearest
grid value for a mean. Tree numeric fields include `interval_p10_p90`.

Probabilities are conditional on the allowed branches, not calibrated real-world confidence. Complete candidate
continuations are tokenized together to preserve BPE boundaries. Forced edges cost no scoring row. With
`cache_prompt: false`, the first score rebuilds its prefix; subsequent rows share that request's fresh prefix.
Oversized prompts receive HTTP 400 rather than truncation.

<details>
<summary>Read usage, execution and timings</summary>

- `usage.prompt_tokens` equals `cached_tokens + computed_tokens`. Prefix visits count as input
  work each time; `scored_rows` counts target rows. Per-context `usage` gives `context_tokens` and `scored_rows`.
- `execution` reports `requested_lanes`, `effective_lanes` (at least 1), `kv` and `dedicated_kv_bytes`
  (peak branch arena plus device staging including indexer/PLE, zero for solo).
- `timings.largest_batch` gives the largest wave, `scored_windows` the physical window count and
  `rounds` the host scheduling rounds. Callers are scored independently, so `deduplicated_rows` is zero.
- `native_scoring_ms` includes branch setup and copies. `total_ms` also includes admission,
  formatting and tokenization. `scoring_ms` is total time less `prefill_ms`, floored at zero;
  `per_decision_ms` divides total time by the number of contexts.

</details>

## Limits and HTTP errors

Responses are JSON with `Cache-Control: no-store`. The usual API key, Host and CORS rules apply.
Send one `Content-Encoding` at most: `identity`, `gzip`, `x-gzip`, `deflate` or `zstd` (8 MiB window limit).
The body must fit **both before and after** decompression: 4 MiB, or 32 MiB for `/v1/systemone` with
`TypeSafe-Danger-Zone-Images: true`. For speech, `X-Basalt-Audio-Assets: true` allows the base64
size of 25 MiB plus 64 KiB on either route. All requests obey `max-payload-mib`. These limits are separate from
[image and state limits](decisions/system-one.md#limits) and the model's token context.

<details>
<summary>What to do when a request fails</summary>

Read `error.message` before retrying. A decision queue refusal, for example, returns HTTP 429:

```json
{"error":{"type":"server_overloaded","message":"decision queue is full"}}
```

| HTTP | Check |
| --- | --- |
| 400 | Unknown fields, invalid grid, missing vision or image opt-in, bad compression, node budget or context overflow. Shorten or split the request; prompts are not truncated. |
| 401 / 403 | Check the API key, Host and browser origin. |
| 404 | Check the path, API port and selected model. The decision route is hidden when Jev is off for that model. |
| 409 | A model resource is busy. Wait for other work to finish. |
| 413 / 415 | Reduce body or image size; check content type and encoding. |
| 429 | The decision gate or router queue is full. Reduce concurrency and back off. |
| 499 | The caller cancelled. A disconnected client may see no response. |
| 500 | Engine failure. Inspect the server log before retrying. |
| 503 / 504 | Check startup, pause, loading and queue status; respect `Retry-After` when present. A Jev deadline returns 504. |

</details>

## Status and controls

`GET /health` shows whether the displayed model is loaded, loading or has image input enabled.
A healthy server alone does not establish that Jev is on. `GET /v1/status` shows server and model
state; use a small decision request to check scoring. With split ports, send decisions and
`/v1/status` to the API listener, administrative controls to the web listener.

<details>
<summary>Check readiness or pause new work</summary>

```sh
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/v1/models
curl -sS http://127.0.0.1:8080/v1/status
```

`POST /pause` with JSON `{}` stops new inference and load requests; admitted work can finish.
`POST /wake` with `{}` resumes admission. These affect the entire server. See
[server controls](../running.md) for unloading or sleeping a model. `POST /v1/cache/clear` clears
parked conversations, not a substitute for `cache_prompt: false` on an individual decision.

</details>

## SystemOne questions

See the [System One developer reference](decisions/system-one.md) for the wire format,
structured criteria, confidence calculations, image uploads and client examples.

## Design references

- [Codacus parallel-decision](https://github.com/thecodacus/llama.cpp/tree/parallel-decision): finite domains,
  complete-continuation tokenization, compressed tries and constrained target probabilities.
- [NInfer Jev](https://github.com/Neroued/ninfer/pull/387): SystemOne contracts and bounded shared-model admission.
- [Precision](../precision/jev-target-scores.md): the target head and stored weight formats.
