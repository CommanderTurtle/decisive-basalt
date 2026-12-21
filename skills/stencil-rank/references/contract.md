# /v1/spotlight wire contract

Reference for implementing or driving the endpoint. Measured against omp 19.8.4 by capture proxy;
live captures in `~/Documents/Sessions/omp/stencil-tests/source/api-contract.md`.

## Request

`POST <spotlight.url>`, headers `Authorization: Bearer <STENCIL_API_KEY>` (any non-empty value
passes a keyless local adapter), `Content-Type: application/json`, `User-Agent: omp/<ver>`,
`X-Stencil-Client: omp/<ver> (<os>)`, `Content-Encoding: zstd` when large, and `X-Session-ID` on
in-session calls (absent from `omp spot`).

```jsonc
{ "model": "whiskers-latest",
  "state": { "task": "...", "commands": ["..."], "said": "", "intent": "..." },
  "source": "read notes.md",
  "items": ["def f0():", "  x = compute(0)"],
  "questions": { "line": { "probe": "To get {intent}, the key line is: `" } },
  "thinking": "med" }
```

- Every field is always present. No `temperature`, `max_tokens`, `stream`, `criteria` or images.
- `state` shapes: `{}` (bare `omp spot`), `{task, intent}` (`omp spot --query`, `find`),
  `{task, commands[], said, intent}` (tool shaping).
- `items` are the non-blank lines exactly as the model sees them (gutter included).
- `{intent}` inside a probe is substituted; `{{intent}}` escapes the substitution.
- Request coding accepted: identity, `zstd`, `gzip`. Stacked or unknown → `415`; malformed → `400`;
  over 32 MiB encoded **or** decoded → `413`.
- `omp spot` reads at most the first 1 MiB of a source; `find` sizes its pool at 1,048,576 rendered
  tokens.

## Reply

```jsonc
{ "answers": { "line": { "scores": [0.01, 0.87] } }, "usage": { "input_tokens": 2116 } }
```

- One entry per question id the request carried; `scores` must be exactly `items.length` finite JSON
  numbers in item order. `null`, `"0.5"`, N±3 lengths and text-keyed maps are all rejected.
- Out-of-range values pass unclamped; unknown question ids in `answers` are ignored; a missing id or
  `{}` yields `Error: spotlight: question <id> did not score all N items`; non-JSON yields
  `Error: spotlight: reply is not JSON`.
- Optional reply members omp reads: `stencil-cost-usd` (the cost, not `usage`), `x-request-id`,
  `retry-after` / `retry-after-ms` / `x-ratelimit-reset(-ms)` (relayed by omp's auth gateway).
  Gzipped replies are accepted.
- Extra client-side output, not wire: `heat` (10-bucket ramp) and `scores` re-aligned to every line
  with `null` for blanks.

## Status semantics

| status | client behaviour |
| --- | --- |
| `2xx` | parse as a ranking; a `200` carrying `{"error": …}` is parsed as a ranking too |
| `403` | `Error: spotlight HTTP 403: <message>` and a denial row parks **that URL** for 21,600 s |
| `401`, `429`, `5xx` | error surfaced, no row written, retried on the next call; `Retry-After` is not honoured in-process |
| no credential | no request sent at all; `failureCauses: {"no_credential": N}` |

- The denial row lives in `<agent dir>/agent.db`, table `cache`, key `spotlight_access:<hash>`; the
  hash is per URL, so a second `spotlight.url` is unaffected by a parked first one.
- `GET /v1/spotlight` is an access probe (Cloud answers `204`); a custom server may skip it and omp
  will still call `POST`.
- `/v1/models` does not list ranking models, so capability cannot be probed there.

## Probes shipped in omp (observed on the wire)

- `line` + `The most important line in this output is: ` (no intent)
- `line` + `To get {intent}, the key line is: `
- `files` + `The source file that implements this is ` (find)
- compaction + `To handle the user's followup ({intent}), the most needed earlier context is: `

## Session journal

`omp://settings.md:1340` is the authority for the record shape. `spotlight:shape` rows carry
`{toolCallId, tool, steps, inChars, outChars, inTokens, outTokens, plainChars, plainTokens, ms,
spotlight:{calls, failures, failureCauses?, ms, tokens, costUsd}, stats, holdout?, scoreFree?, error?}`.

- Outer `ms` = the whole shaping step (includes the round trip when a call succeeded);
  `spotlight.ms` = the time of the calls, and it is **0 when every attempt failed**.
- `failureCauses` appears only on failures: `no_credential`, `timeout`, `transport`, `rate_limited`,
  `bad_reply`, `http_<status>`. A rejection can journal in single-digit ms.
- `inTokens` / `outTokens` / `plainTokens` are per-record sizes (read / delivered / plain), not
  counters; `savedTokens = plainTokens − outTokens`. `costUsd` is 0 unless the adapter sends
  `stencil-cost-usd`.
- `spotlight:find` rows carry `ranker`: `spotlight`, or `judge` when Spotlight failed and the judge
  ranked instead.

## Probing a new adapter

```sh
python3 ~/Documents/Sessions/omp/stencil-tests/scripts/spotcap.py          # mock server on :8077
python3 ~/Documents/Sessions/omp/stencil-tests/scripts/spotmatrix.py       # 16-case validation matrix
omp spot 'git ls-files' --query 'find the entrypoint' --json                # single isolated ranking
```
Point `STENCIL_SPOTLIGHT_URL` at the mock, or `spotlight.url` at the adapter under test with any
non-empty `STENCIL_API_KEY`. Clear the denial row between negative tests.
