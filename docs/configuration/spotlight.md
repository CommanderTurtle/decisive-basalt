# Spotlight • experimental attention ranking

Give the server an ordered list of items and a question phrased as the start of an answer.
Read one score per item. Typical items are lines from a tool, paths in a repository, or
blocks from earlier turns. Your client chooses the token budget and which items to keep.
An audio-capable model also accepts a spoken intent or item. To search within a recording,
[rank its timed segments](../audio.md#speech-assets-for-jev-and-spotlight) and keep their indices.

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

## FAQ

#### `/v1/spotlight` + omp + local Basalt — FAQ

> 2026-12-20. Against `http://localhost:8000/v1/spotlight` (Basalt `--jev 2 --batch 2 --vision`,
> `Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE`) driven by omp 19.8.4. **measured** = run on this box; **docs** =
> documentation; **inference** = reasoned, not run. Desktop/env steps are written for an
> Omarchy/Hyprland systemd-user session; on another desktop substitute your session's environment
> mechanism.

<details><summary>Q. What should I change, and what prompt do I hand back once it's all on?</summary>

| Where | Change | Why |
| --- | --- | --- |
| Desktop session env, not only bashrc | get `STENCIL_API_KEY` into the environment GUI-launched omp inherits, and above bashrc's interactive guard | terminal omp ranked, launcher omp was silent with `no_credential` |
| `tools.intentTracing` | on (already set here) | without it `state.intent` is `""`, so `{intent}` never substitutes and only the generic probe is sent |
| `spotlight.timeoutMs` | 12000 (set here; see the timeout question for the arithmetic) | the default 5000 was below even a default 64k-token compaction at `thinking: high` under load |
| `spotlight.model` | the real served id, not `whiskers-*` (set here) | `whiskers-1.0.0` measured 9.55 s (different pack load), `parallel-2`/`jev-2` → 404 |
| `spotlight.thinking` | `high` → `med`, **conditional** — decide after timing compaction | AUC 0.593 vs 0.606 is noise; depth only matters under lane contention or a huge compaction |
| Coins (`holdout` 0.05, `scoreFree` 0.15) | 0/0 while tuning, restore 0.05/0.15 to keep the free counterfactual | free either way — the adapter answers `stencil-cost-usd: 0` and every journal row recorded `costUsd: 0` |

**Considered and dropped** — `--jev-max-pending` / `--jev-timeout` (defaults 16 and 300 s are already
right), warm-up ranking (the 9.55 s was a *different* pack, `whiskers-1.0.0`; the first `whiskers-latest`
call on a live engine was 1.48 s — moot with a single model id), and fixing the 404 message text, which
is cosmetic.

**Barrier confirmation.** Native vanilla spotlight never hits a barrier: 1–2 questions per request, one
request per need, serialized inside each tool call; ~2 ranked calls per short session, 7 in a long one,
one 847-candidate `find`, one `omp spot`. Measured 8-wide → all 200, no shed (it queues); `400` only for
malformed or empty-body requests omp never sends; `404` only from a wrong model id. So there is no
unserialized-burst bug to fix in the adapter. The two real limits are client-side budgets (cold start,
compaction size) and **lane fairness** — a ~40k-token scoring prefill sharing 2 lanes with generation did
starve judge batches (14/86 and 23/41 instant 429s). That last one is the only engine change worth
coding; keep overflow at `429` + `Retry-After`, never `403` (parks 21,600 s).

The verification prompt to hand back once everything above is set:

```
Context: I have a local Basalt /v1/spotlight adapter measured against omp 19.8.4 — contract
conformance, latency/scale, quality vs BM25 with paired per-case stats (d +0.037, CI [-0.12,+0.17],
Wilcoxon p=0.74; BM25 ahead on all 6 lexical cases, the readout ahead on both non-lexical ones), the
no_credential trap, the dead-port ranker=judge control, and the 403/21,600s parking rule. Since then I
changed exactly:
  - STENCIL_API_KEY now in the desktop-session environment (systemctl --user import-environment plus
    the export above bashrc's interactive guard); this omp was restarted after that, so
    launcher-started sessions rank too.
  - config.yml: spotlight.model = Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE (the real served id, no whiskers
    alias), spotlight.timeoutMs = 12000, experiment.enabled true, tools ["*"], coins zeroed for this
    measurement run.
  - tools.intentTracing: true explicitly, so RPC/print sessions get the i field too.
  - spotlight.thinking left at high on purpose: I want the data that decides it.
  - Adapter unchanged (2 lanes, jev 2 lanes, 16 pending, 300 s timeout), so any contention you see is real.
Task: verify from the omp client, not raw HTTP, and produce one decision-grade report.
 1. Journal proof: zero no_credential and zero fallback rows across sessions; report real spotlight_ms,
    spotlight tokens, and in/out token cuts per tool from spotlight:shape, plus spotlight:find fields.
 2. Exercise every native path from the client at least once — shaping for read/bash/grep/glob, find over
    a large tree, omp spot with and without --query, /compact spotlight in a genuinely long session, and
    the 403-denial path (temporarily answer 403, confirm the 21,600 s park and how to clear it) — each
    with journal numbers.
 3. Compaction is the one unmeasured shape: report request size, window count, wall time at high vs med,
    whether it fits 12000 ms, which deadline actually governs it (timeoutMs is documented for tool
    calls), and what compaction.spotlightTargetTokens: 64000 costs.
 4. Prove intentTracing reached the wire: capture a request body and show state.intent plus the expanded
    probe with {intent} substituted, and say whether ranking changed vs the generic probe.
 5. Contention, since the adapter is unchanged: judge batches + chat alongside spotlight rankings at
    task.maxConcurrency 4; report 429 counts, p50/p95 per lane, and whether scoring starves generation.
 6. Held-out quality: I will hand-label ~20 tool outputs; score readout at each thinking depth, BM25, and
    the rank blend without tuning on that set; give paired per-case differences with bootstrap CI and
    exact sign/Wilcoxon tests, and state explicitly whether the lexical-vs-non-lexical split replicated.
    Also re-score one corpus with the generic no-intent probe and BM25 queried with the generic probe,
    which is what RPC sessions actually get.
 7. Finish with: which settings to keep (state thinking and timeoutMs as a data-backed decision, not a
    preference), and the single adapter change the evidence now supports — or "none", if contention and
    compaction both come back clean.
```

---

</details>

<details><summary>Q. What does omp natively do with the endpoint, and what gates it?</summary>

| Path | What Spotlight does | Setting / trigger |
| --- | --- | --- |
| Tool-output shaping | Ranks the lines of a tool result, then keeps the high-rank runs; `read`/`bash`/`eval` shape their own results (TUI still shows full output), while `grep`/`find`/`glob`/`edit`/`wait`/`task`/`web_search`/MCP/extension tools are shaped as command output after the artifact spill — JSON dumps compacted, already-seen lines collapsed, outlines keep the bodies the conversation named, docs keep the sections it named, windows keep head+tail | `spotlight.experiment.tools` (`["*"]` default); spill at `tools.artifactSpillThreshold` 50 KB; `spotlight.timeoutMs` per ranking, past which it falls back to no-score rules |
| `find` ranking | Scores candidate paths, then reads the top ones (the `read:` list is the visible effect) | same `tools` gate; on failure hands off to the judge (dead-port run: `ranker: judge`) |
| `spotlight` compaction | `/compact spotlight` ranks earlier context blocks against your next message — probe `To handle the user's followup ({intent}), the most needed earlier context is:` | compaction style choice, not a spotlight key; sized by `compaction.spotlightTargetTokens` |
| `omp spot` | Whole-file heat ranking, `--query` for goal-relative, `--name` to pin the source label | always on; needs the credential |
| Intent field | The `i` label on each tool call becomes `state.intent`, substituted into `{intent}` in the probe — why probes exist in two variants | `tools.intentTracing`; on only in the interactive TUI and its subagents unless set explicitly, off in print/RPC/ACP/SDK |
| Cost/experiment design | `holdout` 0.05 gives the model the plain result as a counterfactual, `scoreFree` 0.15 shapes without calling the model, both journaled; `thinking` picks layers 12/20/28/36 | `spotlight.experiment.{holdout,scoreFree,enabled,tools}` + `PI_SPOTLIGHT_*` |

What it actually did here: shaping fired on `todo`/`bash`/`read`/`grep`/`find`/`glob` results in real
sessions (22-25 shaped results per run, 28-33% of tool tokens dropped, one read 24,917 chars → 2,776),
`find` ranked 847 candidates and chose which 12 to read, and the journal recorded 7 ranking attempts that
died on `no_credential` while shaping still cut 11,499 tokens with rules alone — the blog's floor:
unranked head+tail keeps working when the model doesn't answer.

---

</details>

<details><summary>Q. Which settings are actually set, and where do I set them?</summary>

| Key | Live value | Where it lives | Set by |
| --- | --- | --- | --- |
| `spotlight.url` | `http://localhost:8000/v1/spotlight` | `config.yml` only | config yml above |
| `spotlight.model` | `Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE` | `config.yml` (via `omp config set`) | config yml above |
| `spotlight.thinking` | `high` | `config.yml` | prior agent |
| `spotlight.timeoutMs` | `12000` | `config.yml` | `omp config set` |
| `spotlight.experiment.enabled` | `true` | `config.yml` | prior agent |
| `spotlight.experiment.tools` | `["*"]` | `config.yml` | prior agent |
| `spotlight.experiment.holdout` | `0.05` (default) | unset | omp default |
| `spotlight.experiment.scoreFree` | `0.15` (default) | unset | omp default |
| `compaction.spotlightTargetTokens` | `64000` (default) | unset, visible in `/settings` | omp default |
| Compaction order | `Server → Snapcompact → Handoff → Spotlight → Shake → Smolscan → Soft`; idle `Spotlight → Shake` | defaults | omp default |
| `tools.intentTracing` | `true` | `config.yml` | `omp config set` |
| `STENCIL_API_KEY` | `local-adapter` | `~/.bashrc` + systemd user env | pre-existing, then fixed |
| judge role | `systemone-local/Qwen3.8-…`, `input: [text, image]`, cost 0 | `models.yml` | prior agent |

One source for the URL: env beats settings, so a duplicate would silently fork terminal and GUI behavior.
`config.yml` is the layer that covers GUI launches, so that's the one to keep.

Not a `models.yml` change: the spotlight client never consults the catalog, it posts `spotlight.model`
from settings (`omp://settings.md:1317`), and there is no `PI_SPOTLIGHT_MODEL`. The `systemone-local`
precedent doesn't transfer — that provider *is* resolved through models.yml, which is why its `apiKey`
works for the judge while `modelOverrides.<id>.requestModelId` is ignored. The only `stencil` linkage is
the credential, which is why `omp token stencil` was empty while a `vllm|api_key` row existed.

File: `~/.omp/agent/config.yml` — canonical write target (an existing `config.yaml` is edited in place),
written by `/settings`, `omp config set`, `omp config reset`; moves with `--profile` /
`PI_CODING_AGENT_DIR`. Legacy `<agent dir>/settings.json` and DB settings migrate in at startup; project
layers are `<cwd>/.omp/settings.json` then `<cwd>/.omp/config.yml`. The panel exposes only two spotlight
knobs (searching "spotlight" matches 5 rows: target tokens, the two compaction orders, experiment, model);
`url`/`thinking`/`timeoutMs`/coins have no rows. And "set its model ID in spotlight.model" is not a lock —
that bottom line is the focused setting's **description**; `>` marks the selected row and the footer says
`← to change`, so Left arrow edits it. If Left arrow gives a fixed picker (the panel may enumerate Cloud
aliases), use `omp config set`.

---

</details>

<details><summary>Q. Is `spotlight.model` changeable through `/settings` at all, or only the file?</summary>

Through the panel, given the experiment is enabled. `omp://settings.md:1301` states that while
`spotlight.experiment.enabled` is off the panel "leaves Spotlight out of the compaction method orders (a
configured entry is kept, just not shown) and **hides `spotlight.model` and
`compaction.spotlightTargetTokens`**." With `enabled: true` both rows appear, which is exactly the
screenshot showing 5 matches. Same thing without the TUI: `omp config set` / `omp config get` read and
write the same file.

---

</details>

<details><summary>Q. Was it already enabled, and is it live in new shells?</summary>

The settings were already in `~/.omp/agent/config.yml` (url, model, `thinking`, `timeoutMs`,
`experiment.enabled`, `tools: ["*"]`); the defaults are confirmed live from the `spotlight:session`
journal row, which carried `holdout: 0.05, scoreFree: 0.15, tools: ["*"], thinking: high, urlHost:
localhost:8000`. Exercised since: scored shaping, rules-only shaping, holdout forced off, per-tool gating
(`PI_SPOTLIGHT_TOOLS=find`), dead-port fallback, `omp spot --query/--json`, and all four `thinking` depths
— depths via direct HTTP only, since the client only ever sent `high`. The 5% holdout coin never landed in
any measured run, and `/compact spotlight` was never exercised.

New shells: `config.yml` and `agent.db` are read at startup, so any omp started later picks the endpoint
up — no restart of a running process needed for that. The credential was the condition, and it needed two
fixes, not one: the export was below bashrc's `[[ $- != *i* ]] && return` (line 175 vs 13), so
`bash -lc`/ssh/hooks never saw it; and a desktop-launched omp reads the systemd user environment, not
bashrc, which had no such variable. Both are handled above. `omarchy restart shell` restarts the shell
layer, which does not populate the systemd user environment — `systemctl --user import-environment` or
`~/.config/environment.d/` does.

---

</details>

<details><summary>Q. Does intent tracing matter for my RPC agents?</summary>

Yes, and by default it is off there. `omp://settings.md:753`: with the key **unset** it is "on only in the
interactive TUI (terminal or Tern) and its subagents, and off in print, RPC, ACP, and SDK sessions; an
explicitly configured value applies" everywhere. So RPC agents send the generic
`The most important line in this output is:` probe rather than the `{intent}`-substituted one — observed
twice, with `state.intent: ""`, so it isn't theoretical.

Set it explicitly to close the gap (`omp config set tools.intentTracing true`, or `PI_INTENT_TRACING=1` in
the RPC launcher), accepting that every tool schema grows a required `i` argument, which a strict
argument-validating client may reject, plus a few tokens per call.

Measurement consequence worth knowing: the quality bench below ranked with an intent-substituted probe and
built BM25's query from that same intent. In RPC neither is available — the readout loses little (probe
wording moved AUC 0.569/0.535/0.543) while BM25 loses its query terms almost entirely. So BM25's +0.153 on
the lexical cases was earned with intent in hand, and the RPC regime should narrow or reverse that edge.
**Inference**, not measured: the missing test is the same corpus scored with the generic probe and BM25
queried with it.

---

</details>

<details><summary>Q. Should I reorder compaction methods? Idle is already `Spotlight → Shake`.</summary>

Leave it. Idle = `Spotlight → Shake` puts ranking where nobody waits — a 64k-token multi-window ranking is
the one shape flagged as slow, and idle compaction is exactly where that cost is harmless. It's also the
graceful case: with a missing credential or endpoint "`spotlight` compaction is skipped for the next
configured method", so `Shake` picks it up unattended.

The interactive order is `Server → Snapcompact → Handoff → Spotlight → …`, i.e. spotlight is fourth in an
ordered chain, so an earlier method almost always takes the compaction event first. Not a bug, but "enabled"
≠ "used", which is why verification asks for an explicit `/compact spotlight`. And note spotlight
compaction is a **selection** method — the probe scores earlier context blocks and keeps them verbatim, no
summarizer generation — so it cannot compress as hard as a paraphrasing method: putting it first trades
compression ratio for zero generation cost, zero paraphrase loss, and a latency spike.

| If you want | Change |
| --- | --- |
| current behavior, spotlight as a free-time upgrade | nothing — idle already leads with it |
| to actually exercise it interactively | `/compact spotlight` per session, or temporarily move it to position 1 |
| it as the default interactive path | promote above `Handoff` at least, and raise `timeoutMs` (12000 is set) plus consider `thinking: med`, since now a human waits on it |

Caveat: no compaction journal row exists in any measured run, so there is no latency number for that path
at all, and the journal may not carry one — every reordering argument is a guess about cost until the timed
run happens.

---

</details>

<details><summary>Q. What traffic does omp really send — am I limited, or does the shape fit?</summary>

The nonce was not a limitation — a benchmark artifact. The adapter replays identical `state`+`questions`
from a warm cache in ~0 s (1.48 s cold → 0.05–0.11 s repeated); without a `state.nonce` a latency table is
a cache-latency table. It costs ~5 tokens and forces a real prefill.

| Path | Real request shape | Measured cost |
| --- | --- | --- |
| Shaping | 1 request per tool result needing a score, ~2.2k spotlight input tokens each (2 calls = 4,485 tokens in one session); items are a few hundred lines | 415 ms (bash, 1,787 tok), 995 ms (read, 2,169 tok) at `high` |
| Rate | ~2 ranked calls per short session, 7 in a long one; coins shave it; most results need no score (22 shaped, 2 ranked) | — |
| Concurrency | one ranking per tool call, sequential inside a call; only `task.maxConcurrency: 4` subagents stack them → ~2–4 in flight worst case | 2-wide wall 0.87 s, 4-wide 1.75 s |
| `find` | 847 candidates (1,797 in an earlier capture, 21 KB zstd) in one request → multi-window, ~8k tokens per window | ~0.5–0.8 s per window |
| `omp spot` | 257 lines, whole file | 0.66 s at `high` |
| Compaction | never sent in these runs; the one shape that can be one huge request (many windows serialized in a single call) | unmeasured; 36,720 tok = 5 windows at 2.47 s `low` / 4.08 s `max` |

Adapter ceilings omp never reaches: 32 questions/request (it sends 1–2), 1,048,576 rendered
tokens/question, 32 MiB body, 2,097,152 scores; `omp spot` self-caps at 1 MiB. The only genuine contention
is spotlight sharing the engine with judge and chat — already recorded: 4-wide judge batches drew 14/86 and
23/41 instant 429s while an 1,849-item Spotlight ranking held the engine. Two refinements: 847 candidates
*is* multi-window (`parallel` gives context per slot); a 6,000-line read is **not** 15 requests — window
splitting is internal to one request — but compaction sized by `spotlightTargetTokens` can be the one big
post.

---

</details>

<details><summary>Q. Do I raise `--jev-max-pending` (0–256) for concurrency?</summary>

Nothing to raise *to* — pending is a waiting-room cap, not lanes. 2 lanes (`parallel: 2`); `16` means 2 in
flight + 14 queued, the 17th gets an instant `429`. 256 adds no throughput, it converts "back off now" into
"waited 20 s then answered late." Defaults are already generous: `jev-max-pending` **16**, `jev-timeout`
**300 s** — the "~16 slots" instinct was the real number — and cancellation on disconnect is documented,
which is why 8-wide returned all 200s (8 < 2 lanes + 16 pending). Nothing native approaches 16 concurrent
scoring requests; four subagents at 4 is 8. The caps are shared with `/v1/systemone` and `/v1/decision`, so
the only pressure is judge batches, whose recorded ceiling is `429 server_overloaded` at 23-wide on 2 lanes.
Leave it at 16; if raised, 24–32. Touch `jev-timeout` only to stop a monster compaction from grinding the
GPU for 300 s after omp gave up (~20–30 s).

---

</details>

<details><summary>Q. Do 429/400/404 ever block native spotlight?</summary>

**Vanilla native spotlight does not hit a barrier.** omp sends one request per need, 1–2 questions, one at
a time inside a tool call; ~2 ranked calls per short session, 7 in a long one, plus one 847-candidate
`find`. Measured 8-wide all-200 with no shed — it queues — and `400` only on malformed/empty-items bodies,
which omp never sends. The "requests aren't serialized past the limit" fix isn't needed; they're already
serialized at the source. Three real barriers, one in the adapter: cold-start vs the timeout budget
(client, raise `timeoutMs`); compaction as one giant request (client budget + `--jev-timeout`, bounded by
`spotlightTargetTokens`); **lane fairness**, worth coding — a ~40k-token scoring prefill shares 2 lanes with
generation and starved judge batches, so add a priority/fair split and keep pending overflow at `429` +
`Retry-After`, **never `403`** (403 parks the endpoint 21,600 s in `agent.db`).

---

</details>

<details><summary>Q. What is a sane `timeoutMs`, hypothetically for a 240k-token compaction?</summary>

Extrapolation from measured anchors — **inference**, since compaction was never timed. Scoring is
prefill-only: 36,720 tokens in 2.47 s at `med` = **~14.9k tok/s** (against 6.6k tok/s for chat prefill —
no sampling, no speculative work). Windows are capped at `min(8192, ctx-9)` tokens, so a big post is many
serialized windows.

| What actually gets scored | windows | `low` | `med` | `high` | `max` |
| --- | --- | --- | --- | --- | --- |
| shaping, 250 lines (2.1k tok) | 1 | 0.19 s | 0.24 s | 0.33 s | 0.43 s |
| `find`, 847 paths | ~2 | 0.3 s | 0.5 s | 0.7 s | 0.9 s |
| **compaction at `spotlightTargetTokens: 64000`** | ~8 | 4.1 s | **4.3 s** | **5.7 s** | 7.0 s |
| 240k tokens of context blocks | ~29 | 15 s | 16 s | 21 s | 27 s |

Two multipliers: **lane contention** (~2–2.7× — 600-item requests went from 0.24 s standalone to 0.66 s
median at 2-wide with judge/chat in flight), and the first call after a server restart (pack load; 9.55 s
seen for a cold pack). So a realistic 64k compaction is `med` ≈ 9 s, `high` ≈ 11–12 s, `max` ≈ 14 s under
load; a 240k one is ~30 s at `med`, ~43 s at `high`.

**The number: 12000**, which covers the default 64k compaction at `thinking: high` with a loaded engine.
Taking the `med` drop instead would let it be 10000. Do **not** chase 240k with the timeout — 43 s is a
stall worth truncating; keep the budget at 64k and let the timeout truncate gracefully. Biasing high is
cheap here: overflow queues rather than 429-ing, the server's own deadline is 300 s, and a timeout costs
only *ranking*, never correctness — shaping and compaction both fall back to rules that need no score. So
12000 being too big costs patience; 5000 being too small costs silent unranked compaction, which is worse.
Caveat: 12000 only helps if that budget governs compaction at all — unverified, since docs describe
`timeoutMs` as "one ranking inside a tool call".

---

</details>

<details><summary>Q. Thinking depth and the coins — what do they cost, and is any of it about money?</summary>

| | `med` | `high` | `max` |
| --- | --- | --- | --- |
| loose AUC, 9 cases | 0.593 | 0.599 | 0.606 |
| 250 items | 0.24 s | 0.33 s | 0.43 s |
| 2,000 items | 1.46 s | 1.98 s | 2.48 s |
| 4,000 items | 2.47 s | 3.28 s | 4.08 s |
| layers / heads | 20 (every 4th) | 28 | 36 |

Quality is noise across depths — +0.013 AUC `med`→`max`, where the label *rubric* moved the answer more
than that and the paired CI was ±0.15. It matters only where lanes are shared with judge/chat and at
`spotlightTargetTokens: 64000` (~8 serialized windows in one call, where `high` is ~33% more prefill than
`med`). Honest caveat: for ordinary shaping `high` costs ~0.1 s and never threatened the 5 s budget either,
so keeping it is defensible — run the compaction test and let wall time decide.

Coins are Stencil's billing-rollout instruments: `holdout: 0.05` serves the plain result as a counterfactual,
`scoreFree: 0.15` shapes without the model, both to prove ranking earns a hosted price. Locally it's free —
the adapter answers `stencil-cost-usd: 0` and every journal row recorded `costUsd: 0`, so omp reads $0. Set
both to `0` daily; `scoreFree: 1` is how the rules-only arm was produced.

---

</details>

<details><summary>Q. Why 404 on `parallel-2`, and is warm-up worth coding?</summary>

`parallel-2`/`jev-2` 404'd with `select a model with --jev enabled` **even with `--jev 2` on** — the message
is wrong for that case; those are decisions ids. Valid spotlight ids: `whiskers-latest`, `whiskers-1.0.0`,
`basalt-spotlight`, the `GET /v1/models` id, or the pack filename — hence
`spotlight.model: Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE` is legitimate and drops the alias fiction. Warm-up was an
overstatement: the 9.55 s was `whiskers-1.0.0`, a *different pack* loaded mid-session; first
`whiskers-latest` on a running engine was 1.48 s. Keep one id and skip it; if wanted, a ready-hook in
`serve.server` POSTing a 3-item fixture to its own `/v1/spotlight`.

And the 32-question `400` noted in `models.yml` is `/v1/systemone`, not spotlight (`find` batching 46/64
noul passages; `judgmentQuestionsMax` changed nothing in 19.8.4) — mostly moot now, since with the
credential `find` ranks via spotlight, one question, 847 candidates; the cap only bites when the judge takes
over, where evidence is mixed (dead-port run completed at 100 candidates with `judgeRequests` journaled;
another session's prose said `401`). Five-minute check: dead port + ~1,800-file `find`, then grep
`spotlight:find` for `judgeRequests` and failure causes.

---

</details>

<details><summary>Q. What is it worth in ranking quality?</summary>

13 captures / 548 lines judged per line by this box's judge (`bool`); 9 cases kept (positives 5–60%).
Dropped: `du` 21/27, `git show` 35/38, `read-sophon` 9/14 (over-positive), `grep-serve` 25/27
(near-degenerate), `dmesg` + two short greps (empty). Same weights as the readout → **relative orderings**,
not blog-comparable AUC.

| labels | BM25 on intent | attention `max` | head+tail |
| --- | --- | --- | --- |
| loose, 9 cases | **0.681** | 0.649 | 0.560 |
| loose, minus single-needle `git-log` | **0.642** | 0.605 | 0.506 |
| tight ("the line the answer would cite"), 8 cases | 0.612 | **0.686** | – |
| tight, minus `git-log` | 0.556 | **0.641** | – |

Paired differences settle it: over the 8 non-tied loose cases `d = AUC(BM25) − AUC(attention max)` =
**+0.037**, 95% paired bootstrap CI [−0.12, +0.17], sign test p = 0.289, exact Wilcoxon T+ 21 / T− 15,
p = 0.742 (BM25 ahead 6, attention 2); tight labels 3-3-2, d −0.074, CI [−0.24, +0.08]. No overall lead is
distinguishable, but the split by case type is stark:

```
lexical text lines (6/6 cases)   BM25      +0.07 .. +0.23    mean +0.153
non-lexical ranking (2/2 cases)  attention -0.27 paths, -0.35 memory-sort   mean -0.312
```

Post-hoc on 6+2 cases → the hypothesis to test, not a law; mechanistically expected (nothing lexical to grab
for "which path/process"; nothing query-term-bound when the answer is prose deep in a file). Stable under
both rubrics: **rank-1 is a structural line, not the answer** (`## Readout`, `#include "spotlight.hpp"`, `}`,
`serve/api/__init__.py`, judge P ≤ 0.07); length prior explains part only (Spearman −0.22; equal-length
padding lifts AUC +0.03 to +0.10 while rank-1 stays structural). Probe wording is not a lever (0.569 with
omp's trailing backtick / 0.535 plain / 0.543 quoted-intent). A rank blend hit 0.692–0.727 but λ was swept
on the same cases and it won on 3 — a hypothesis needing held-out labels. Consequence: use it now for
`find`/path and quantity ranking; on line shaping it's roughly BM25-equivalent, not worse — no reason to
gate it off, no evidence a blend beats either.

---

</details>

<details><summary>Q. Contract notes to keep</summary>

- omp **sends nothing** without a Stencil credential, even against localhost: symptom `failureCauses:
  {"no_credential": N}`, `spotlight_ms: 0`, while shaping still cuts tokens. Any non-empty
  `STENCIL_API_KEY` works; env is read at exec, so **restart omp**.
- Reply `{"answers":{<qid>:{"scores":[N numbers]}},"usage":{"input_tokens":N}}`; qids are caller-chosen
  (`line`, `files`) — answer every id with exactly `items.length` finite numbers. A `200` carrying
  `{"error":…}` is parsed as a ranking, so use real status codes. `403` parks the endpoint 21,600 s in
  `agent.db` → `cache` → `spotlight_access:<endpoint>`; `401`/`429`/`500` write no row.
- `spotlight:find`'s `ranker` **is** proof of path: dead port → `ranker: judge` +
  `judgeRequests`/`judgeRequestsSaved`/`judgeCostUsd`/`elapsedMs`, and shaping `failureCauses:
  {"transport": 1}` — so `ranker: spotlight` means it scored.
- Scale (nonce-busted): 50 → 0.12–0.22 s, 250 → 0.24–0.43 s, 1,000 → 0.79–1.38 s, 2,000 → 1.46–2.48 s,
  4,000 items / 36,720 tok → 2.47–4.08 s with exactly N scores across windows; 8 concurrent 600-item → all
  200, wall 3.5 s, no `429`; 32 questions fine, 33 → `400 send 1 to 32 questions`; zstd + gzip accepted.
- `/v1/models` here has **no** `basalt.slots` (rows are `id`, `object`, `status`, `meta.n_ctx`,
  `architecture`) — read lanes from `basalt-config.json` (`parallel: 2`, `jev: 2`) or `/proc/<pid>/cmdline`
  for `pgrep -f 'basalt --serve'`.

---

</details>

<details><summary>Q. Still unmeasured</summary>

1. `/compact spotlight` end-to-end — wall time, window count, whether it fits the budget at `high`, and
   which client deadline applies (not verifiable: `timeoutMs` is documented for tool calls).
2. Whether the client sends `thinking: low`/`high` for compaction (only `med`/`max` over HTTP, `high` from
   the client).
3. `tools.intentTracing` on — does `{intent}` substitution change ranking in practice, and what does the
   no-intent (RPC) regime do to the BM25 comparison.
4. Hand-labelled corpus (~20 outputs) — the only independent anchor where judge and readout share weights;
   required before the blend or either lead is more than a hypothesis.
5. `whiskers-1.0.0`'s 9.55 s cold pack load (single sample), and the new served-id `spotlight.model` on the
   wire (set, not yet confirmed by a successful `omp spot`).

</details>
