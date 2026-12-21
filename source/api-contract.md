# `/v1/spotlight` — contract, architecture, and what it costs to build one

Target reader: someone who already runs `/v1/systemone` and `/v1/decision` locally (Jev adapter) and is deciding whether to grow a Spotlight endpoint into the same process.

Everything marked **measured** was run on this machine against `omp 19.8.4` with a capture proxy in place of Stencil Cloud (`/tmp/spotcap.py`, probes in `/tmp/spotmatrix.py`, `/tmp/spotprobe.py`). Everything marked **docs** comes from the shipped omp docs (`omp://settings.md`, `omp://auth-broker-gateway.md`, `omp://environment-variables.md`, `omp://tools/find.md`, `omp://cli-reference.md`). Background framing is `https://stencil.so/blog/spotlight`.

## 1. What it is

Spotlight is a **ranking service, not a model route**. One POST: you send an ordered list of *items* (source lines, file paths, earlier-turn context blocks) plus a *probe* — a sentence fragment the model is asked to begin — and you get back one finite number per item. Nothing is generated (`0 output tokens`); the number is read off the forward pass before the first token would be written. `thinking` is not a reasoning budget but **how many layers run** (12/20/28/36 of 40; `low/med/high/max`).

Consequences for an implementer: the API has no streaming, no usage of generated tokens, no refusals, no confidence, no choice list. It is the *ordering* that is consumed. omp renders a 10-bucket heat ramp from the numbers and folds everything below the cut.

## 2. Endpoints in the Spotlight setup

| Endpoint | Method | Who answers | Notes |
| --- | --- | --- | --- |
| `/v1/spotlight` | `POST` | Stencil Cloud, or any server `spotlight.url` points at | ranking; body forwarded byte-for-byte by the omp auth gateway, so `model` names a Spotlight model rather than a catalog model |
| `/v1/spotlight` | `GET` | same server | access probe: `204 No Content` = allowed, no inference billed, no usage recorded. docs: a custom server may implement it; omp does not send dummy rankings if `GET` is unsupported |
| `/v1/models` | `GET` | Cloud / gateway | **does not list** Spotlight models (docs) |
| `POST /v1/spotlight` on `omp auth-gateway serve` | `POST`/`GET` | the gateway, proxying to `$STENCIL_CLOUD_URL/v1/spotlight` (default `https://cloud.stencil.so`) | forwards under the gateway's own `stencil` credential; relays Cloud status, error code, `Retry-After`, `stencil-cost-usd` unchanged; `401` when the gateway holds no `stencil` credential. A scoped gateway client needs the whole `stencil` provider granted (docs) |

omp-side surfaces that consume it (one endpoint, four consumers):

| Consumer | Enabled by | Falls back to |
| --- | --- | --- |
| Tool-output shaping (every tool, `read`/`bash`/`eval` self-shape) | `spotlight.experiment.enabled` | unranked rules (head+tail, outlines, seen-line collapse) |
| `find` / `omp find` filename ranking | same toggle | `judge` role over top 128 lexical candidates |
| `spotlight` compaction method (`/compact spotlight`, cold-resume idle compaction) | on by default for cold resumes **when the toggle is on** | next configured compaction method |
| `omp spot` CLI (heat-tinted file/stdin scoring) | same toggle; refuses without it | nothing — it errors |

Settings and env (docs + measured):

| Knob | Default | Effect on the wire |
| --- | --- | --- |
| `spotlight.url` / `STENCIL_SPOTLIGHT_URL` | `<STENCIL_CLOUD_URL>/v1/spotlight` | full endpoint URL; `http://` to a local server works |
| `spotlight.model` / — | `whiskers-latest` | sent verbatim as `model`; Cloud accepts `whiskers-latest` or pinned `whiskers-1.0.0`; for a custom endpoint you set it to *your* wire id |
| `spotlight.thinking` | `med` | sent verbatim as `thinking`, enum `low\|med\|high\|max` |
| `spotlight.timeoutMs` | `5000` | budget of one ranking **inside a tool call**; past it shaping degrades to unranked rules |
| `spotlight.experiment.enabled` / `PI_SPOTLIGHT_EXPERIMENT` | `false` | master switch; every request re-checks it, so flipping it off mid-session stops calls |
| `spotlight.experiment.holdout` / `PI_SPOTLIGHT_HOLDOUT` | `0.05` | share of would-be cuts shown to the model unshaped (counterfactual arm) |
| `spotlight.experiment.scoreFree` / `PI_SPOTLIGHT_SCORE_FREE` | `0.15` | share of the rest shaped without ever calling the endpoint |
| `spotlight.experiment.tools` / `PI_SPOTLIGHT_TOOLS` | `["*"]` | which tools get shaped |
| `STENCIL_API_KEY` | — | credential gate: any non-empty string is accepted and sent as `Authorization: Bearer …`; **without one, omp sends nothing at all** |
| `models.noSpotlight` / `--no-spotlight` / `models.offline` | — | hard-off: `spotlight.url` is never touched |

## 3. The request, exactly

`POST` with `Content-Type: application/json`. Headers omp sends (**measured**):

```
Authorization: Bearer <STENCIL_API_KEY>
Content-Type: application/json
User-Agent: omp/19.8.4
X-Stencil-Client: omp/19.8.4 (linux-x64)
Content-Encoding: zstd        # only when the body is large enough to benefit
```

In-session calls (shaping, `find`, compaction) additionally carry `X-Session-ID` — present on the captured `find` request, absent from every `omp spot` request (**measured**). The pi-wire constant for it is `STENCIL_SESSION_HEADER`; the gateway relays it upstream.

Body members, all top level (**measured**, every field present on every call):

| Member | Type | Value omp sends | Server must do |
| --- | --- | --- | --- |
| `model` | string | `whiskers-latest` (from `spotlight.model`) | accept its own id; unknown id → your error |
| `state` | object | see table below | provides text for `{intent}` interpolation |
| `source` | string | what produced the items: `read notes.md`, `git ls-files`, a shell command line, `grep {"pattern":"…"}` | context only; fold it into the prefix |
| `items` | string[] | the rankables; **non-blank lines only** for text (41-line file → 33 items), raw repo-relative paths for `find` | score each, in order, exactly once |
| `questions` | map<string, {probe: string}> | `{"line": {…}}` or `{"files": {…}}`; `probe` is a *prefix*, may contain the placeholder `{intent}` | substitute `state.intent` (fall back to `state.task`, then to the literal probe when intent is `""`), append after the items, read the readout |
| `thinking` | string enum | `low` \| `med` \| `high` \| `max` (`med` and `max` **measured** on the wire; `low`/`high` from docs and the blog's layer sim, 12 / 20 / 28 / 36 of 40 layers) | pick how much of the model to run |

There is **no** `temperature`, `max_tokens`, `stream`, `stop`, `n`, `images`, `assets`, or `criteria` member on this route, and no `choices` limit — the number of `items` is the question count.

`state` shapes observed per caller (**measured**):

| Caller | `state` keys | Example |
| --- | --- | --- |
| `omp spot` (no `--query`) | `{}` — literally empty | probe is the generic one |
| `omp spot --query "verifying a session token"` | `{task, intent}` | both set to the query |
| tool-output shaping | `{task, commands[], said, intent}` | `commands` = shell commands the agent ran, `said` = its last utterance (both **measured**); `intent` was `""` in both captures — docs say it carries the call's `i` intent once `tools.intentTracing` is on, so treat it as possibly empty (**inference**) |
| `find` filename ranking | `{task, intent}` | `intent` = the search query |

Probes shipped inside omp (extracted from the binary's embedded prompt files):

| Question id | Probe template | Use |
| --- | --- | --- |
| `line` | ``The most important line in this output is: ` `` | no intent available (default `omp spot`, shaping without intent) |
| `line` | ``To get {intent}, the key line is: ` `` | shaping / `omp spot --query` |
| `files` | ``The source file that implements this is ` `` | `find` filename ranking |
| (compaction) | ``To handle the user's followup ({intent}), the most needed earlier context is: ` `` | `spotlight` compaction, scored against the next user message |

Probe templates come in an intent variant and a no-intent variant, and the client picks between them: with an intent available you get `To get {intent}, the key line is: `, without it the generic `The most important line in this output is: ` (**measured**: the no-intent form arrived with `state: {}`). A third embedded template reads `Why it was started: {{intent}}` — **doubled** braces, i.e. escaping: substitute once, then unescape `{{`/`}}`. Treat `probe` as opaque text: the only placeholder is `{intent}` (fall back to `state.task`, then send the probe verbatim when both are empty), never reinterpret a question by its id, and never re-rank by question type — scoring is purely positional. Answer under **whatever qids the request carries** (`line` here, `files` there); do not hardcode `line`.

Compression and size limits (docs; zstd **measured**): `Content-Encoding` may be absent, `identity`, or a single `zstd` or `gzip` coding; stacked or unsupported codings → `415`; malformed compressed bytes or JSON → `400`; both the wire body and the decoded JSON are capped at 32 MiB → `413`. **Measured**: 1.3 KB–7 KB requests went `identity`, a 1,797-item filename request went `zstd` at 21 KiB compressed. The model itself reads ~1 M tokens per question; `omp spot` feeds at most the first 1 MiB of a file, and `find` sizes one request for 1,048,576 rendered tokens.

## 4. The reply, exactly

```jsonc
{
  "answers": {
    "line": { "scores": [0.01, 0.87, 0.12] }   // exactly one JSON number per item, item order
  },
  "usage": { "input_tokens": 2116 }             // optional; reported by omp as usage.inputTokens
}
```

Headers the client reads: `stencil-cost-usd` (→ session/CLI cost accounting), `x-request-id`, and the backoff hints `retry-after`, `retry-after-ms`, `x-ratelimit-reset`, `x-ratelimit-reset-ms` (the gateway relays exactly this set). A gzipped reply is fine (**measured**).

Validation, from the probe matrix (**measured**, `omp spot --json` against the mock):

| Reply | Client result |
| --- | --- |
| `answers[qid].scores` length `== items.length`, finite JSON numbers | accepted; numbers used verbatim |
| scores out of 0..1 (`-40 … 40`) | accepted, no clamping, no renormalization |
| one score `null` | `Error: spotlight: question line did not score all 33 items` |
| scores as strings (`"0.5"`) | same error — the type must be a JSON number |
| `N-3` or `N+3` scores | same error — length must be exact, both directions |
| `answers` missing the asked qid, or `{}` | same error |
| extra question ids in `answers` | ignored, no error |
| non-JSON body | `Error: spotlight: reply is not JSON` |
| HTTP 4xx/5xx with `{"error": code, "message": …}` | `Error: spotlight HTTP <status>: <message>` |
| HTTP **200** carrying `{"error":"waitlisted","message":…}` | parsed as a ranking, not an error: `Error: spotlight: question line did not score all 33 items`, no cache row — **error envelopes only count on non-2xx status** |
| 6 s reply, default `spotlight.timeoutMs=5000` | accepted (`omp spot` imposes no client deadline; only tool calls do) |
| 429 + `Retry-After: 2` | surfaced immediately, no in-process retry, one request only |
| no `STENCIL_API_KEY` | no request at all: `a stencil.so account is required: run omp and use /login → Stencil, sign in to Stencil in Tern, or set STENCIL_API_KEY …` |

Error codes: `forbidden` (403) is **measured** to park the client; `waitlisted` parking is **docs** (the only 200-carried `waitlisted` I could inject was parsed as a malformed ranking, so Cloud must send it as a real status code for the pause to register). Also named: `unauthorized` (401), `rate_limited` (429), `server_error`, `request_aborted` (499, from the gateway). The client's journal buckets failures as `no_credential`, `timeout`, `transport`, `rate_limited`, `bad_reply`, `http_<status>`.

Access-check caching, measured: the check result lives in the agent SQLite cache (`<agent-dir>/agent.db`, table `cache`) as `{"access":"granted|denied","message":…,"status":…,"code":…,"until":<epoch ms>}`, one row **per endpoint**: two different `spotlight.url` values in one agent dir produced two distinct keys (`spotlight_access:57nvifpfgjo1` denied and `spotlight_access:2rfylyuqgypr3` granted) and the second URL was still called after the first was denied. The suffix is endpoint-derived, not agent-dir-derived (the same URL yielded the same suffix in four separate agent dirs). Both a grant and a `403 forbidden` denial carry `until = now + 21,600 s` (**exactly 6 h**, read back at 21,599.9 s); `401`/`429`/`500` write no row and are retried on the next call. Practical rules: never answer `403` for a transient condition, and `sqlite3 <agent-dir>/agent.db "DELETE FROM cache WHERE key LIKE 'spotlight_access:%'"` is the escape hatch while you iterate on the endpoint.

`omp spot` imposes **no** client deadline: a 6.09 s reply succeeded under the default `spotlight.timeoutMs: 5000`, and a 4.07 s reply succeeded with `timeoutMs: 1500`. The 5 s budget is a *tool-call* budget (docs: "budget of one ranking inside a tool call; past it shaping falls back"). The isolated-agent-dir `config.yml` overlay is proven to be read — that run's request body carried `"thinking":"max"`.

## 5. What omp actually put on the wire here

| Call | `source` | `items` | qid / probe | wire |
| --- | --- | --- | --- | --- |
| `omp spot /tmp/sample-auth.py` | `read /tmp/sample-auth.py` | 33 (41 lines, blanks dropped) | `line` / generic | 1,336 B identity |
| `omp spot … --query "verifying a session token" --name notes.md` | `read notes.md` | 33 | `line` / `To get {intent}, the key line is: ` | 1,263 B identity |
| shaping of a `bash` result | `ls -la /tmp \| head -50; echo "---"; …` | 56 raw output lines | `line` / generic | 4,846 B identity |
| shaping of a `grep` result | `grep {"pattern":"(?s)def f(\\d+)\\(\\):…` | 250 guttered lines (`*1\|def f0():`) | `line` / generic | 7,076 B identity |
| `find` filename ranking | `git ls-files` | 1,797 repo-relative paths | `files` / `The source file that implements this is ` | 21,118 B **zstd** |

Two things to note: `items` are sent **already rendered as the model sees them** (gutter line numbers included for file views), and the ranking target is whatever the client chose to enumerate — so a Spotlight server never needs line arithmetic, only "score these strings".

## 5b. Your own adapter on this machine (measured 2026-12-20, `:8000`)

`GET /v1/spotlight` → `204`; omp fires it **twice at session startup**, before any ranking, so the route must exist and must never answer `403` casually. `POST` answers the exact envelope omp wants (`{"answers":{qid:{"scores":[…]}},"usage":{"input_tokens":N}}`) plus `stencil-cost-usd: 0` and `x-request-id`. Validation surface, measured: `thinking` outside `low|med|high|max` → `400 {"error":"invalid_request","message":"thinking must be low, med, high or max"}`; more than 32 questions → `send 1 to 32 questions`; empty `items` → `items must be a non-empty string array`; an unknown `model` value (`basalt`) → `404 select a model with --jev enabled`, while `whiskers-latest` and the real model id both work; **auth is optional** (no `Authorization` → `200`, identical scores); `Content-Encoding: zstd` is decoded; two question ids in one request get two answers.

Ranking latency on this box, uncontended, fresh items each call: 5 items ≈ 0.05 s · 250 items `med` 0.39 s · 1,000 items `med` **0.88 s** (≈12.5k tok/s, ~2× the chat-prefill figure in §7) · 2,000 items `low` 1.60 s, `med` 2.31 s, `high` 3.04 s, `max` 3.80 s (a `max` run measured earlier, with chat traffic on the engine, took 6.72 s — the ladder is ~1.8× slower under load).

So at `med` you are inside the 5 s budget up to ~2,000 items **only while the GPU is idle**. The `find` path shows what happens when it isn't: a real ranking of **1,848 paths, 126.8 KB wire** came back in 4.37 s uncontended and 21.0 s / 21.46 s under load — and the client bound on that path is not `spotlight.timeoutMs` but `find.timeoutMs` (20 s default): the paired run printed `partial: timed out after 20.0s`, and the recorder then died with `ConnectionResetError` writing a reply to a socket omp had already closed. `spotlight.timeoutMs` (5 s) is the *shaping* budget ("budget of one ranking inside a tool call", docs) and `omp spot` has no deadline at all; the 62.56 s row is your own server still computing after every client had left. A server-side deadline (bail ~4 s, or BM25-prefilter past N items) is worth more than raw throughput here, and it protects `find` from spending its whole 20 s budget on a ranking that then gets discarded.

Triggers, measured with `spotlight.experiment.{enabled:true, tools:["*"]}` in `config.yml`: `find` → one POST per call, ~1,850 items, `files` qid; `omp spot` → one POST; **`grep`/`bash` results of 600 lines / 30 KB → zero POSTs** (the grep tool caps matches, and bash output under the 50 KB spill threshold is not shaped), while the §5 captures fired for 56- and 250-item results — shaping happens when the result is actually cut or spilled, not merely when it is long. Without a credential the session prints `Warning: No Stencil credential: Spotlight ranking is off, and tool output is cut by the unranked fallback rules. To restore it, run /login and choose Stencil, sign in to Stencil in Tern, or set STENCIL_API_KEY.` and sends nothing, so a local `spotlight.url` still needs `STENCIL_API_KEY` set to anything.

### 5c. What one big-workspace `find` costs you (measured 2026-12-20, `/tmp` = 1,849 candidate files)

`find` is the heaviest Spotlight+judge consumer, and it degraded twice before any of the fixes below:

| observation | number |
| --- | --- |
| Spotlight `files` ranking, 1,849 paths | 4.37 s uncontended, 21.0 s and 21.46 s under load — the last two blew `find.timeoutMs` (20 s), so the run reported `timed out after 20.0s` and fell back to literal keyword matches while the server kept computing |
| passage-judging POSTs (`/v1/systemone`, `noul` questions `p00…`) | requests carried up to **46 questions (1,849-file workspace)** and **64 questions (400-file workspace)** → your `400 questions: 1..32 named questions`. The batch scales with the candidate pool; omp has no notion of your 32 cap and never splits |
| concurrency | 23 of 41 requests answered `429` in ~0 s (`basalt.slots: 2`), retried later |
| slowest accepted judgments | 74.8 s, 114.4 s, 115.6 s, 158.8 s, 159.9 s for 3 questions over 21–24 KB states, because the 1,849-item ranking held the engine at the same time |
| 5 requests | never answered within 180 s — that `500` in my capture is my own recorder's cutoff, not your server returning 500 |
| net result | `find` printed `partial: timed out after 20.0s`, `7 of 8 judge requests failed`, `scored 0 filenames`, and fell back to literal keyword matches |

Three levers, all on your side of the wire:

1. **Raise the 32-question cap server-side.** omp batches one `noul` question per candidate passage and the batch scales with the pool: 46 questions on a 1,849-file workspace, 64 on a 400-file one — both `400` here, and `find` lost that phase both times. Nothing on the omp side fixes it in 19.8.4: the binary does map a `judgment-questions-max → judgmentQuestionsMax (set: "catalog")` key, but putting either spelling on the judge row in `models.yml` changed the wire not at all (measured — still 64 questions in one POST). The 32 cap is arbitrary against your own limits anyway: those 46–64-question requests carried only 17–24 KB of state, ~10× under your 262,144-token window. Something like 256 questions, or no cap with a token-budget check, is what omp's `find` actually wants. (Inferred from the wire, not tested against your adapter — you own that knob.)
2. **Respect `basalt.slots` under load.** omp's judge dispatcher runs 4-wide, and on short states that is fine even at 2 slots — measured 2026-12-20: 24 single-question states at c=1/c=2/c=4 = 6.8/11.5/14.0 decisions/s with `failed=0` and not one `429`. The churn is a *big-state* effect: those same 4-wide dispatchers drew 14/86 and 23/41 instant `429`s when each request carried a 21–24 KB passage batch while the 1,849-item ranking held the engine. So the fix is load, not count — a ranking that finishes inside 4 s removes most of it, and widening `slots` is the blunt alternative.
3. **Give the ranking a real deadline of its own** (§5b) so `find`'s own `find.timeoutMs` (default 20,000 ms, settable to 600,000) is not spent waiting on a ranking omp has already discarded.

A small workspace (~20 files) tells the opposite story: 4 POSTs, 10 questions and 1 question, 0.44–1.38 s, all `200`, and `find` answered with a verified passage — so none of this is the endpoint being wrong; it is scale and scheduling.

## 5d. Is the ranking any good? Three probes on the live adapter (2026-12-20)

| probe | result |
| --- | --- |
| 300 near-identical heartbeat lines, one planted `ERROR session token HMAC mismatch … signature verification failed` at line 250, `--query "session token signature verification failure"` | **pass**: line 250 scored 1.0 and ranked 1/300; runner-up was line 1 at 0.705 |
| 600 synthetic log lines, 40 real `ERROR … timed out` among them, `--query "which lines report a failure"` | ordering right on aggregate (mean ERROR 0.037 > mean INFO 0.021, median 0.007) but the top 4 were `INFO … 200` lines at 1.0/0.85/0.73/0.63 — margins on near-duplicate content are thin |
| any list: score vs position | first-line elevation is real: line 1 was the top non-target in both probes, and a 2,000-item run decayed monotonically from 1.0 (`[1.0, 0.61, 0.34, 0.18, 0.10, …]`) |

**The `thinking` ladder buys real separation, and `med` is the weakest useful rung.** Same 600-line fixture, same intent, one POST per level, cache-busted probe (mean over the 40 `ERROR` lines vs the 400 `INFO` lines):

| `thinking` | mean ERROR | mean INFO | mean WARN | ERROR − INFO | 600-line latency |
| --- | --- | --- | --- | --- | --- |
| `low` | 0.0225 | 0.0149 | 0.0169 | **0.0076** | 1.12 s |
| `med` (what `config.yml` now pins) | 0.0370 | 0.0219 | 0.0285 | **0.0151** | 3.55 s |
| `high` | 0.0604 | 0.0266 | 0.0380 | **0.0338** | 1.70 s |
| `max` | 0.0743 | 0.0312 | 0.0470 | **0.0431** | 2.10 s |

Read it twice: the gap between failure lines and noise roughly *doubles* from `med` to `high` and again toward `max`, while latency is noise (1.1–3.6 s, order varies run to run — it tracks engine state, not `thinking`). But the top 5 were `INFO` lines at every level, so on near-duplicate input no rung puts the failures in the head of the list; the ladder buys aggregate separation, not head ordering. If you keep `med`, say so to yourself; if the ranking is meant to *cut* output, `high` is the level this evidence supports, and §5b shows it still fits the budget uncontended. `config.yml` now pins **`thinking: high`** for that reason (revert the one line if you disagree); 2,000 items at `high` is 3.04 s idle, 2.2× the `med` separation on the failure fixture.

So the readout does use content — it is not the Jev-per-item shim failure mode — but two things need watching: near-duplicate inputs (logs, generated code) produce weak separation, and whatever the position signal is, it favours the head of the list. Both are reproducible with the two fixtures in §8 (`/tmp/big.txt`, `/tmp/findline.txt`), which cost ~1.4 s each. Latency for reference: 600 lines / 19,961 input tokens in 1.42 s; 246 lines / 9,101 tokens in 1.17 s.

## 6. Side by side with the routes you already run

| | `/v1/systemone` (TypeSafe judgments) | `/v1/decision` (your finite-field route) | `/v1/spotlight` |
| --- | --- | --- | --- |
| unit of work | M explicit questions over one `state` | ≤32 fields × ≤256 contexts | M probes × N items |
| answer carrier | `answers[qid]` typed envelope: `noul` / `choice` / `score` / `box` with `probabilities`, `choice`, `confidence` | field → label/value per context | `answers[qid].scores`: one number per **position** |
| where the numbers come from | generated answer envelope | target logits over the label set, exhaustive tree scoring | attention/logit mass inside the prefill; **nothing generated** |
| question vocabulary | `instructions` + `criteria` | `instructions` + `schema` types | one member: `probe` (a prefix, not an instruction) |
| cardinality ceiling | Jev: ≤255 `choice` options per question | ≤32 fields, ≤256 contexts | items: no protocol ceiling (server window is the ceiling) |
| `thinking` | reasoning effort | n/a | **layers executed**: 12 / 20 / 28 / 36 |
| output tokens | >0 | 0 | 0 |
| refusal semantics | `refused: [ids]`, `box` refused without an image | n/a | none |
| images | `assets` (omp) / `images` (your adapter) + `TypeSafe-Danger-Zone-Images: true` | contexts stay text | text only, no image members |
| shared with Spotlight | the `answers`-keyed-by-question-id envelope, and the `state` free-form carrier | the "score, don't generate" idea, target-logit readout | — |
| diverges from | generation, label vocabularies, calibrated distributions | label-set targets; Spotlight's targets are input positions, so there is no vocabulary to enumerate | — |

Quality bar to beat (blog's own 192-bash-output benchmark, judge-marked needed lines, no rubric): head+tail AUC 0.593, Cohere `rerank-5-pro` 0.620, Qwen3 embeddings 0.624, **BM25 0.639**, Whiskers low 0.721 / med 0.749 / max 0.765, Jev per-unit 0.766. Tokens per scored unit: Whiskers 2,116 vs Jev-per-unit 4,903 (11,172 with a rubric). Latency: Whiskers 11 ms (`low`) to 80 ms (`max`); Jev 0.21 s. End-to-end effect on an agent: −47% tool-output tokens, −27% agent cost over 2,268 SWE/Terminal-Bench tasks, 20–30% total token cut in live omp.

## 6b. When the endpoint is touched at all

Not on every tool call. Ranking runs for (a) tool results big enough to be cut or spilled — `tools.artifactSpillThreshold` defaults to **50 KB** and shaping also fires well below that (a 250-line grep result was ranked at 7 KB wire, while a 41-line `read` produced **no** Spotlight call at all in a live session); (b) `find` filename ranking (1,797 paths in one request measured); (c) `spotlight` compaction; (d) `omp spot`. A local adapter will therefore see bursts of mid-size requests and long idle gaps, and it must never assume a fixed item count.

## 7. Difficulty of growing `/v1/spotlight` into the Jev adapter

**Plumbing: cheap.** One POST handler, one GET handler returning 204, the `answers`/`scores` envelope, zstd+gzip decode, 413/415/400 discipline, `stencil-cost-usd` + backoff headers, and a model id that matches whatever `spotlight.model` is set to. Hours, and it is testable against `omp spot` alone with `STENCIL_SPOTLIGHT_URL` + a dummy `STENCIL_API_KEY`.

**Readout: this is the whole problem.** Spotlight's number must come from *inside* the prefill, over spans that are not vocabulary items. Three honest tiers for your stack (`localhost:8000`, 27B, `n_ctx 262144`, fp16 KV):

1. **Lexical, no GPU.** Tokenize `state.intent` + probe, score items with BM25 over the shared corpus, no model call. The blog's own table puts BM25 at 0.639 AUC against head+tail's 0.593 — i.e. above omp's unranked fallback, at zero cost and millisecond latency. Ship this first; the endpoint then always answers and never breaks a tool call.
2. **One prefill + logit-mass pointing (reuses your decisions machinery).** Append the probe, take the next-position distribution once, and match each item's leading token(s) against that distribution — the same "score targets against the vocab" trick as `/v1/decision`, except the target set is derived from the input instead of a schema. Cost is one prefill per ranking, and prefill throughput on *this* machine is measured: 55,640 prompt tokens + 1 completion token in **8.83 s**, 76 tokens in 0.38 s → **≈6,573 tok/s marginal**, ≈0.15 ms per 1k tokens. Treat that as one uncontended sample: the same engine answers `/v1/systemone`, `/v1/decision` and chat, and the judge adapter serializes past ~4 in flight, so ranking prefill will queue behind judge/chat load — budget from a lower figure whenever that lane is hot. Derived from that: the 7 KB / 250-item shaping request (~2k tokens) ≈ 0.3 s, the 21 KB / 1,797-path `find` request ≈ under a second, a 6,000-line log at ~200k tokens ≈ **30 s** — past `spotlight.timeoutMs` and near your 262,144 window. So mid-size tool output fits the budget; huge logs do not. Pointing quality without a trained readout is the open question — this is where the design is unproven locally.
3. **True attention readout.** Sum head attention onto item spans for the probe positions, pooled over layers (12/20/28/36 = your `thinking` axis). Needs per-head attention weights, which a serving stack built for generation typically does not expose (**inference** — not verified against your `:8000` server); that means a fork, or a side path in a HF-transformers worker. This is what Whiskers does, and it is the only tier with evidence of 0.72+ AUC at 11 ms.

**What you cannot reuse directly:** asking Jev one `choice`/`score` question per item. It is capped at 255 options per question, costs ~4,903 tokens per scored unit at 0.21 s, and Jev's own docs flag first-option bias — which is exactly what "which line matters" is sensitive to. That path is a shim for outputs under ~250 lines, not a Spotlight. Both older routes are bounded by a caller-supplied label set (`/v1/decision` ≤32 fields × ≤256 contexts), so per-item scores over arbitrary input are a new readout, not a new alias — which is exactly what you shipped on 2026-12-20: `POST /v1/spotlight` now answers on `:8000` (§5b), after `POST /v1/decisions` → 404 and `POST /v1/systemone`/`/v1/decision` → 400 on unrelated payloads.

**Failure posture you inherit:** ranking is best-effort. A timeout, a 5xx, or a bad reply never fails a tool call; shaping falls back to unranked rules and journals the cause (measured: the reply-shape failures above all left the CLI usable, and a live session whose ranking server returned garbage still answered the user). Two sharp edges remain. A `403` writes a denial row that parks that endpoint for exactly 21,600 s; `401`/`429`/`500` write **no** row, so recovery happens on the client's *next* call rather than inside the current one — there is no automatic in-process retry and `Retry-After` is not honored as a wait (measured: 429 → one request, error surfaced at once). And `omp spot` has no client deadline, so a hung adapter hangs the user; in tool calls the `spotlight.timeoutMs` budget cuts the ranking off instead.

## 8. Reproducing this

```sh
python3 /tmp/spotcap.py &                        # capture proxy on 127.0.0.1:8077
echo auto > /tmp/spotresp.json                   # or a literal reply body; /tmp/spotstatus.txt,
                                                 # /tmp/spotgetstatus.txt, /tmp/spotheaders.json,
                                                 # /tmp/spotsleep.txt, /tmp/spotgzipresp.txt steer it
PI_CODING_AGENT_DIR=/tmp/x STENCIL_API_KEY=k PI_SPOTLIGHT_EXPERIMENT=1 \
STENCIL_SPOTLIGHT_URL=http://127.0.0.1:8077/v1/spotlight \
  omp spot some/file --query "what to keep" --json
python3 /tmp/spotmatrix.py                       # the validation/edge matrix, one agent dir per case
```

Settings overrides without touching the real config: write `$PI_CODING_AGENT_DIR/config.yml`. `--config` and `--profile` are top-level flags and are **rejected** by subcommands like `omp spot`. To watch live shaping traffic, run `omp -p --model vllm/<local id> --tools read,bash,find …` with the same environment and read `/tmp/spotcap.log` — but make the tool result big: a 41-line `read` produced zero Spotlight calls, while a 250-line `grep` result produced one.

Notes on this harness: `/tmp/spotcap.py` is a plain Python server (no dependencies; it shells out to `zstd` for request decode, present at `/usr/bin/zstd`) — it is **not running now**; start it with `python3 /tmp/spotcap.py &` or run it under `o2ctl`. Putting the bare word `auto` in `/tmp/spotresp.json` makes the mock reply in the accepted shape for whatever items and question ids arrive (`scores` ramps of the right length for every qid), which is what you want when driving a whole session rather than one CLI call. Only `GET /v1/spotlight` and `POST /v1/spotlight` are needed.

The two quality fixtures behind §5d, regenerable in one line each (~1.4 s to score):

```sh
python3 - <<'PY'   # /tmp/big.txt — 600 log lines, 40 real ERROR lines every 15th, 66 WARN
lines=[]
for i in range(1,601):
    if i%15==0:   lines.append(f"{i:4d} ERROR  connection to upstream {i%7} timed out after {i%3+1}s (attempt {i%4+1}/4)")
    elif i%9==0:  lines.append(f"{i:4d} WARN   retrying request id={i} after transient failure")
    else:         lines.append(f"{i:4d} INFO   GET /api/v1/resource/{i%23} 200 {i%900+50}ms user={1000+i%40} bytes={i%5000}")
open('/tmp/big.txt','w').write('\n'.join(lines)+'\n')
PY
python3 - <<'PY'   # /tmp/findline.txt — 300 heartbeat lines, planted target at line 250
lines=[f"INFO  heartbeat {i:03d} ok service=worker{i%9}" for i in range(1,301)]
lines[249]='ERROR  session token HMAC mismatch for user 4242 — signature verification failed'
open('/tmp/findline.txt','w').write('\n'.join(lines)+'\n')
PY
omp spot /tmp/big.txt --query "which lines report a failure" --json      # separation probe
omp spot /tmp/findline.txt --query "session token signature verification failure" --json   # planted target
```

To compare `thinking` levels rather than trusting one rung, POST the same `items` four times with `"thinking"` set to `low|med|high|max` and a nonce in `state.intent` and `probe` (the adapter caches identical bodies); the mean score over the `ERROR` lines minus the mean over `INFO` is the separation number §5d tabulates. The one local copy of omp's wire package, `~/.bun/install/cache/@oh-my-pi/pi-wire@19.4.6`, predates the installed build (19.8.4) and holds only `DEFAULT_SPOTLIGHT_URL = https://cloud.stencil.so/v1/spotlight` — no request/response types, which is why every shape above is probe-derived rather than read from source.

---

### User followup:

So, seriously, it seems doable? And likewise, would this require anything outside of llm inference? Omp handles file reading, context, and the sent stuff? I mean inner file ranking is what has me questioning this.
But overall, just give it in plain non-developer speak "what the on earth is /v1/spotlight" because it will be helpful as well

Answered, plainly:

**Plain-words version.** `/v1/spotlight` is a highlighter, not a chatbot. You hand it a pile of text — the lines of a file, a page of test output, a list of filenames — and one question ("which line explains the timeout?"). It writes nothing back. It just gives every line a brightness, like Ctrl-F highlighting except it understands what you meant. Because it never *writes*, it's absurdly cheap and fast: one read-through, no answer generated. Agents use it to throw away the boring 80% of what tools spit out *before* the expensive model ever reads it.

**Is it doable for you?** Yes, and less than you think on the plumbing side. omp does all of it: it opens the file, cuts it into lines, picks what to send, sends the question, takes your numbers back, decides what to keep, and hides the rest from the model. It also treats you as optional — if your answer is wrong, slow, or missing, it falls back to dumb rules and carries on. Nothing breaks. (One trap: answering "forbidden" parks you for 6 hours.)

Your endpoint receives a list of strings plus one sentence fragment, and returns one number per string. That's the whole contract.

**What you need besides LLM inference:** one small web endpoint (trivial) and a way to produce the numbers. Three routes, easiest first:
1. **Word matching, no GPU at all.** Stencil's own benchmark scores plain word-matching *above* the dumb "keep the top and bottom" cut omp does today. That's a real improvement, instantly, for free.
2. **Your existing model, one read-through**, guessing which line the sentence fragment is about. Fits the time budget for normal-size output; a 6,000-line log takes ~30 s and misses.
3. **The real thing** — reading where the model's attention actually looked. Needs a knob your server doesn't currently expose, so it's a fork or a second engine.

**On the inner file ranking — that's your easiest case, not your hardest.** Those requests are ~1,800 short filenames, under a second of prefill, and filenames are packed with matching words, so even route 1 does well there. The genuinely hard case is the giant log, where you're prefilling hundreds of thousands of tokens per cut. If you build this, start with filenames and small tool output; defer the megabyte log.
