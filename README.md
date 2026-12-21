# Stencil Spotlight on a self-hosted adapter

Bench record for omp's `/v1/spotlight` ranking endpoint served by the local Jev adapter inside
basalt (`http://localhost:8000/v1/spotlight`, model `Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE`).

Runs: 2026-12-20 and 2026-12-21. Machine: one RTX-class GPU, 2 parallel 262,144-token slots,
elastic KV; the same weights serve chat, judge and ranking, so every number here is a contended
number. omp 19.8.4.

Live settings at the time of writing (`omp` settings, `spotlight.*`):
`url = http://localhost:8000/v1/spotlight`, `model = Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE`,
`thinking = high`, `timeoutMs = 68000` (default 5000), `experiment.enabled = true`,
`holdout = 0.05`, `scoreFree = 0.15`, `tools = ["*"]`.

Everything below is reproducible: `python3 scripts/metrics.py` and
`python3 scripts/session_latency.py` recompute every table from `data/`,
`python3 scripts/make_figs.py` redraws the figures. Nothing needs a GPU.

## Claims, sorted by how well they are supported

| claim | status | number |
| --- | --- | --- |
| Ranking costs well under a second at the sizes omp shapes | measured | 200 items: 0.19/0.31/0.43/0.56 s; 400 items: 0.32/0.47/0.62/0.78 s |
| Shaping lowers context growth per turn | measured | 1,985 vs 2,470 tokens/turn, −19.6%; 132 vs 106 turns of runway to a 262,144 window |
| Shaping lowers prompt tokens per turn | measured | 38,994 vs 50,662 per assistant turn, −23.0% |
| Scored ranking beats free rules on kept-out tokens | measured, small | 28,433 vs 26,595 (+6.9%); turn counts differ, so treat as indicative |
| Readout ranks better than lexical echo | **not established** | sign flips with the estimand and the rubric; +0.055 per case, −0.055 pooled |
| Readout ranks better than doing nothing | **not established** | document order scores 0.622 vs readout 0.621 on the loose rubric |
| Local AUC matches the blog's 0.721-0.765 | not comparable | 0.62 on mixed real outputs (0.82 on needle-labelled ones), different corpus and rubric |
| Latency matches the blog's 11-80 ms | no, and the comparison is not like for like | 11-80 ms is per **2,116 tokens** on hosted 12-36L Whiskers (26k-190k tok/s); a 200-line result here costs 0.43 s at `high` (~8k tok/s) |
| Cold/idle penalty is recoverable by timeout | measured, not fixed | same 29.5k-token ranking: 2.06 s warm, 54.05 s after 45 s idle |

## Figures

![Ranking latency against call sizes](figs/fig1-latency.png)

![Context growth per turn by arm](figs/fig2-context.png)

![Quality by estimand](figs/fig3-quality-estimands.png)

![Readout advantage against relevance density](figs/fig4-relevance-density.png)

## What the endpoint is

`POST /v1/spotlight` takes `{model, state, source, items[], questions{}, thinking}` and answers
`{"answers":{"<qid>":{"scores":[N finite numbers]}}}` — one score per item, in item order, under
whatever question ids the request used. `GET /v1/spotlight` is an access probe. A `403` parks the
configured url for 21,600 s in `<agent dir>/agent.db` (`cache`, key `spotlight_access:<hash>`);
`401`/`429`/`5xx` write no row and are retried. A `200` carrying `{"error": ...}` is parsed as a
ranking, so errors must use non-2xx status. Full request/response capture, status semantics,
headers and validation matrix: `source/api-contract.md`. Stencil's own write-up of the design:
`source/stencil-blog-spotlight.md`.

## Latency

Warm, engine idle, one cache-busted call per cell (`data/latency_warm.json`):

| items | `low` | `med` | `high` | `max` |
| --- | --- | --- | --- | --- |
| 20 | 0.148 s | 0.093 s | 0.131 s | 0.174 s |
| 60 | 0.087 s | 0.147 s | 0.212 s | 0.279 s |
| 200 | 0.190 s | 0.305 s | 0.432 s | 0.564 s |
| 400 | 0.318 s | 0.468 s | 0.621 s | 0.775 s |
| 1,000 | 0.888 s | 1.376 s | 1.904 s | 2.453 s |
| 3,000 | 2.450 s | 3.667 s | 4.881 s | 6.063 s |

Marginal cost is linear in tokens: 200 to 3,000 items at `high` adds 4.45 s over roughly 37k
tokens, about 8k tok/s of ranking prefill. Depth costs a fixed fraction per token: `max` is
36 layers instead of `high`'s 28, so expect ~1.25x, as measured.

In real sessions (`scripts/session_latency.py` → `data/latency_session.json`,
`data/latency_session_rankings.json`): 587 journaled `spotlight:shape` / `spotlight:find` records
across 214 session files — **18** successful rankings, 19 failed attempts, 550 results that needed no
Spotlight call at all (free rules, holdout, plain-cap). Every sample is n < 50, so p90 and max are
indicative, and the counts drift by a few as this box keeps working — the script, not this table, is
the source:

| population | n | p50 | p90 | min | max |
| --- | --- | --- | --- | --- | --- |
| successful rankings, ordinary sessions (timed by `spotlight.ms`) | 7 | 767 ms | 995 ms | 415 ms | 4,572 ms |
| successful rankings, arm-replay sessions, engine saturated | 11 | 2,079 ms | 5,153 ms | 610 ms | 9,978 ms |
| all successful rankings | 18 | 998 ms | 5,153 ms | 415 ms | 9,978 ms |
| failed attempts (outer `ms`: a rejection path, not a ranking) | 19 | 4 ms | 59 ms | 2 ms | 5,004 ms |
| no-call shapings (rules, holdout, plain-cap) | 550 | 1 ms | 2 ms | 0 ms | 26 ms |

### What the journal fields mean (settled 2026-12-21, after two wrong readings here)

`omp://settings.md:1340` defines the record: `{toolCallId, tool, steps, inChars, outChars, inTokens,
outTokens, plainChars, plainTokens, ms, spotlight:{calls, failures, failureCauses?, ms, tokens,
costUsd}, stats, holdout?, scoreFree?, error?}`. Cross-checking that against the rows:

- **The outer `ms` is the whole shaping step; `spotlight.ms` is the time of the calls.** On the 18
  successes the two agree within 5 ms (9,984 vs 9,978; 4,582 vs 4,572), so the outer field does
  include the round trip.
- **`spotlight.ms` is 0 exactly when every attempt failed.** `calls > 0` is therefore not a latency
  population: `no_credential` rejections journal in 2-19 ms, and one call under the old 5 s default
  journaled a 5,004 ms `timeout`. Causes in this corpus: 15 `no_credential`, 2 `bad_reply`,
  2 `transport`, 1 `timeout`.
- `inTokens` / `outTokens` / `plainTokens` are per-record sizes — what shaping read, what the model
  got, and the plain result (`savedTokens = plainTokens − outTokens`) — not cumulative counters.
  `costUsd` is 0 on the local adapter because it sends no `stencil-cost-usd` header.

Latency claims are anchored on `data/latency_warm.json`, where the client times the HTTP call
directly; the journal numbers corroborate under real workloads.

The one wart is warm-up after idle: 2.06 s warm against 54.05 s for the same 29.5k-token ranking
after 45 s of quiet. `timeoutMs` at 68 s keeps that call; at the 5 s default it would fall back to
rules. Not measured as a fix, by agreement.

### Conditions and spread

Latency here is load-dependent by an order of magnitude, so never compare two rows without their
conditions. The curve above is single-caller, engine idle, one cache-busted call per cell
(2026-12-21). The earlier probe set (`source/ranking-quality-log.md:21-23`, 2026-12-20, `--jev 2`,
cache-busted) reports 50 items 0.12-0.22 s, 250 items 0.24-0.43 s, 1,000 items 0.79-1.38 s,
2,000 items 1.46-2.48 s, and 4,000 items / 36,720 tokens 2.47 s at `low` to 4.08 s at `max` — same
slope as today's curve at 1,000 items, and the sizes are only reachable by different item widths,
not by a faster engine. What moves it: one concurrent chat inflates a 0.53 s ranking to 1.64 s and
three to 2.20 s; a 585k-token ranking held the engine 95.6 s against a waiting chat completion;
8 concurrent rankings all return 200 but queue (wall 4.26 s at 2 lanes). The 68 s timeout budget is
justified by the **worst** cases (54 s cold start, 40-67 s for a 22,886-path `find` pool), not by
these medians. Against Stencil's numbers, note the same table in `source/stencil-blog-spotlight.md:629-660`
quotes 11 / 49 / 80 ms for 2,116 tokens at 12 / 20 / 36 layers, with the footnote that the med and
max figures are sequential compute rather than wall time — that is 26k-190k tok/s, far above this
box's ~8k tok/s, so the blog's latency column is a hosting statement, not a model-efficiency one.

## Effect on context and tokens

One tool-heavy task ("map the repo, then summarise the last 20 commits and the test layout")
replayed three ways with `omp -p`, 600 s cap, cwd `/tmp`, read-only tools. `data/arms.json`.

| arm | turns | prompt charged per turn | context growth per turn | tokens kept out of context | runway to 262,144 |
| --- | --- | --- | --- | --- | --- |
| Spotlight on (scored) | 26 | 38,994 | 1,985 | 28,433 | 132 turns |
| Rules only (`scoreFree: 1`) | 30 | 48,174 | 2,188 | 26,595 | 120 turns |
| Shaping off (`experiment: 0`) | 32 | 50,662 | 2,470 | 0 | 106 turns |

Arms are **not** turn-matched: the 600 s cap let each finish a different amount of work, and the
arm with shaping off did the most turns. Only the per-turn columns are comparable.

Session-wide, across the 14 sessions that used Spotlight, 81,107 tokens of tool output were kept
out of context against 760,076 summed peak contexts; in the most tool-heavy session that was 35.7%
of its peak context. Tool output is the dominant context consumer in these runs: the replay
offered 76,532 tool tokens against a peak context of 79,652.

Estimate, not a measurement: removed text is never re-read, while kept text is re-charged on every
later turn, so the 28,433 tokens removed in the ON arm are worth roughly 28,433 x 12.5 remaining
turns ~ 370k of the 1.01M tokens that session charged (~37%). The OFF arm's total is higher
(1.62M for more turns), which is the direction the estimate predicts; a turn-matched replay would
be the measurement.

## Ranking quality

Corpus: 22 tool outputs taken from this agent's own sessions (`bash`, `read`, one `find`), 200
lines each, ranked with the intent the agent itself wrote for that call. Labels: every line judged
as a bool by the same weights that do the ranking, twice — a loose rubric ("needed to act on the
goal") and a tight one ("the exact line the answer would cite", 8 stratified cases).
Loose: 21 usable cases (one dropped at 191/200 positives), 4,200 lines, 1,199 positives,
4,400/4,400 judged with no failures. Tight: 7 usable, 126 positives. AUC ties get 0.5 credit.

| method | loose mean AUC | loose pooled | loose MRR | loose recall@25% chars | tight mean | tight pooled | tight MRR | ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| readout `low` | 0.598 | 0.486 | 0.097 | 0.451 | 0.802 | 0.533 | **0.276** | 0.000 |
| readout `med` | 0.614 | 0.510 | 0.097 | 0.451 | 0.820 | 0.589 | 0.194 | 0.000 |
| readout `high` | 0.621 | 0.521 | 0.097 | 0.454 | 0.821 | 0.605 | 0.199 | 0.000 |
| readout `max` | 0.613 | 0.523 | 0.095 | 0.458 | 0.814 | 0.601 | 0.184 | 0.000 |
| BM25 on the intent | 0.566 | **0.576** | 0.061 | 0.389 | 0.669 | **0.871** | 0.131 | 0.827 |
| BM25 with intent words stripped | 0.500 | 0.500 | 0.102 | 0.437 | 0.500 | 0.500 | 0.230 | 1.000 |
| head+tail | 0.581 | 0.517 | 0.090 | 0.366 | 0.696 | 0.524 | 0.187 | 0.005 |
| document order | 0.622 | 0.552 | 0.102 | 0.437 | 0.734 | 0.580 | 0.230 | 0.000 |

`bm25_deecho` and `document order` are the **same** baseline in two costumes: stripping the query
tokens leaves BM25 with all-zero scores, whose AUC is 0.500 by tie credit while its rank statistics
resolve by line index, hence identical MRR (0.102 / 0.230) and recall@25% (0.437 / 0.603). The 0.622
AUC of document order comes from scoring earlier lines higher, not from a different ordering.
Stated plainly: on the loose rubric, ranking lines by position alone matches the readout (0.622 vs
0.621) and beats it pooled (0.552 vs 0.521). For comparison with Stencil's own baseline set
(192 bash outputs, judge-marked, no rubric): head+tail 0.593, local BM25 0.639, Whiskers
0.721 / 0.749 / 0.765 — this document-order baseline lands between their two.

Three results carry the weight here, not the ordering:

1. **The estimand decides.** Averaging per-case AUC gives readout − BM25 = **+0.055**
   (95% bootstrap CI [−0.045, +0.156], 13/21 wins, sign-test p = 0.38). Pooling all
   positive-negative pairs gives the opposite sign: 0.521 vs 0.576. Under the tight rubric the same
   flip happens (0.821 vs 0.669 per case; 0.605 vs 0.871 pooled, driven by one dense case at 0.975).
2. **BM25 here is lexical echo and nothing else.** Strip the intent's own tokens from the items and
   its per-case AUC is **exactly 0.500 in all 21 cases**; Spearman(share of positives containing an
   intent token, BM25 AUC) = **+0.85**. So its apparent edge on dense outputs is the label wording
   matching the query.
3. **Doing nothing is the baseline that was missing.** Ranking lines by position alone scores 0.622
   loose / 0.734 tight mean AUC, and beats the readout on MRR (0.102 / 0.230 vs 0.097 / 0.199): the
   first needed line usually sits near the top of a tool result. The readout's one consistent win is
   recall inside a character budget — 0.454 vs 0.437 (loose), 0.745 vs 0.603 (tight) — which is
   exactly the decision shaping makes.

Stratified by how much of the output is relevant (loose rubric, `data/metrics.json`):

| stratum | cases | readout `high` | BM25 | head+tail | document order | readout wins |
| --- | --- | --- | --- | --- | --- | --- |
| sparse, ≤12 relevant of 200 | 5 | **0.855** | 0.547 | 0.722 | 0.761 | 5/5 |
| mixed | 5 | **0.689** | 0.566 | 0.624 | 0.679 | 4/5 |
| dense, >60 relevant of 200 | 11 | 0.484 | **0.575** | 0.496 | 0.534 | 4/11 |

Spearman(relevance density, readout advantage) = **−0.59**. A different corpus (9 synthetic-intent
cases, earlier run) gave the *opposite* sign for readout − BM25, BM25 ahead by +0.037, p = 0.29:
case mix, not method, produced that verdict.

## Open questions

- No hand labels. Both label sets come from the same weights that do the ranking, so everything
  above is a relative ordering, never a blog-comparable absolute AUC.
- Nothing here is significant at n = 21 or n = 7. A rerun should report both estimands and carry
  BM25-with-echo **and** document order as baselines.
- Depth is unresolved: mean AUC peaks at `high` here, at `max` on the other corpus, and tight-rubric
  MRR peaks at `low`. `high` is chosen for cost (28 vs 36 layers), not proven quality.
- The compaction path (context blocks ranked against ``To handle the user's followup ({intent}), the
  most needed earlier context is: ``) is exercised only by omp's own session compactions, not by this
  bench.
- Cold start after idle is unmeasured as a mitigation (keep-alive, slot pinning).

## Reproduction

```
python3 scripts/metrics.py            # tables above, writes data/metrics.json
python3 scripts/session_latency.py    # journaled in-session latencies -> data/latency_session.json
python3 scripts/make_figs.py          # figs/*.svg  (rsvg-convert -w 900 x.svg -o x.png to rasterise)
python3 scripts/spotcap.py            # mock Spotlight server on :8077, for contract probes
python3 scripts/spotmatrix.py         # 16-case request/response validation matrix against that mock
```

Skills split when this package was written: ranking lives in skill `stencil-rank` (with
`skill://stencil-rank/references/contract.md`), judging in skill `systemone-judge` (with
`references/wire-contract.md` and `references/jev-daemon.md`). Both point here for evidence; no
measurement table is duplicated in them.

Bench drivers, all with the live adapter: `omp -p --model vllm/Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE
--tools find,grep,read -p '<task>'` for the workload arms (arm switched by `PI_SPOTLIGHT_EXPERIMENT`
and `PI_SPOTLIGHT_SCORE_FREE`), and `omp spot '<source>' --query '<intent>' --json` for isolated
rankings. The arm journals live under `~/.omp/agent/sessions/-tmp-bl-load/`.

## Files

```
README.md              this file
data/
  blcorp3.json         22 real tool outputs, 200 lines each, with intents
  blscores3.json       scores per case: readout low/med/high/max, BM25, head+tail
  bllabels3.json       loose-rubric line labels, 4,400 lines
  bllabels_tight.json  tight-rubric line labels, 8 stratified cases
  blcorpus*.json, blscores.json, bllabels*.json   the earlier synthetic-intent corpus (9 cases)
  arms.json            three workload replay arms
  latency_warm.json    warm ranking latency curve, re-measured idle
  latency_session.json every journaled Spotlight record, fields as omp writes them
  latency_session_rankings.json the successful rankings only, timed by `spotlight.ms`
  metrics.json         everything the figures and tables need
scripts/
  metrics.py session_latency.py make_figs.py       analysis and figures
  spotcap.py spotprobe.py spotprobe2.py spotmatrix.py probes.txt   wire-contract probes
figs/                  fig1-latency, fig2-context, fig3-quality-estimands, fig4-relevance-density (.svg + .png)
source/
  api-contract.md      full /v1/spotlight contract: request, reply, status semantics, headers, probes
  stencil-blog-spotlight.md   Stencil's own write-up (fetched from stencil.so/blog/spotlight)
  ranking-quality-log.md      the two label passes verbatim, as they stood in the old skill text
  judge-ops-log.md            dated adapter measurements dropped when the judge skill was slimmed
```
