---
name: stencil-rank
description: Use when calling or implementing /v1/spotlight, choosing spotlight.* settings or a ranking timeout, deciding whether ranking one tool result is worth the prefill, or debugging Spotlight failures - a 403 that never clears, failureCauses no_credential, shaping silently falling back to rules, a ranking that scored nothing, or shaping latency that looks like 1 ms.
---

# Stencil Spotlight ranking

Spotlight scores the items in a tool result so omp keeps only the good ones. Whether one prefill is
cheaper than the tokens it removes depends on how much of the output is relevant.

## Rank, or don't

- **Rank** when the answer is one or a few lines out of many — an error, a path, a count: sparse
  outputs rank at AUC 0.855 against 0.547 for lexical matching on the same cases.
- **Don't rank** when most of the output is relevant. Dense outputs rank at 0.484 against 0.575 for
  BM25, and plain document order scores 0.622 against the readout's 0.621.
- **Never rank `find` path pools with the readout** — true file at 27-126, BM25 at 1. Keep
  `find.scoring: "bm25"`, pools under ~2-3k paths.
- Latency is not a reason to skip it at omp's sizes: 200 lines at `high` ≈ 0.43 s.
- The payoff is context headroom: −23.0% prompt and −19.6% context growth per assistant turn, which
  is +26 turns of runway to a 262,144-token window.

## Settings and budgets (this box)

| key | live value | acts on |
| --- | --- | --- |
| `spotlight.url` | `http://localhost:8000/v1/spotlight` | a **full** URL, unlike System One's origin |
| `spotlight.model` | `Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE` | must exist on the adapter |
| `spotlight.thinking` | `high` | 28 layers; `max` costs ~1.25x for no measured gain |
| `spotlight.timeoutMs` | `68000` | default 5000; worst measured case is 54 s cold, 40-67 s for a 22,886-path pool |
| `spotlight.experiment` | `enabled: true`, `holdout: 0.05`, `scoreFree: 0.15`, `tools: ["*"]` | `PI_SPOTLIGHT_EXPERIMENT/_HOLDOUT/_SCORE_FREE/_TOOLS` |
| adapter `--jev-timeout` | 300 **seconds** | keep above the client timeout; a server-side cancel surfaces as an error, not a clean fallback |

Contention drives the tail: one concurrent chat turns 0.53 s into 1.64 s, and a 585k-token ranking
held the engine 95.6 s.

## Common mistakes

- **Answering `403` for anything transient.** A 403 parks that URL for 21,600 s
  (`<agent dir>/agent.db`, table `cache`, key `spotlight_access:<hash of url>`). Clear it with
  `sqlite3 <agent dir>/agent.db "DELETE FROM cache WHERE key LIKE 'spotlight_access:%'"`.
  Use 401, 429 or 5xx instead; they write no row.
- **Returning `200` with `{"error": …}`** — omp parses it as a ranking and reports
  `question <id> did not score all N items`.
- **Hardcoding the question id.** Answer every id the request carries, with exactly `items.length`
  numbers in item order; ids are the caller's (`line`, `files`, anything).
- **No `STENCIL_API_KEY`** → no request is sent; the journal shows `failureCauses:
  {"no_credential": N}` while rules still shape. Env is read at exec, so restart omp.
- **Timing the wrong field, or the wrong rows.** `spotlight.ms` is the time of the ranking calls;
  the outer `ms` is the whole shaping step, and the two agree within 5 ms when a call succeeded. The
  sub-object `ms` is 0 when every attempt failed, so `calls > 0` is not a latency population —
  `no_credential` rejections journal at 2-19 ms. Read `failures` and `failureCauses` first.

## Where things are

- Request, reply, status semantics, headers, limits: `skill://stencil-rank/references/contract.md`
- Evidence and figures: `~/Documents/Sessions/omp/stencil-tests/` (`README.md`, `source/`)
- Judging on the same adapter: skill `systemone-judge`
