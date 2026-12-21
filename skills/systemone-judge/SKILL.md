---
name: systemone-judge
description: Use when driving omp's native judge (judge, judge_batch, ttsr, find) against the self-hosted adapter at localhost:8000 - bulk classification, a 400, a 429 or an `envelope` error, picture questions that go to the wrong role, judge throughput or concurrency tuning, or work right after editing models.yml judge capabilities.
---

# Self-hosted System One judge via omp

Judge role resolves to `systemone-local/Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE` (`api: typesafe`,
`baseUrl: http://localhost:8000`). Judging is **prompt-bound, not request-bound**, and it shares two
engine lanes with chat: bundle every question that shares a `state`, and never fan out past the lane
count.

## When this applies

- Batch judging a long list (`judge_batch`), classifying into a fixed label set, or asking the judge
  about a screenshot.
- Any adapter rejection: `model_not_found`, `send 1 to 32 questions`, `unsupported members`,
  `image dimensions must be 280..1568`, `unused image reference`, `envelope`, `429 server_overloaded`.
- Throughput work, or after changing judge `input:` capabilities in `~/.omp/agent/models.yml`.

## Quick reference

| need | do |
| --- | --- |
| finite label set | `POST /v1/decision` (≤32 fields, ≤256 contexts, zero generated output; 170 ms/decision measured) — not a `choice` question |
| throughput ceiling | `concurrency = 4` for short states, `2` for long ones; `judge_batch`'s default 32 oversubscribes |
| lane count | `~/basalt/basalt-pr/basalt-config.json` (`"parallel": 2, "jev": 2`) or `--batch/--jev` in `/proc/<pid>/cmdline`; `/v1/models` reports none |
| cost per decision | ~0.05 s minimal, ~0.27 s with heavy rubrics; short rubrics, bundle shared `state` |
| benchmarking | put a nonce in `state`, or you are measuring cache hits (identical `state` + questions replay in ~0 s) |
| rates (2026-12-20, parallel-2) | 6.8 decisions/s serialized · 11.5 at 2-wide · 14.0 at 4-wide · 14.1 bundled-4 |

## Common mistakes

- **`baseUrl` is an origin.** omp appends `/v1/systemone`; writing `/v1` double-paths it.
- **The wire `model` is the catalog row id.** `TYPESAFE_BASE_URL` cannot rename it and
  `modelOverrides.<id>.requestModelId` is ignored for judge calls → `404 model_not_found`.
- **The question member is `instructions`**, not `question`, and `noul` is a *wire* type: the kernel
  takes `choice`, `bool`, `score`, `box` only. Ask `bool` for a yes/no probability.
- **`b.drain()` is a coroutine**, yielding `(key, JudgmentItem)` read by attribute (`item.ok`,
  `item.answers`), never as a dict.
- **Retries are narrow**: 10 s fixed per attempt, `4xx` never retried by `NativeJudge`, one extra
  retry from `judge_batch`.
- **Picture routing needs a restart.** Adding `input: [text, image]` to the judge row in models.yml
  moves picture questions off `modelRoles.vision` only for sessions started afterwards.
- **`429` at 4-wide means big states**, not too many requests: 21-24 KB `find` passage batches while
  the engine is busy draw instant `429`s and are retried — latency, not lost work.
- **Four native judge APIs only** (`typesafe`, `openrouter-decisions`, `openai-decisions`,
  `workers-ai-systemone`); an extension-registered api gets a prompted chat judge.

## Where things are

- Envelope, question types, image rules, retries: `skill://systemone-judge/references/wire-contract.md`
- The single-lane alternative (`/v1/jevset`, `/v1/jevask`, image variants):
  `skill://systemone-judge/references/jev-daemon.md`
- Dated measurements behind the tables above:
  `~/Documents/Sessions/omp/stencil-tests/source/judge-ops-log.md`
- Ranking on this adapter: skill `stencil-rank`
