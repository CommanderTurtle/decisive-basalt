# Judge adapter operations log (dated measurements dropped from the slimmed skill)

Parked 2026-12-21 while rewriting `~/.omp/agent/skills/systemone-judge/SKILL.md` from 22.6 KB to a
lightweight skill. These are evidence with dates and conditions, so they live here rather than in
the skill body. Adapter: Jev inside basalt, `http://localhost:8000`, model
`Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE`.

## Throughput history

2026-11-05, pre-parallel-2 build (superseded by the parallel-2 numbers in the skill, which are
~35% slower per shape because they run on 2 lanes):

| shape | rate |
| --- | --- |
| 1 decision/request, serialized, one-line instruction | 11.2 decisions/s (0.16 s/req) |
| 4 decisions bundled in one request, serialized | 21.2 decisions/s (5.4 req/s) |
| 1 decision/request, 4-wide | 18.6 decisions/s |
| 5-criterion rubric + file metadata, 2 questions/req | 3.8 decisions/s (0.55 s/req) |
| 8-wide, 23-wide | no better than serialized; 23-wide → `429 server_overloaded` (~1 per 23 requests) |

2026-12-20, the big-state `429` effect: `find`'s 21-24 KB passage batches, dispatched 4-wide while a
1,849-item Spotlight ranking held the engine, drew 14/86 and 23/41 instant `429`s. All were retried,
so the cost was latency, not correctness.

2026-12-20, lane introspection: on the v1 PR build `/v1/models` carries **no** `basalt.slots` member
— rows are only `id`, `object`, `status`, `meta.n_ctx`, `architecture`. Read lanes from
`~/basalt/basalt-pr/basalt-config.json` (`"parallel": 2`, `"jev": 2`) or from
`/proc/<pid>/cmdline` for `pgrep -f 'basalt --serve'` (`--batch 2 --jev 2`).

## Narrow path: the firebending buffer daemon

`~/Documents/Dev/firebending`, `http://127.0.0.1:5199`.

- 2026-11-05: 2 bundled decisions over one state = 1.19 s; framework draft = 5.7 s.
- Its inference lane is 1-wide: 5 parallel `/v1/jevask` calls → one 200, four `429 Retry-After: 1`.
- `?batch=1` with a JSON array of 1-32 states asks them sequentially inside one hold (cap 256
  decisions = states × questions): 3 states × 2 questions = 1.94 s, against 1.38 s for 3 separate
  asks. So batching buys one round trip, one deadline, no caller-side 429, and per-state partial
  results (a failed state prints `Error: <verbatim reason>`; `502` only when every state failed) —
  it is ergonomics, not throughput.
- 2026-11-05: the jevset prompt now forbids meta questions (self-confidence, ambiguity); live drafts
  dropped from 3 questions to the 2 asked.
- 2026-11-10: `/v1/jevsetimage` (where-ask) draft + literal `Y` + answer ≈ 3.4 s; a `box` answer
  arrives as `top/bottom/left/right … as mode` with per-edge confidence. A hand-edited framework
  body carrying `questions` is stored as the draft with no model call. The daemon, never the model,
  writes the framework's `images`.

## Picture rules, with the measurements behind them

- 2026-12-20: a 984×984 png costs 1,058 input tokens as `assets`; the same picture as
  `images: ["<path>"]` costs 1,044 tokens; a 425×943 screenshot answered `noul` 0.64.
- The old blocker `400 systemone: unsupported members ['assets']` is gone — the adapter answers both
  names.
- Dimension rule: a raw 3838×2158 screenshot → `400 image dimensions must be 280..1568`. omp's own
  screenshots pass because `images.noAutoResize: false` (default) caps the long side at 1568.
- `/v1/decision` stays text-only: `images` and `assets` both → `400 decision: unsupported members
  [...]`, and a `{"text": …, "images": […]}` context object → `400 context: expected text`.

## models.yml capability flip

Declaring the judge `input: [text, image]` routes picture questions to the native judge instead of
`modelRoles.vision`. Attributed, not inferred: in a session started **after** the flip,
`judge_batch(..., images={...}).status()["model"]` returns `systemone-local/Qwen3.8-…`; in a session
started **before** it the same call still resolved to `vllm/Qwen3.8-…` (measured twice). Restart omp
after the edit or the flip does nothing for running sessions. The native-only tail means these
failures raise instead of falling back, so a 400 from the rules above is loud.

## Related records

- Spotlight ranking label passes and their disagreements: `ranking-quality-log.md`.
- `/v1/spotlight` wire contract, status semantics and live captures: `api-contract.md`.
