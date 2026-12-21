# The narrow path: firebending's buffer daemon

`~/Documents/Dev/firebending`, `http://127.0.0.1:5199`. Use it when you want strict answer-envelope
validation (distribution sums, choice/distribution agreement, type match) rather than omp's looser
decode, or when a drafted question framework is worth reusing across many states.

| route | what it does |
| --- | --- |
| `POST /v1/jevset` | drafts a question framework against one state; activate by replying with a literal `Y` |
| `POST /v1/jevask` | answers states against the activated framework |
| `POST /v1/jevsetimage` | same draft step against a picture: `?image=<path | data: URL | latest>` where `latest` is the newest file under `Daemon:ImageDirectory` (default `~/Pictures`), or post bytes with `?message=` |
| `POST /v1/jevaskimage` | answers one state through the activated framework with the request's picture replacing the framework's; stateless, nothing retained |

## Constraints that decide the design

- **The inference lane is 1-wide.** Five parallel `/v1/jevask` calls give one `200` and four
  `429 Retry-After: 1`. Widen the framework, not the fan-out.
- `?batch=1` with a JSON array of 1-32 states asks them sequentially inside one hold (cap 256
  decisions = states × questions). It buys one round trip, one deadline, no caller-side `429`, and
  per-state partial results — a failed state prints `Error: <verbatim reason>`, and `502` appears
  only when every state failed. It is ergonomics, not throughput.
- Question types are gated by route: `/v1/jevset` drafts `noul` / `choice` / `score`; `box` exists
  only where a picture is attached. The daemon, never the model, writes the framework's `images`.
- A hand-edited framework (a JSON body carrying `questions`) is stored as the draft with **no model
  call** — cheap way to pin exact rubrics.
- The jevset prompt forbids meta questions (self-confidence, ambiguity), so drafts contain the
  questions you asked for and no more.

## Timings, with dates

- 2026-11-05: 2 bundled decisions over one state 1.19 s; framework draft 5.7 s; `?batch=1` 3 states ×
  2 questions 1.94 s against 1.38 s for 3 separate asks.
- 2026-11-10: `/v1/jevsetimage` where-ask draft + `Y` + answer ≈ 3.4 s; `box` answered as
  `top/bottom/left/right … as mode` with per-edge confidence.

More dated measurements behind the judge skill's summary tables:
`~/Documents/Sessions/omp/stencil-tests/source/judge-ops-log.md`.
