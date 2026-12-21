# System One wire contract (`api: typesafe`)

`POST {baseUrl}/v1/systemone`, `Authorization: Bearer <apiKey>`, `Content-Type: application/json`.
`apiKey` in models.yml outranks a stored login key; `omp login typesafe` only validates
`{TYPESAFE_BASE_URL}/v1/models`, so any non-empty key passes a keyless local adapter.

## Request body

- Text: `{model, state, questions}`. With pictures: the same plus top-level `assets` and header
  `TypeSafe-Danger-Zone-Images: true`.
- `state` may be a string, array or object. Image references are injected automatically: object root
  gains `__omp_judgment_images` (suffix `_1`, `_2` on collision), array root gets the refs appended,
  string root becomes `[original, ...refs]`.
- Question member is **`instructions`**. Wire types:
  - `noul` — `{type:"noul", instructions, criteria?:{true:…, false:…}}`, a yes/no probability
  - `choice` — `{type:"choice", instructions, criteria:{label: rubric|null}}`
  - `score` — `{type:"score", instructions, criteria:[lowest … highest]}`
  - `box` — `{type:"box", instructions}`, four independently scored grid coordinates, optional
    `criteria` with `step` and `aggregate`; exists only where a picture is attached
- The kernel (`judge`, `judge_batch`) accepts `choice`, `bool`, `score`, `box`. `noul` is a wire name;
  asking it in the kernel raises `type must be "choice", "bool", "score", or "box"`. A `bool` question
  answers `{"type":"bool","bool":P}` with P a float.

## Answer envelope

Per question id, matched to the question type or the client errors `envelope`:

```
noul   {"type":"noul","noul":P}
choice {"type":"choice","choice":…,"probabilities":{…},"confidence":…}
score  {"type":"score","score":…,"probabilities":[…],"confidence":…}
```

Optional `refused: ["<qid>"]` marks content-blocked answers. The narrow alternative path validates
this envelope strictly (distribution sums, choice/distribution agreement, type match); omp's own
decode is looser.

## Images

- Both member names work: `assets` (omp's — `{uuid: {type:"image", format:"png"|"jpeg",
  data_base64}}`) and `images: ["<local path>"]`. Costs ~1,050 input tokens for a 984×984 png.
- Rules, each with its own rejection: every pixel side inside **280..1568**
  (`400 image dimensions must be 280..1568`); every `assets` entry must be referenced from `state`
  (`400 unused image reference` — omp's injection satisfies this); `assets` XOR `images`
  (`400 send either assets or images, not both`); ≤8 sources per request (local path, `data:` or
  `http(s)`); `box` refused without a picture. Sources are encoded once inside the reused prefix, so
  re-asking over the same picture stays cheap.
- The server must be started with `--vision`. `/v1/decision` contexts are text only: `images` and
  `assets` → `400 decision: unsupported members [...]`, and a `{"text":…, "images":[…]}` context
  object → `400 context: expected text`.
- `read <image>?q=` never uses the judge role (`utils/image-question.ts` resolves
  `@vision`/`@default`/active model).

## Timeouts, retries, splitting

- 10 s per attempt, fixed and not YAML-settable.
- `4xx` is **not** retried inside `NativeJudge`; only transport errors retry (3 attempts);
  `judge_batch` adds one retry. A native-only judge raises rather than falling back.
- A declared `judgment-questions-max` splits one judgment into several POSTs that share `state` and
  `assets`, dispatched 4-wide and merged.
- Identical `state` + `questions` replay from a warm cache in ~0 s.

## Alternative dialect

`api: openrouter-decisions` posts to `{baseUrl}/decisions`: pictures are appended to `state` as
`image_url` data URLs, there is no `assets` member.
