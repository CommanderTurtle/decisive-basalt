# System One on Basalt

`POST /v1/systemone` evaluates named questions against one shared `state`. Basalt uses the
[System One request format](https://docs.typesafe.ai/api/system-one) with your local Qwen4Exp
pack. [Enable Jev](../decisions.md#quick-start) before trying the examples.

- [Request and reply](#request-and-reply) · [Structured state](#structured-state)
- [Noul](#noul) · [Choice](#choice) · [Score](#score) · [Box](#box)
- [Confidence and routing](#confidence-and-routing) · [Speech](#speech) · [Images](#images) · [Limits](#limits)
- [Settings](../decisions.md#runtime-and-settings) · [HTTP errors](../decisions.md#limits-and-http-errors) · [Status](../decisions.md#status-and-controls)

## Request and reply

Ask questions together when they share input. They do **not** receive each other's answers.
If a follow-up needs a previous result, make another request with that result in its state.
The server always uses exhaustive tree scoring here. For a list of text contexts, a numeric grid
or explicit caching and mode settings, use [finite fields](../decisions.md#finite-fields).

<details open>
<summary>Ask three questions about one support ticket</summary>

```sh
curl -sS http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "jev-latest",
    "state": {"message": "My card was charged twice for order 47.", "channel": "email"},
    "questions": {
      "in_scope": {"type": "noul", "instructions": "Is this about a purchase?"},
      "team": {
        "type": "choice",
        "instructions": "Which team handles this issue?",
        "criteria": {"billing": "Payments and refunds", "shipping": "Delivery and tracking"}
      },
      "impact": {
        "type": "score",
        "instructions": "How strongly is the customer affected?",
        "criteria": ["Information only", "Inconvenience", "Loss of money or access"]
      }
    }
  }'
```

An illustrative reply (model name, token count and probabilities will vary):

```json
{
  "model": "triage",
  "answers": {
    "in_scope": {"type": "noul", "noul": 0.92},
    "team": {
      "type": "choice", "choice": "billing", "confidence": 0.6,
      "probabilities": {"billing": 0.8, "shipping": 0.2}
    },
    "impact": {
      "type": "score", "score": 1.6, "confidence": 0.4,
      "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
      "legend": {"0": "Information only", "1": "Inconvenience", "2": "Loss of money or access"}
    }
  },
  "usage": {"input_tokens": 450, "output_tokens": 0}
}
```

`answers.team.choice` is the selected key. Use it to look up `answers.team.probabilities.billing`.
The score is an expected level: `0 × 0.1 + 1 × 0.2 + 2 × 0.7 = 1.6`.

</details>

### Choosing a model and response shape

With one model, `"model": "jev-latest"` selects it. With several, use a name or alias from
`GET /v1/models`. Omitting `model` selects the first model. The reply names the model that answered.

| Request | Reply |
| --- | --- |
| Contains `assets` or names `jev-latest` | SDK shape: `model`, `answers`, `usage`. |
| No `assets`, model omitted or named locally | Also includes [`execution` and `timings`](../decisions.md#mode-and-caching), Noul `confidence` and Box `aggregate` and `edges`. |

`usage.input_tokens` includes repeated visits to shared prefixes. `usage.output_tokens` is always 0.
This is local input work, not a hosted token bill. The examples use HTTP so they need no SDK.
For a [TypeSafe client](https://docs.typesafe.ai/sdk), set the API root to the local origin
(`http://127.0.0.1:8080`, without `/v1`). Supply a local key if the client requires one;
use the configured Basalt key when authentication is enabled.

## Structured state

Use the top-level `state` for facts shared across questions. It is required and may be a string,
object, array or `null`. Each question accepts `type`, optional `instructions` and type-specific
`criteria`. Instructions and individual descriptions or levels accept the same shapes as state.
Nested values can include numbers and booleans. The question ID is a response key, not part
of the model input. Put the actual task in the instructions, not the ID.

<details>
<summary>Compare a record with a policy using structured criteria</summary>

```json
{
  "state": {"item": {"opened": false, "age_days": 12}, "policy": {"return_days": 30}},
  "questions": {
    "returnable": {
      "type": "noul",
      "instructions": {"task": "Is the item eligible for a return?", "use": "policy"},
      "criteria": {
        "true": ["Within the return window", "Unopened"],
        "false": "Either condition fails"
      }
    }
  }
}
```

For a rule this simple, implement the decision in code when possible. Structured criteria
are useful when the model must interpret a free-text note alongside those facts.

</details>

## Noul

Use `"type": "noul"` for a yes/no judgment. Optional `criteria` can describe `"true"` and
`"false"`. Read `noul` as **P(true)**. A value near zero is a strong negative answer,
not an uncertain one. The local-only `confidence` repeats `noul`, even when the answer leans no.

## Choice

Use `"type": "choice"` with a `criteria` object. Each key is a possible answer; its value
describes when that label applies. `choice` is the most probable key. `probabilities` includes
every key and sums to one. The model must pick one, so include an explicit “other” option
or ask a companion Noul about whether any option fits.

## Score

Use `"type": "score"` with a `criteria` array ordered from low to high. Levels start at 0.
`legend` maps stringified indices to the original criteria, and `probabilities` uses the same keys.
`score` can fall between levels. To check a particular level, inspect its probability:
a 50/50 split between levels 0 and 2 also gives a score of 1.

## Confidence and routing

Probabilities are conditional on the offered alternatives. They are not calibrated guarantees
of correctness. Choose thresholds against examples from your application and keep the fallback in code.

- **Choice:** with `n` options and winning probability `p`, confidence is `(n × p − 1) / (n − 1)`.
  For two choices at 0.8 and 0.2, that is 0.6. Confidence adds no independent evidence for fixed `n`.
- **Score:** take the expected absolute distance from the most likely level. Divide it by
  `floor(n²/4) / n`, subtract from 1 and floor at 0. The example's distance is 0.4; confidence is 0.4.
- A one-option Choice or one-level Score has confidence 1 and costs no scoring row.
  The one-level Score is 0.

<details>
<summary>Python: send a ticket to review if it falls outside both queues</summary>

The cutoffs below illustrate the control flow; they are not defaults.

```python
import json
from urllib.request import Request, urlopen

body = {
    "state": "Can you change the delivery address before dispatch?",
    "questions": {
        "fits": {"type": "noul", "instructions": "Is this about payment or shipping?"},
        "team": {"type": "choice", "instructions": "Choose a team.",
                 "criteria": {"billing": "Payments", "shipping": "Delivery"}}
    }
}
request = Request("http://127.0.0.1:8080/v1/systemone", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=310) as response:
    answers = json.load(response)["answers"]
team = answers["team"]
route = "review"
if answers["fits"]["noul"] >= 0.9 and team["confidence"] >= 0.7:
    route = team["choice"]
print(route)
```

</details>

## Box

A `box` returns `left` and `right` as fractions of width, `top` and `bottom` as fractions of
height. The origin is the top left. Multiply by the corresponding image dimension to get
pixel coordinates. The model returns a location even for an absent object. Pair it with
a Noul that checks visibility, and ignore the coordinates when the target is absent.

Each edge is scored independently on a 0..1 grid. Optional `criteria.step` defaults to
0.01 and must divide 1 exactly, with at most 255 grid points. `criteria.aggregate` can be:

- `mode` (default): the most probable coordinate.
- `mean`: expected coordinate, snapped to the nearest grid point.
- `median`: first coordinate with cumulative probability at least 0.5.

Basalt sorts each pair to avoid inverted boxes. Confidence is the lowest of the four edge
confidences, computed like a Score on the coordinate grid. In the local reply, `edges` gives
each edge's peak `probability`, `modal`, `mean` and `median`, plus `moved` if sorting changed it.

## Speech

With a speech projector, put a named audio reference in `state`. Basalt transcribes each clip
once before scoring all questions. See [speech assets](../../audio.md#speech-assets-for-jev-and-spotlight)
for the JSON form, limits and an example. Image assets use the separate path below.

## Images

Use a vision-capable pack with [vision enabled](../../running.md#vision---vision), for example
`bin/basalt serve model.basalt --jev 1 --vision dynamic`. Choose **one** image transport:

| Field | Source | Placement |
| --- | --- | --- |
| `assets` | Multipart file or base64 bytes. Send `TypeSafe-Danger-Zone-Images: true`. | Reference in any state string value, instructions or criterion description. |
| `images` | Basalt image sources using the [chat source policy](../image-sources.md). | Before the state text, visible to every question. |

<details>
<summary>Multipart: check whether Save is visible and locate it</summary>

Replace `screen.png` with your screenshot. The first part must be `request` with JSON content.
Each file part belongs to one asset. Its part name (`upload`) and the reference in the state
(`#screen-47`) are different identifiers.

```sh
curl -sS http://127.0.0.1:8080/v1/systemone \
  -H 'TypeSafe-Danger-Zone-Images: true' \
  -F 'request={"state":{"screen":"#screen-47"},"assets":{"#screen-47":{"type":"image","part":"upload"}},"questions":{"visible":{"type":"noul","instructions":"Is there a Save button?"},"save":{"type":"box","instructions":"Locate the Save button."}}};type=application/json' \
  -F 'upload=@screen.png;type=image/png'
```

Read `answers.visible.noul` before using `answers.save.box`.
The reply has no `edges` because `assets` selects the SDK shape.

</details>

<details>
<summary>Python: put a base64 image in just one question</summary>

Use standard padded base64 with no `data:` prefix. Set `format` to `png`, `jpg` or `jpeg` to
match the file. Only `visible` sees the image; `mentions_save` is text-only.

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

data = base64.b64encode(Path("screen.png").read_bytes()).decode("ascii")
body = {
    "state": "The user says Save disappeared.",
    "assets": {"#screen-47": {"type": "image", "format": "png", "data_base64": data}},
    "questions": {
        "visible": {"type": "noul", "instructions": "Can you see Save in #screen-47?"},
        "mentions_save": {"type": "noul", "instructions": "Does the report mention Save?"}
    }
}
request = Request("http://127.0.0.1:8080/v1/systemone", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json", "TypeSafe-Danger-Zone-Images": "true"})
with urlopen(request, timeout=310) as response:
    print(json.load(response)["answers"])
```

</details>

<details>
<summary>Basalt image sources: request the local edge diagnostics</summary>

This `/v1/systemone` body refers to a path **on the server**. A `data:` URL or an allowed
HTTP(S) URL also works. The `--image-dir` and `--image-url-host` settings govern remote callers.
The local `images` form does not require the asset opt-in header.

```json
{
  "state": "Document editor",
  "images": ["screen.png"],
  "questions": {
    "save": {"type": "box", "instructions": "Locate Save.", "criteria": {"step": 0.05, "aggregate": "median"}}
  }
}
```

Compare `answers.save.edges.left.modal` with `answers.save.box.left` to see how the chosen
estimate and sorting affected that edge. The picture is encoded once for the request.

</details>

## Limits

- **Questions:** 1..32. Each Choice takes 1..255 named criteria, each Score 1..10 levels.
  State and compiled questions together fit in 1 MiB. A Box compiles to four edge questions.
- **Image assets:** 1..8 still PNG or JPEG images, 280..1568 pixels per side, at most 16 MiB each.
  Use unique, nonblank reference strings of at most 1024 UTF-8 bytes. Every asset must be referenced.
  Matching is literal, including inside longer strings, but skips object keys.
- **Placement:** at most eight image occurrences per question including state. An image in the state
  reaches all questions. A Box must see an image in its own state or instructions. Repeated mentions
  count toward the 32 MiB expanded request budget including text. A local `images` list takes up to eight sources.
- **Transport:** see [body limits and errors](../decisions.md#limits-and-http-errors).
  Hosted [image conventions](https://docs.typesafe.ai/images) describe the wire format;
  the limits and scoring behavior above are Basalt's.
