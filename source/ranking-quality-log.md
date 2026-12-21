# Ranking-quality measurement log (archived from the systemone-judge skill)

Verbatim record of the two label passes the README summarises: the 9-case synthetic-intent
corpus (2026-12-20) and the 21-case real corpus (2026-12-21), with their controls and the
per-corpus disagreements the slimmed skill no longer carries. Extracted 2026-12-21 from the
superseded `~/.omp/agent/skills/systemone-judge/SKILL.md`, starting at its Quality heading; the
wire-contract sentences that used to precede it live in `api-contract.md`. Latency rows from the
same superseded section are quoted in README.md § Conditions and spread.

---

- Quality (2026-12-20: 13 captures from `~/basalt/basalt-pr` plus `ps`/`du`/pytest, 548 lines each
  judged line-by-line by this same judge as a `bool` question; 9 cases kept — positives between 5
  and 60 percent of the lines. Dropped: `du`/`git show`/`read-sophon` as over-positive, `grep-serve`
  as near-degenerate (25/27), `dmesg` and two greps as empty captures.) **The rubric decides the
  winner, not the readout.** Loose rubric ("states / locates / quantifies the answer"): BM25 on the
  intent 0.681, attention `max` 0.649, head+tail 0.560 — 0.642 / 0.605 / 0.506 once the single-needle
  `git-log` case is excluded. Tight rubric ("the specific line the answer would cite", 1-2 positives
  per case): attention 0.641, BM25 0.556. Paired per-case differences settle it: over the 8
  non-tied loose cases d = AUC(BM25) − AUC(attention `max`) is mean **+0.037**, 95% paired bootstrap
  CI [−0.12, +0.17], sign test p=0.29, exact Wilcoxon p=0.74 (BM25 ahead on 6, attention on 2);
  tight labels give 3-3-2, d −0.074, CI [−0.24, +0.08]. **That corpus had paraphrased, intent-shaped queries and mostly diffuse relevance. The 21-case real corpus below
  gives the opposite sign (readout +0.055 vs BM25 +0.037 here); neither clears significance, so the
  durable statement is that the sign of d tracks case mix, estimand and label rubric — no ordering is
  established.** AUC remains the wrong lens for `files`, where Top-k of the one true path is what
  matters (next section).
  Depth
  barely moves it (`low` 0.584, `med` 0.593, `high` 0.599, `max` 0.606 loose) and probe wording does
  not either (0.569 with omp's trailing backtick, 0.535 plain `: `, 0.543 quoted intent). A rank
  blend of the two scorers reached 0.692-0.727, but its weight was swept on the same 9 cases and it
  won on only 3 — a hypothesis that needs a held-out or hand-labelled corpus, not a result. What is
  stable under both rubrics: **rank-1 is a structural line, not the answer** (`## Readout`,
  `#include "spotlight.hpp"`, `}`, `serve/api/__init__.py`, all at judge P ≤ 0.07). The length prior
  explains only part of it: Spearman(score, item length) = −0.22 on average, and padding every item
  to equal token length lifts AUC by just +0.03 to +0.10 (`max`: 0.52→0.60, 0.55→0.65, 0.61→0.64)
  while rank-1 stays a non-answer line. Label caveat: the judge and the readout are the same weights,
  so these are relative orderings, not blog-comparable absolute AUC.
- Real-corpus quality (2026-12-21: 21 of my own sessions' tool results — 4,200 usable lines, 1,199
  positives — every line judged `bool`, intents taken from the agent-written `i` labels, so far less
  lexical echo than synthetic queries; 4,400/4,400 judged, 0 failures). Loose rubric mean AUC:
  readout `low` 0.598 / `med` 0.614 / **`high` 0.621** / `max` 0.613, BM25 0.566, head+tail 0.581;
  recall@25% of chars 0.45-0.46 vs 0.389 / 0.366. Paired d(readout@high − BM25) **+0.055**, 95%
  paired bootstrap CI [−0.04, +0.16], 13/21 wins, sign-test p=0.38. **The pooled (pair-weighted) AUC
  reverses it: BM25 0.576 > readout@high 0.521 > head+tail 0.517**, because dense outputs dominate the
  pairs. Tight rubric on 8 stratified cases (126 positives): mean-of-cases readout 0.821 vs BM25 0.669
  (d +0.152, CI [−0.14, +0.44]) but pooled BM25 0.871 vs readout 0.605. Estimator note: ties get 0.5
  credit (constant score → AUC 0.500), and BM25's tie mass is 0.83 (0.63 tight) vs ~0 for the readout,
  so its per-case AUC rests on few informative pairs.
- **Two controls that matter more than those AUCs.** (1) BM25 here is **pure lexical echo**: strip the
  intent's own tokens from the items and its per-case AUC is exactly **0.500 in all 21 cases**;
  Spearman(share of positives containing an intent token, BM25 AUC) = **+0.85**. Its dense-case edge is
  label wording, not capability. (2) **Document order is a strong baseline**: all-tied scores give MRR
  0.102 loose / 0.230 tight — beating the readout's 0.097 / 0.199 — and recall@25%-of-chars 0.437 /
  0.603 vs readout 0.454 / 0.745, because the first needed line usually sits near the top. The
  readout's one consistent win is **recall under a char budget** (+4% relative over document order
  loose, +24% tight), which is the metric shaping actually optimizes.
- **Relevance density predicts the winner**: Spearman(density, readout advantage over BM25) =
  **−0.59**. ≤12 relevant of 200: readout 0.855 vs BM25 0.547 (5/5 wins); mixed 0.689 vs 0.566
  (4/5); >60 relevant of 200: 0.484 vs 0.575 (4/11). Tight rubric on 8 stratified cases (126
  positives): readout 0.821, BM25 0.669, head+tail 0.696, d **+0.152** (CI [−0.14, +0.44]). Rubric
  choice flips individual cases (`bash5`: −0.26 loose, 98 positives → +0.65 tight, 1 positive). So
  the readout earns its prefill on **needle-shaped** rankings only. On dense outputs BM25 matches or
  beats it, but only where the labelled lines echo the intent's own tokens (de-echo control above), so
  `find.scoring: "bm25"` stays the right default there.
- Depth is **not** established: mean-of-cases AUC peaks at `high` on this corpus (0.621 vs `max` 0.613),
  peaked at `max` on the 9-case synthetic one, and tight-rubric MRR peaks at `low` (0.276). Keep
  `spotlight.thinking: "high"` on cost grounds (28 vs 36 layers), not as a quality claim. Absolute
  levels are not blog-comparable (their 192-output corpus, hosted Whiskers, their rubric), so the
  0.721-0.765 numbers are neither confirmed nor refuted here. Settling the ranking question needs hand
  labels, not more judge passes — and any rerun must include BM25-with-echo **and** document order.


### Find ranking: what is decisive (measured 2026-12-20)

`find` sends **paths only**, so judge it by the rank of the one true file, not by AUC.

| pool | query style | readout rank of truth | BM25 rank | verdict |
| --- | --- | --- | --- | --- |
| 827 repo paths | intent echoes the filename (6 queries) | 27, 36, 41, 43, 50, 126 at `max` — never Top-10 | **1, 1, 1, 1, 1, 3** | lexical wins outright |
| 827 repo paths | paraphrase, zero token overlap (6) | 54-666, median ≈ 310 (37th percentile) | 22-807 | coin flip, nothing decisive |
| 22,886 paths / 583,596 tok / 72 windows | intent echoes the filename | **29** | – | not Top-10 |
| 22,886 | paraphrase | 277-293 | – | nothing |

Through the real client, `spotlight:find` on 847 candidates: `spotlightMs: 4593`,
`judgeRequests: 6`, `judgeRequestsSaved: 2`, `elapsedMs: 20003` (that 20.0 s is the find ranking
*stage* deadline, not the model call), `hits: 0`, and the true file absent from the 20 surfaced
paths — the surfaced list is `AGENTS.md`, `CONTRIBUTING.md`, `README.md`, `requirements.txt`, test
files: the same structural-line signature as line ranking. The dead-spotlight control ranked only
100 candidates (`spotlightError: ECONNREFUSED`, `ranker: judge`), also `hits: 0`, so spotlight's
one clear advantage today is coverage (847 candidates vs 100), not accuracy.

Budget rules on this box: 7,742 tokens → 0.53 s (`med`), 0.88 s (`max`); 583,596 tokens → 39.8 s
(`med`) ≈ **14.7k tok/s**, so `timeoutMs: 12000` only covers ~176k tokens (~6-7k paths) with the
engine to itself. One concurrent chat inflates a 0.53 s ranking to 1.64 s, three to 2.20 s (3-4×);
and one 585k-token ranking **held the engine 95.6 s** against a waiting chat completion. 8
concurrent rankings → all 200, wall 4.26 s: `parallel: 2` queues, it never sheds with 429. So keep
`find` candidate pools under ~2-3k paths, and treat `files` as a lexical-first job (term-overlap
prior, readout as tiebreak) until its rank-1 behaviour is fixed — on line/doc items the readout is
already at parity with BM25, which is where it is worth running.

## Bench pattern that worked

One batch item per item-to-classify, top-level choice plus a gated subtype in the same call:

```python
b = judge_batch({name: {"filename": name, "extension": ext, "bytes": size, "mime_type": mime}, ...},
                {"category":     {"type": "choice", "instructions": "...", "criteria": {...5 labels...}},
                 "data_subtype": {"type": "choice", "instructions": "If data, document or webapp?",
                                  "criteria": {"document": "...", "webapp": "..."}}},
                concurrency=4, retries=1, min_ok=1, intent="Category bench")
while (items := await b.drain(timeout=120)):
    for key, item in items: ...   # item.ok -> item.answers
