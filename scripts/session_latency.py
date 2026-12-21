#!/usr/bin/env python3
"""Split omp's journaled Spotlight records into their real populations -> data/latency_session*.json.

Field semantics, settled 2026-12-21 against the docs and the rows themselves:

- `omp://settings.md:1340` defines the record shape: `spotlight:shape` carries
  `{toolCallId, tool, steps, inChars, outChars, inTokens, outTokens, plainChars, plainTokens, ms,
  spotlight:{calls, failures, failureCauses?, ms, tokens, costUsd}, stats, holdout?, scoreFree?, error?}`.
- Outer `ms` is the whole shaping step. The sub-object `ms` is the time of the Spotlight calls.
  Measured correspondence over 18 successful rankings: they agree within 5 ms (9,984 vs 9,978;
  4,582 vs 4,572), so the outer field does include the round trip.
- The sub-object `ms` is 0 exactly when every attempt failed, so `calls > 0` alone is not a
  latency population: a `no_credential` rejection returns in 2-19 ms. Read `failures` /
  `failureCauses` first.
- `inTokens` / `outTokens` / `plainTokens` are per-record sizes (what shaping read, what the model
  got, the plain result), not cumulative counters. `costUsd` is 0 on a local adapter that sends no
  `stencil-cost-usd` header.

Run:  python3 scripts/session_latency.py [glob ...]     (default: all sessions)
"""
import json, os, glob, sys, collections

DEFAULT = os.path.expanduser("~/.omp/agent/sessions/*/*.jsonl")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")


def pct(v, q):
    v = sorted(v)
    return v[max(0, min(len(v) - 1, int(q * len(v)) - 1))]


def sub(d):
    return d.get("spotlight") or {}


def main():
    files = sys.argv[1:] or glob.glob(DEFAULT)
    rows, config = [], None
    for f in files:
        for line in open(f):
            if '"spotlight:' not in line:
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            ct, d = e.get("customType", ""), e.get("data") or {}
            if ct == "spotlight:session":
                config = d
                continue
            if not ct.startswith("spotlight:") or "ms" not in d:
                continue
            s = sub(d)
            rows.append({"kind": ct, "tool": d.get("tool"), "steps": d.get("steps"),
                         "session": os.path.basename(os.path.dirname(f)),
                         "ms_step": d["ms"], "calls": s.get("calls"), "failures": s.get("failures"),
                         "failure_causes": s.get("failureCauses"), "ms_calls": s.get("ms"),
                         "tokens_sent": s.get("tokens"), "cost_usd": s.get("costUsd"),
                         "in_tokens": d.get("inTokens"), "out_tokens": d.get("outTokens"),
                         "plain_tokens": d.get("plainTokens"), "score_free": d.get("scoreFree"),
                         "holdout": d.get("holdout")})
    json.dump({"note": "every journaled Spotlight record, fields as written by omp",
               "config_last_session_seen": config, "n": len(rows), "rows": rows},
              open(os.path.join(DATA, "latency_session.json"), "w"), indent=1)

    good = [r for r in rows if (r["calls"] or 0) > 0 and not r["failures"] and (r["ms_calls"] or 0) > 0]
    bad = [r for r in rows if (r["calls"] or 0) > 0 and r["failures"]]
    none = [r for r in rows if not (r["calls"] or 0)]
    print(f"{len(rows)} records from {len(files)} files; config of the last session seen: {config}")
    print(f"successful rankings {len(good)} | failed attempts {len(bad)} | no Spotlight call {len(none)}")

    def show(label, v, key):
        if not v:
            return
        vals = [key(r) for r in v]
        tail = "  (indicative only, n<50)" if len(v) < 50 else ""
        print(f"  {label:44s} n={len(vals):3d} p50={pct(vals,.5):7.0f} p90={pct(vals,.9):7.0f} "
              f"min={min(vals):6.0f} max={max(vals):7.0f} ms{tail}")

    print("\nranking round trip (spotlight.ms, successes only):")
    show("all", good, lambda r: r["ms_calls"])
    show("ordinary sessions (not the arm replays)", [r for r in good if r["session"] != "-tmp-bl-load"], lambda r: r["ms_calls"])
    show("arm-replay sessions, engine saturated", [r for r in good if r["session"] == "-tmp-bl-load"], lambda r: r["ms_calls"])
    for lo, hi in ((0, 3000), (3000, 12000), (12000, 10 ** 9)):
        show(f"tokens sent {lo}-{hi if hi < 10**8 else 'inf'}",
             [r for r in good if lo <= (r["tokens_sent"] or 0) < hi], lambda r: r["ms_calls"])
    show("same rows, outer step ms (agrees within 5 ms)", good, lambda r: r["ms_step"])

    print("\nfailed attempts (outer ms is a rejection path, not a ranking):")
    causes = collections.Counter()
    for r in bad:
        for k, v in (r["failure_causes"] or {}).items():
            causes[str(k)] += v
    print(f"  causes: {dict(causes.most_common())}")
    show("outer ms", bad, lambda r: r["ms_step"])
    show("no-call shapings (rules, holdout, plain-cap)", none, lambda r: r["ms_step"])

    json.dump({"note": "the journaled successful rankings, timed by spotlight.ms",
               "n": len(good), "rows": good}, open(os.path.join(DATA, "latency_session_rankings.json"), "w"), indent=1)
    print("\nwrote data/latency_session.json and data/latency_session_rankings.json")


if __name__ == "__main__":
    main()
