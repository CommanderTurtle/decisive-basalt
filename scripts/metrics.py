#!/usr/bin/env python3
"""Recompute every number in README.md from data/*.json. No dependencies.

Run:  python3 scripts/metrics.py        # prints the tables, writes data/metrics.json

Inputs (all in data/, produced by the bench runs described in README.md):
  blscores3.json      cases: name, source, intent, items[]  +  scores per method
                      methods: low, med, high, max (dict with "scores"), bm25, headtail
  bllabels3.json      loose-rubric judgements, keys "<case>:<line>" -> probability
  bllabels_tight.json tight-rubric judgements, same keys, 8 selected cases
  arms.json           optional snapshot of the three workload-replay arms
"""
import json, os, re, statistics, random
from collections import Counter
from math import log, comb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
SEL = ["bash8", "bash17", "read11", "read13", "bash16", "bash2", "bash5", "bash14"]

STOP = set("""a an the and or but if then else while for to of in on at by with from as is are was
were be been being this that these those it its do does did not no yes i you he she we they them his
her our your their me him us what which who whom when where why how all any both each few more most
other some such nor own same so too very can will just should now also into about over under between
during before after above below once here there out up down off per via using use uses used get set
list show check""".split())


def toks(text):
    return [w for w in (x.lower() for x in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+", text))
            if len(w) > 1 and w not in STOP]


def keywords(intent):
    return [w for w in dict.fromkeys(x.lower() for x in re.findall(r"[A-Za-z0-9_]{3,}", intent or ""))
            if w not in STOP]


def bm25(query, docs, k1=1.5, b=0.75):
    n = len(docs)
    lengths = [len(d) for d in docs]
    avg = sum(lengths) / n if n else 1
    df = Counter()
    for d in docs:
        df.update(set(d))
    idf = {w: log(1 + (n - df[w] + .5) / (df[w] + .5)) for w in set(query)}
    out = []
    for d, ln in zip(docs, lengths):
        tf = Counter(d)
        s = 0.0
        for w in query:
            f = tf.get(w, 0)
            if f:
                s += idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * ln / avg))
        out.append(s)
    return out


def rank_stats(scores, y):
    """Mann-Whitney AUC with 0.5 tie credit, plus rank-of-hit statistics."""
    pos = [s for s, lab in zip(scores, y) if lab]
    neg = [s for s, lab in zip(scores, y) if not lab]
    if not pos or not neg:
        return None
    wins = ties = 0
    for p in pos:
        for q in neg:
            if p > q:
                wins += 1
            elif p == q:
                ties += 1
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    hits = [i + 1 for i, idx in enumerate(order) if y[idx]]
    pairs = [(s, i) for i, s in enumerate(scores)]
    dupes = Counter(s for s, _ in pairs)
    tie_mass = sum(c * (c - 1) for c in dupes.values() if c > 1) / (len(scores) * (len(scores) - 1))
    return {"auc": (wins + .5 * ties) / (len(pos) * len(neg)), "wins": wins, "ties": ties,
            "npos": len(pos), "nneg": len(neg), "mrr": statistics.mean(1 / r for r in hits),
            "first_hit": min(hits), "median_hit": statistics.median(hits), "tie_mass": tie_mass}


def recall_at_chars(scores, items, y, frac=0.25):
    budget = sum(len(x) for x in items) * frac
    used = got = 0
    for i in sorted(range(len(items)), key=lambda j: (-scores[j], j)):
        if used >= budget:
            break
        used += len(items[i])
        got += y[i]
    return got / sum(y) if sum(y) else None


def spearman(a, b):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0] * len(v)
        for p, i in enumerate(order):
            out[i] = p + 1
        return out
    x, y = ranks(a), ranks(b)
    n = len(a)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((p - mx) * (q - my) for p, q in zip(x, y))
    den = (sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)) ** .5
    return num / den if den else float("nan")


def sign_p(diffs):
    plus = sum(1 for d in diffs if d > 0)
    minus = sum(1 for d in diffs if d < 0)
    n = plus + minus
    if not n:
        return 1.0
    k = min(plus, minus)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load():
    d = json.load(open(os.path.join(DATA, "blscores3.json")))
    return d["cases"], d["res"]


def score_of(res, case, method):
    v = res[case][method]
    return v["scores"] if method in ("low", "med", "high", "max") else v


RANKED = ("low", "med", "high", "max", "bm25", "bm25_deecho", "headtail", "doc_order")


def evaluate(cases, res, labels, cases_to_use, kwm):
    """Per-case rows plus pooled aggregates for one rubric."""
    rows, pooled = [], {m: [0, 0, 0] for m in RANKED}
    for case in cases_to_use:
        c = cases[case]
        items = c["items"]
        n = len(items)
        y = [1 if labels.get(f"{case}:{i}", 0) >= 0.5 else 0 for i in range(n)]
        if not any(y) or sum(y) > .75 * n:
            continue
        kset = set(kwm[case])
        scores = {m: score_of(res, case, m) for m in ("low", "med", "high", "max", "bm25", "headtail")}
        scores["doc_order"] = [n - i for i in range(n)]
        scores["bm25_deecho"] = bm25(kwm[case], [[w for w in toks(it) if w not in kset] for it in items])
        row = {"case": case, "n": n, "positives": sum(y), "density": sum(y) / n,
               "echo": sum(1 for i in range(n) if y[i] and set(toks(items[i])) & kset) / sum(y)}
        for m, s in scores.items():
            z = rank_stats(s, y)
            if not z:
                continue
            row[m] = z["auc"]
            row[m + "_mrr"] = z["mrr"]
            row[m + "_first"] = z["first_hit"]
            row[m + "_tie"] = z["tie_mass"]
            row[m + "_rc"] = recall_at_chars(s, items, y)
            if m in pooled:
                pooled[m][0] += z["wins"]
                pooled[m][1] += z["ties"]
                pooled[m][2] += z["npos"] * z["nneg"]
        rows.append(row)
    agg = {m: (pooled[m][0] + .5 * pooled[m][1]) / pooled[m][2] for m in pooled if pooled[m][2]}
    return rows, agg


def paired(rows, a, b):
    diffs = [r[a] - r[b] for r in rows if r.get(a) is not None and r.get(b) is not None]
    random.seed(11)
    boot = sorted(statistics.mean([r[a] - r[b] for r in random.choices(rows, k=len(rows))])
                  for _ in range(20000))
    return {"mean": statistics.mean(diffs), "lo": boot[500], "hi": boot[min(19499, len(boot) - 1)],
            "wins": sum(1 for d in diffs if d > 0), "n": len(diffs), "sign_p": sign_p(diffs)}


def selftest():
    """Fail loudly if the estimators drift: this statistic changed sign twice during the runs."""
    y = [1, 1, 0, 0]
    assert abs(rank_stats([.9, .8, .2, .1], y)["auc"] - 1.0) < 1e-12, "perfect ranking must be 1.000"
    assert abs(rank_stats([.1, .2, .8, .9], y)["auc"] - 0.0) < 1e-12, "reversed ranking must be 0.000"
    assert abs(rank_stats([0.0] * 4, y)["auc"] - 0.5) < 1e-12, "constant score must be 0.500"
    assert abs(rank_stats([.5, .5, .5, .0], y)["auc"] - 0.75) < 1e-12, "ties must get 0.5 credit"
    return True


def main():
    selftest()
    case_list, res = load()
    cases = {c["name"]: c for c in case_list}
    kws = {nm: keywords(c["intent"]) for nm, c in cases.items()}
    loose = json.load(open(os.path.join(DATA, "bllabels3.json")))
    tight = json.load(open(os.path.join(DATA, "bllabels_tight.json")))
    methods = ["low", "med", "high", "max", "bm25", "bm25_deecho", "headtail", "doc_order"]

    out = {}
    for tag, labels, use in (("loose", loose, list(cases)), ("tight", tight, SEL)):
        rows, agg = evaluate(cases, res, labels, use, kws)
        if set(agg) != set(RANKED):
            raise SystemExit(f"pooled aggregation lost methods: {sorted(set(RANKED) - set(agg))}")
        d_hi_bm = paired(rows, "high", "bm25")
        out[tag] = {
            "cases": len(rows), "lines": sum(r["n"] for r in rows),
            "positives": sum(r["positives"] for r in rows),
            "mean_auc": {m: statistics.mean(r[m] for r in rows if r.get(m) is not None) for m in methods},
            "pooled_auc": agg,
            "mrr": {m: statistics.mean(r[m + "_mrr"] for r in rows if r.get(m + "_mrr") is not None) for m in methods},
            "recall25": {m: statistics.mean(r[m + "_rc"] for r in rows if r.get(m + "_rc") is not None) for m in methods},
            "tie_mass": {m: statistics.mean(r[m + "_tie"] for r in rows if r.get(m + "_tie") is not None) for m in methods},
            "d_high_minus_bm25": d_hi_bm,
            "per_case": rows,
            "spearman_density_d": spearman([r["density"] for r in rows], [r["high"] - r["bm25"] for r in rows]),
            "spearman_echo_bm25": spearman([r["echo"] for r in rows], [r["bm25"] for r in rows]),
            "spearman_echo_d": spearman([r["echo"] for r in rows], [r["high"] - r["bm25"] for r in rows]),
        }
        for lo, hi, name in ((0, .06, "sparse"), (.06, .30, "mixed"), (.30, 1.01, "dense")):
            sel = [r for r in rows if lo <= r["density"] < hi]
            if sel:
                out[tag]["strata_" + name] = {
                    "cases": len(sel),
                    "high": statistics.mean(r["high"] for r in sel),
                    "bm25": statistics.mean(r["bm25"] for r in sel),
                    "headtail": statistics.mean(r["headtail"] for r in sel),
                    "doc_order": statistics.mean(r["doc_order"] for r in sel),
                    "readout_wins": sum(1 for r in sel if r["high"] > r["bm25"]),
                }

    arms_path = os.path.join(DATA, "arms.json")
    if os.path.exists(arms_path):
        out["arms"] = json.load(open(arms_path))
    lat_path = os.path.join(DATA, "latency.json")
    if os.path.exists(lat_path):
        out["latency"] = json.load(open(lat_path))

    json.dump(out, open(os.path.join(DATA, "metrics.json"), "w"), indent=1)

    for tag in ("loose", "tight"):
        s = out[tag]
        print(f"\n=== {tag} rubric: {s['cases']} cases, {s['lines']} lines, {s['positives']} positives")
        print(f'  {"method":13s} {"mean AUC":>9s} {"pooled":>7s} {"MRR":>6s} {"recall25":>9s} {"ties":>6s}')
        for m in methods:
            pa = s["pooled_auc"].get(m)
            print(f'  {m:13s} {s["mean_auc"][m]:9.3f} {pa if pa else float("nan"):7.3f} '
                  f'{s["mrr"][m]:6.3f} {s["recall25"][m]:9.3f} {s["tie_mass"].get(m, float("nan")):6.3f}')
        d = s["d_high_minus_bm25"]
        print(f'  d(readout@high - BM25): {d["mean"]:+.3f} CI [{d["lo"]:+.3f}, {d["hi"]:+.3f}] '
              f'{d["wins"]}/{d["n"]} wins, sign p={d["sign_p"]:.3f}')
        print(f'  Spearman density/d = {s["spearman_density_d"]:+.2f}, echo/BM25 = {s["spearman_echo_bm25"]:+.2f}, echo/d = {s["spearman_echo_d"]:+.2f}')
        for name in ("sparse", "mixed", "dense"):
            st = s.get("strata_" + name)
            if st:
                print(f'  {name:7s} n={st["cases"]:2d} readout {st["high"]:.3f} BM25 {st["bm25"]:.3f} '
                      f'head+tail {st["headtail"]:.3f} doc order {st["doc_order"]:.3f} wins {st["readout_wins"]}/{st["cases"]}')
    print("\nwrote data/metrics.json")


if __name__ == "__main__":
    main()
