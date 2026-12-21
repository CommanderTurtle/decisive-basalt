#!/usr/bin/env python3
"""Draw the report figures from data/metrics.json, data/latency_warm.json, data/arms.json.

Plain stdlib SVG, no plotting library. Run:  python3 scripts/make_figs.py   -> figs/*.svg
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figs")
INK, MUTED, GRID, EDGE = "#1f2937", "#5b6572", "#e6e8eb", "#c9d1d9"
SERIES = ["#2f6f9f", "#3f8f6f", "#b4762a", "#9c4b57", "#6b6f76", "#7a5aa0"]
FONT = "font-family='Inter, Helvetica Neue, Arial, sans-serif'"


def load(name):
    return json.load(open(os.path.join(ROOT, "data", name)))


def doc(w, h, title, sub, foot, body):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {FONT}>"
            f"<rect width='{w}' height='{h}' fill='#fbfcfd'/><rect x='.5' y='.5' width='{w-1}' height='{h-1}' "
            f"fill='none' stroke='{EDGE}'/>"
            f"<text x='28' y='40' font-size='17' font-weight='600' fill='{INK}'>{title}</text>"
            f"<text x='28' y='62' font-size='12.5' fill='{MUTED}'>{sub}</text>{body}"
            f"<text x='28' y='{h-22}' font-size='11' fill='{MUTED}'>{foot}</text></svg>")


def grid_y(x0, x1, y0, y1, lo, hi, steps, label, fmt="{:.2f}", log=False):
    out = [f"<line x1='{x0}' y1='{y1}' x2='{x1}' y2='{y1}' stroke='{INK}' stroke-width='1'/>",
           f"<line x1='{x0}' y1='{y0}' x2='{x0}' y2='{y1}' stroke='{INK}' stroke-width='1'/>"]
    vals = []
    if log:
        import math
        for e in range(int(math.floor(math.log10(lo))), int(math.ceil(math.log10(hi))) + 1):
            for m in (1, 2, 5):
                v = m * 10 ** e
                if lo <= v <= hi:
                    vals.append(v)
    else:
        vals = [lo + (hi - lo) * i / steps for i in range(steps + 1)]
    for v in vals:
        if log:
            import math
            y = y1 - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (y1 - y0)
        else:
            y = y1 - (v - lo) / (hi - lo) * (y1 - y0)
        out.append(f"<line x1='{x0}' y1='{y:.1f}' x2='{x1}' y2='{y:.1f}' stroke='{GRID}' stroke-width='1'/>")
        out.append(f"<text x='{x0-8}' y='{y+3.5:.1f}' font-size='10.5' text-anchor='end' fill='{MUTED}'>{fmt.format(v)}</text>")
    out.append(f"<text x='{x0-46}' y='{(y0+y1)/2}' font-size='11.5' fill='{MUTED}' "
               f"transform='rotate(-90 {x0-46} {(y0+y1)/2})' text-anchor='middle'>{label}</text>")
    return "".join(out)


def cats(x0, x1, y1, names, label):
    out = []
    n = len(names)
    for i, nm in enumerate(names):
        x = x0 + (x1 - x0) * (i + .5) / n
        out.append(f"<text x='{x:.1f}' y='{y1+17}' font-size='11' text-anchor='middle' fill='{MUTED}'>{nm}</text>")
    out.append(f"<text x='{(x0+x1)/2:.1f}' y='{y1+37}' font-size='11.5' text-anchor='middle' fill='{MUTED}'>{label}</text>")
    return "".join(out)


def legend(x, y, entries):
    out = []
    for i, (name, c) in enumerate(entries):
        yy = y + i * 19
        out.append(f"<rect x='{x}' y='{yy-9}' width='13' height='3.5' fill='{c}'/>")
        out.append(f"<text x='{x+19}' y='{yy-3}' font-size='11.5' fill='{INK}'>{name}</text>")
    return "".join(out)


def fig1():
    lat = load("latency_warm.json")["rows"]
    sizes = sorted({r["items"] for r in lat})
    depths = ["low", "med", "high", "max"]
    import math
    w, h, x0, x1, y0, y1 = 900, 430, 96, 700, 92, 352
    lo, hi = 50, 10000
    body = [grid_y(x0, x1, y0, y1, lo, hi, 4, "ranking latency (ms)", "{:g}", log=True)]
    def ypos(v):
        return y1 - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (y1 - y0)
    def xpos(i):
        return x0 + (x1 - x0) * (i + .5) / len(sizes)
    band_top, band_bot = ypos(80), y1
    body.append(f"<rect x='{x0}' y='{band_top:.1f}' width='{x1-x0}' height='{band_bot-band_top:.1f}' "
                f"fill='{SERIES[1]}' fill-opacity='.13'/>")
    body.append(f"<line x1='{x0}' y1='{band_top:.1f}' x2='{x1}' y2='{band_top:.1f}' stroke='{SERIES[1]}' "
                f"stroke-dasharray='3 3' stroke-width='1.2'/>")
    body.append(f"<text x='{x1-6}' y='{band_top-6:.1f}' font-size='10.5' text-anchor='end' fill='{SERIES[1]}'>"
                f"hosted Whiskers 12-36L: 11-80 ms per 2,116 tokens (blog table)</text>")
    for k, d in enumerate(depths):
        pts = []
        for i, s in enumerate(sizes):
            v = next(r["ms"] for r in lat if r["items"] == s and r["thinking"] == d)
            pts.append(f"{xpos(i):.1f},{ypos(v):.1f}")
            body.append(f"<circle cx='{xpos(i):.1f}' cy='{ypos(v):.1f}' r='3.2' fill='{SERIES[k]}'/>")
        body.append(f"<polyline points='{' '.join(pts)}' fill='none' stroke='{SERIES[k]}' stroke-width='2'/>")
    body.append(cats(x0, x1, y1, [f"{s:,}" for s in sizes], "items ranked per call"))
    body.append(legend(724, 122, [(d + (" (28 layers)" if d == "high" else " (36 layers)" if d == "max" else ""), SERIES[k])
                                  for k, d in enumerate(depths)]))
    body.append(f"<text x='724' y='228' font-size='11' fill='{MUTED}'>one cache-busted call,</text>"
                f"<text x='724' y='245' font-size='11' fill='{MUTED}'>engine idle, 2026-12-21</text>"
                f"<text x='724' y='278' font-size='11' fill='{INK}' font-weight='600'>idle penalty:</text>"
                f"<text x='724' y='295' font-size='11' fill='{MUTED}'>29.5k tokens: 2.06 s warm,</text>"
                f"<text x='724' y='311' font-size='11' fill='{MUTED}'>54.05 s after 45 s idle</text>")
    return doc(w, h, "Ranking latency against the call sizes omp actually shapes",
               "POST /v1/spotlight on localhost:8000, model Qwen3.8-FN-GSQ-RCO-IQ3_S-Q8PLE, single caller, engine idle, log scale",
               "the 11-80 ms band is Stencil's hosted 12-36L Whiskers at 2,116 tokens per call (blog table) = 26k-190k tok/s",
               "".join(body))


def fig2():
    arms = load("arms.json")["arms"]
    order = {"spotlight_on": 0, "score_free_rules_only": 1, "experiment_off": 2}
    arms.sort(key=lambda a: order.get(a["arm"], 9))
    names = {"spotlight_on": "Spotlight on\n(scored ranking)", "score_free_rules_only": "Rules only\n(score-free shaping)",
             "experiment_off": "Shaping off"}
    w, h, x0, x1, y0, y1 = 900, 430, 96, 632, 92, 336
    hi = max(max(a["prompt_per_turn"], a["median_growth_per_turn"]) for a in arms) * 1.12
    body = [grid_y(x0, x1, y0, y1, 0, hi, 5, "tokens per assistant turn", "{:,.0f}")]
    series = [("prompt charged per turn", 0), ("context growth per turn (median)", 1)]
    n, gw = len(arms), (x1 - x0) / len(arms)
    for j, a in enumerate(arms):
        cx = x0 + gw * (j + .5)
        for k, (label, key_name) in enumerate(series):
            v = a["prompt_per_turn"] if k == 0 else a["median_growth_per_turn"]
            bw = gw * .3
            bx = cx - bw * 1.05 + k * bw * 1.1
            bh = (y1 - y0) * v / hi
            body.append(f"<rect x='{bx:.1f}' y='{y1-bh:.1f}' width='{bw:.1f}' height='{bh:.1f}' fill='{SERIES[k]}'/>")
            body.append(f"<text x='{bx+bw/2:.1f}' y='{y1-bh-6:.1f}' font-size='11' text-anchor='middle' fill='{INK}'>{v:,}</text>")
        body.append(f"<text x='{cx:.1f}' y='{y1+18}' font-size='11.5' text-anchor='middle' fill='{INK}'>{names[a['arm']].split(chr(10))[0]}</text>")
        body.append(f"<text x='{cx:.1f}' y='{y1+33}' font-size='10.5' text-anchor='middle' fill='{MUTED}'>{a['turns']} turns, {a['shapes']} shaped results</text>")
    on = arms[0]
    off = next(a for a in arms if a["arm"] == "experiment_off")
    tx = x1 + 34
    body.append(legend(tx, y0 + 30, [(s[0], SERIES[k]) for k, s in enumerate(series)]))
    body.append(f"<text x='{tx}' y='{y0+104}' font-size='13' fill='{INK}' font-weight='600'>"
                f"{100*(1-on['prompt_per_turn']/off['prompt_per_turn']):.1f}% prompt,</text>"
                f"<text x='{tx}' y='{y0+122}' font-size='13' fill='{INK}' font-weight='600'>"
                f"{100*(1-on['median_growth_per_turn']/off['median_growth_per_turn']):.1f}% growth</text>"
                f"<text x='{tx}' y='{y0+148}' font-size='11' fill='{MUTED}'>per turn vs shaping off</text>")
    body.append(f"<text x='{tx}' y='{y0+186}' font-size='11' fill='{INK}' font-weight='600'>runway to a 262,144 token window</text>"
                f"<text x='{tx}' y='{y0+203}' font-size='11' fill='{MUTED}'>{262144//on['median_growth_per_turn']} turns on,</text>"
                f"<text x='{tx}' y='{y0+219}' font-size='11' fill='{MUTED}'>{262144//off['median_growth_per_turn']} turns off</text>")
    return doc(w, h, "The saving is context growth per turn, not tokens per call",
               "same tool-heavy task replayed three ways against one engine, 600 s cap each, arms not turn-matched",
               "data/arms.json; per-turn figures are the honest comparison because each arm finished a different number of turns",
               "".join(body))
METHODS = [("low", "readout low"), ("med", "readout med"), ("high", "readout high"), ("max", "readout max"),
           ("bm25", "BM25 on intent"), ("bm25_deecho", "BM25 de-echoed"), ("headtail", "head+tail"),
           ("doc_order", "document order")]


def fig3():
    m = load("metrics.json")
    w, h, x0, x1, y0, y1 = 900, 470, 96, 830, 96, 330
    body = [grid_y(x0, x1, y0, y1, 0.4, 0.95, 11, "AUC (0.5 = chance)", "{:.2f}")]
    body.append(f"<line x1='{x0}' y1='{y1-0:.1f}' x2='{x1}' y2='{y1}' stroke='{INK}'/>")
    def yy(v):
        return y1 - (v - 0.4) / 0.55 * (y1 - y0)
    body.append(f"<line x1='{x0}' y1='{yy(0.5):.1f}' x2='{x1}' y2='{yy(0.5):.1f}' stroke='{INK}' stroke-dasharray='4 3' stroke-opacity='.7'/>"
                f"<text x='{x1-4}' y='{yy(0.5)-5:.1f}' font-size='10.5' text-anchor='end' fill='{MUTED}'>chance</text>")
    panels = [("mean of per-case AUC  (each output counts once)", "mean_auc", "pooled_auc"),
              ("pooled AUC  (each positive-negative pair counts once)", "pooled_auc", "mean_auc")]
    for p, (title, key, _) in enumerate(panels):
        px = x0 + p * (x1 - x0) / 2
        pw = (x1 - x0) / 2
        body.append(f"<text x='{px+pw/2:.0f}' y='{y0-14}' font-size='12' text-anchor='middle' fill='{INK}'>{title}</text>")
        for i, (meth, nm) in enumerate(METHODS):
            for t, rub in enumerate(("loose", "tight")):
                v = m[rub][key].get(meth)
                if v is None:
                    continue
                bw = pw * .052
                bx = px + pw * (i + .12) / len(METHODS) + t * bw * 1.06
                bh = max(1.0, (y1 - y0) * (min(v, 0.95) - 0.4) / 0.55)
                body.append(f"<rect x='{bx:.1f}' y='{y1-bh:.1f}' width='{bw:.1f}' height='{bh:.1f}' "
                            f"fill='{SERIES[0] if rub=='loose' else SERIES[2]}'/>")
            v = m["loose"][key].get(meth)
            if v is not None:
                body.append(f"<text x='{px + pw*(i+.23)/len(METHODS):.1f}' y='{y1-(y1-y0)*(min(v,0.95)-0.4)/0.55-6:.1f}' "
                            f"font-size='9.5' text-anchor='middle' fill='{MUTED}'>{v:.2f}</text>")
        body.append(f"<line x1='{px:.0f}' y1='{y0}' x2='{px:.0f}' y2='{y1}' stroke='{GRID}'/>")
    for i, (meth, nm) in enumerate(METHODS):
        for p in range(2):
            px = x0 + p * (x1 - x0) / 2
            pw = (x1 - x0) / 2
            body.append(f"<text x='{px+pw*(i+.23)/len(METHODS):.1f}' y='{y1+16}' font-size='9.5' text-anchor='middle' "
                        f"fill='{MUTED}' transform='rotate(-38 {px+pw*(i+.23)/len(METHODS):.1f} {y1+16})'>{nm}</text>")
    body.append(legend(x0 + 12, y0 + 22, [("loose rubric (needed to act on the goal)", SERIES[0]),
                                          ("tight rubric (the exact cited line)", SERIES[2])]))
    return doc(w, h, "Which method wins depends on the estimand, not on the method",
               "same 21 tool outputs, same labels, same scores: averaging per case favours the readout, pooling pairs favours lexical echo",
               "loose = 21 cases / 4,200 lines / 1,199 positives; tight = 7 usable of 8 selected / 126 positives; data/metrics.json",
               "".join(body))


def fig4():
    rows = load("metrics.json")["loose"]["per_case"]
    w, h, x0, x1, y0, y1 = 900, 430, 96, 700, 92, 336
    body = [grid_y(x0, x1, y0, y1, -0.55, 0.55, 4, "readout AUC minus BM25 AUC", "{:+.2f}")]
    def yy(v):
        return y1 - (v + .55) / 1.1 * (y1 - y0)
    def xx(v):
        return x0 + (x1 - x0) * v / 0.75
    body.append(f"<line x1='{x0}' y1='{yy(0):.1f}' x2='{x1}' y2='{yy(0):.1f}' stroke='{INK}' stroke-dasharray='4 3'/>")
    body.append(f"<text x='{x0+8}' y='{yy(0)+15:.1f}' font-size='10.5' fill='{MUTED}'>equal to BM25</text>")
    for r in rows:
        d = r["high"] - r["bm25"]
        col = SERIES[2] if r["echo"] > .5 else (SERIES[1] if r["echo"] > .05 else SERIES[4])
        body.append(f"<circle cx='{xx(r['density']):.1f}' cy='{yy(d):.1f}' r='4.6' fill='{col}' fill-opacity='.82'/>")
        body.append(f"<text x='{xx(r['density']):.1f}' y='{yy(d)-9:.1f}' font-size='9' text-anchor='middle' fill='{MUTED}'>{r['case']}</text>")
    body.append(cats(x0, x1, y1, [], ""))
    for v in (0, .1, .2, .3, .5, .7):
        body.append(f"<text x='{xx(v):.1f}' y='{y1+17}' font-size='10.5' text-anchor='middle' fill='{MUTED}'>{v:.0%}</text>")
    body.append(f"<text x='{(x0+x1)/2:.0f}' y='{y1+36}' font-size='11.5' text-anchor='middle' fill='{MUTED}'>share of the output labelled relevant</text>")
    body.append(legend(718, y0 + 30, [("labels echo intent words", SERIES[2]),
                                      ("partial echo", SERIES[1]),
                                      ("no echo", SERIES[4])]))
    sp = load("metrics.json")["loose"]["spearman_density_d"]
    return doc(w, h, "Relevance density predicts whether the readout beats lexical echo",
               "one point per tool output (21 cases), loose rubric; Spearman(density, difference) = %+.2f" % sp,
               "sparse outputs: readout 0.855 vs BM25 0.547 (5/5 wins); dense: 0.484 vs 0.575 (4/11); data/metrics.json",
               "".join(body))


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    for name, fn in (("fig1-latency.svg", fig1), ("fig2-context.svg", fig2),
                     ("fig3-quality-estimands.svg", fig3), ("fig4-relevance-density.svg", fig4)):
        svg = fn()
        open(os.path.join(FIG, name), "w").write(svg)
        print(f"  wrote figs/{name}  {len(svg):,} bytes")
