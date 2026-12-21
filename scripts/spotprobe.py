"""Probe omp's Spotlight wire contract against the mock capture server."""

import json
import os
import subprocess

ENV = dict(
    os.environ,
    STENCIL_SPOTLIGHT_URL="http://127.0.0.1:8077/v1/spotlight",
    STENCIL_API_KEY="sk-omp-mocktest",
    PI_SPOTLIGHT_EXPERIMENT="1",
)


def set_resp(body):
    open("/tmp/spotresp.json", "w").write(body if isinstance(body, str) else json.dumps(body))


def set_status(code):
    open("/tmp/spotstatus.txt", "w").write(str(code))


def requests_since(mark):
    lines = open("/tmp/spotcap.log").read().splitlines()
    out = []
    for line in lines[mark:]:
        e = json.loads(line)
        try:
            body = json.loads(e["decoded"])
        except Exception:
            body = e["decoded"][:200]
        out.append((e["method"], e["path"], e["contentEncoding"], e["wireBytes"], body))
    return len(lines), out


def spot(path, query="verifying a session token", extra=()):
    r = subprocess.run(
        ["omp", "spot", path, "--query", query, "--json", *extra],
        capture_output=True,
        text=True,
        env=ENV,
        timeout=150,
    )
    return r


def build_big():
    rows = []
    for i in range(1200):
        rows += [
            "def f%d():" % i,
            "    x = compute(%d)" % i,
            "    if x > %d:" % i,
            "        log.warn('slow step %d')" % i,
            "    return x * 2",
        ]
    text = "\n".join(rows) + "\n"
    open("/tmp/sample-big.py", "w").write(text)
    return text.count("\n")


if __name__ == "__main__":
    mark = len(open("/tmp/spotcap.log").read().splitlines())

    # baseline: accept with a linear ramp of raw (unnormalized) numbers
    lines = [l.rstrip("\n") for l in open("/tmp/sample-auth.py") if l.strip()]
    n = len(lines)
    set_status(200)
    set_resp({"answers": {"line": {"scores": [i / n for i in range(n)]}}})
    r = spot("/tmp/sample-auth.py")
    print("== baseline rc", r.returncode)
    print(r.stdout[:1400] or r.stderr[:400])
    mark, reqs = requests_since(mark)
    print("reqs:", [(m, enc, size) for m, _, enc, size, _ in reqs])

    # usage + cost reporting
    set_resp({"answers": {"line": {"scores": [i / n for i in range(n)]}}, "usage": {"input_tokens": 4242, "output_tokens": 0}})
    r = spot("/tmp/sample-auth.py")
    print("== with usage rc", r.returncode)
    got = json.loads(r.stdout) if r.returncode == 0 else r.stderr
    print(json.dumps({k: v for k, v in got.items() if k != "scores"}, indent=1)[:900] if isinstance(got, dict) else got)
    mark, reqs = requests_since(mark)
    print("reqs:", [(m, enc, size) for m, _, enc, size, _ in reqs])

    # too many / too few scores
    for label, m in (("scores n+3", n + 3), ("scores n-3", n - 3)):
        set_resp({"answers": {"line": {"scores": [0.01 * i for i in range(m)]}}})
        r = spot("/tmp/sample-auth.py")
        print(f"== {label} rc={r.returncode} :: {(r.stdout.strip() or r.stderr.strip())[:160]}")

    # out-of-range score values
    set_resp({"answers": {"line": {"scores": [(i - n // 2) * 2.5 for i in range(n)]}}})
    r = spot("/tmp/sample-auth.py")
    print("== out-of-range rc", r.returncode)
    if r.returncode == 0:
        got = json.loads(r.stdout)
        print("   scores sample:", got["scores"][:6], "...", got["scores"][-3:])
    else:
        print("  ", r.stderr.strip()[:200])

    # large file: compression + item count + probe text
    total = build_big()
    nbig = len([l for l in open("/tmp/sample-big.py") if l.strip()])
    set_resp({"answers": {"line": {"scores": [i / nbig for i in range(nbig)]}}})
    mark2 = len(open("/tmp/spotcap.log").read().splitlines())
    r = spot("/tmp/sample-big.py", query="which function warns about a slow step")
    mark2, reqs = requests_since(mark2)
    for m, path, enc, size, body in reqs:
        if isinstance(body, dict):
            print(f"== big {m} enc={enc or 'identity'} wire={size} items={len(body.get('items', []))} thinking={body.get('thinking')} questions={json.dumps(body.get('questions'))[:120]} state={json.dumps(body.get('state'))[:120]} source={json.dumps(body.get('source'))[:60]}")
    print("big rc", r.returncode, (r.stdout[:120] or r.stderr[:160]).strip())
