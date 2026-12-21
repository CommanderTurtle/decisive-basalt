"""Spotlight wire matrix, take 2: knobs applied per case, isolated agent dir per case."""

import glob
import json
import os
import shutil
import sqlite3
import subprocess
import time

BASE = "/tmp/spot-probes"
MOCK = "http://127.0.0.1:8077/v1/spotlight"
LINES = [l.rstrip("\n") for l in open("/tmp/sample-auth.py") if l.strip()]
N = len(LINES)
GOOD = json.dumps({"answers": {"line": {"scores": [round(i / N, 6) for i in range(N)]}}})

DEFAULTS = {
    "/tmp/spotresp.json": GOOD,
    "/tmp/spotstatus.txt": "200",
    "/tmp/spotgetstatus.txt": "204",
    "/tmp/spotheaders.json": "{}",
    "/tmp/spotsleep.txt": "",
    "/tmp/spotgzipresp.txt": "",
}


def apply(knobs):
    for path, value in DEFAULTS.items():
        open(path, "w").write(value)
    for path, value in (knobs or {}).items():
        open(path, "w").write(value if isinstance(value, str) else json.dumps(value))


def cached_state(agentdir):
    for db in glob.glob(f"{agentdir}/**/agent.db", recursive=True):
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            rows = con.execute("select key, value from cache where key like 'spotlight%'").fetchall()
        except Exception:  # noqa: BLE001
            continue
        out = []
        for key, value in rows:
            row = json.loads(value)
            until = row.get("until")
            hold = f"{(until - time.time() * 1000) / 3600000:.1f}h" if isinstance(until, (int, float)) else "-"
            out.append(f"{key.split(':')[0]} access={row.get('access')} status={row.get('status')} code={row.get('code')} hold={hold}")
        return "; ".join(out) or "no cache row"
    return "cache db missing"


def run(label, knobs=None, twice=False, nokey=False, config=None):
    apply(knobs)
    agentdir = f"{BASE}/{label}"
    shutil.rmtree(agentdir, ignore_errors=True)
    os.makedirs(agentdir, exist_ok=True)
    if config:
        open(f"{agentdir}/config.yml", "w").write(config)
    env = dict(os.environ, PI_CODING_AGENT_DIR=agentdir, STENCIL_SPOTLIGHT_URL=MOCK, PI_SPOTLIGHT_EXPERIMENT="1")
    if not nokey:
        env["STENCIL_API_KEY"] = "sk-omp-mocktest"
    else:
        env.pop("STENCIL_API_KEY", None)
    mark = len(open("/tmp/spotcap.log").read().splitlines()) if os.path.exists("/tmp/spotcap.log") else 0
    results = []
    for _ in range(2 if twice else 1):
        t0 = time.time()
        r = subprocess.run(["omp", "spot", "/tmp/sample-auth.py", "--query", "verifying a session token", "--json"], capture_output=True, text=True, env=env, timeout=180)
        results.append((r, time.time() - t0))
    entries = [json.loads(x) for x in open("/tmp/spotcap.log").read().splitlines()[mark:]]
    seq = ", ".join(f"{e['method']}({e['contentEncoding'] or 'identity'},{e['wireBytes']}B)" for e in entries) or "none"
    for i, (r, dt) in enumerate(results):
        verdict = "OK" if r.returncode == 0 else (r.stderr or r.stdout).strip().replace("\n", " ")[:110]
        print(f"[{label}] run{i} {dt:.2f}s rc={r.returncode} :: {verdict}")
    print(f"[{label}] reqs=[{seq}] cache: {cached_state(agentdir)}")


if __name__ == "__main__":
    os.makedirs(BASE, exist_ok=True)

    run("baseline", twice=True)
    run("get-404", knobs={"/tmp/spotgetstatus.txt": "404"})
    run("post-403-forbidden", knobs={"/tmp/spotstatus.txt": "403", "/tmp/spotresp.json": {"error": "forbidden", "message": "plan has no Spotlight"}})
    run("post-401", knobs={"/tmp/spotstatus.txt": "401", "/tmp/spotresp.json": {"error": "unauthorized", "message": "invalid key"}})
    run("waitlisted-envelope", knobs={"/tmp/spotresp.json": {"error": "waitlisted", "message": "you are queued"}})
    run("post-429-retry-after-2", knobs={"/tmp/spotstatus.txt": "429", "/tmp/spotresp.json": {"error": "rate_limited", "message": "slow down"}, "/tmp/spotheaders.json": {"retry-after": "2"}})
    run("post-500", knobs={"/tmp/spotstatus.txt": "500", "/tmp/spotresp.json": {"error": "server_error", "message": "boom"}})
    run("reply-not-json", knobs={"/tmp/spotresp.json": "this is not json"})
    run("scores-short", knobs={"/tmp/spotresp.json": {"answers": {"line": {"scores": [0.1] * (N - 3)}}}})
    run("scores-null-entry", knobs={"/tmp/spotresp.json": {"answers": {"line": {"scores": [None if i == 3 else 0.5 for i in range(N)]}}}})
    run("scores-strings", knobs={"/tmp/spotresp.json": {"answers": {"line": {"scores": ["0.5"] * N}}}})
    run("answers-extra-qid", knobs={"/tmp/spotresp.json": {"answers": {"line": {"scores": [i / N for i in range(N)]}, "extra": {"scores": [0.5] * N}}}})
    run("answers-empty", knobs={"/tmp/spotresp.json": {"answers": {}}})
    run("gzip-reply", knobs={"/tmp/spotgzipresp.txt": "1", "/tmp/spotresp.json": {"answers": {"line": {"scores": [i / N for i in range(N)]}}, "usage": {"input_tokens": 777}}})
    run("slow-6s-default-timeout", knobs={"/tmp/spotsleep.txt": "6"})
    run("slow-4s-timeout-1500", knobs={"/tmp/spotsleep.txt": "4"}, config="spotlight:\n   timeoutMs: 1500\n   thinking: max\n")
    run("thinking-max-request", config="spotlight:\n   thinking: max\n")
    run("no-credential", nokey=True)
