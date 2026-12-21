"""Probe omp's Spotlight client error/edge semantics against the mock."""

import json
import os
import subprocess
import time

ENV = dict(
    os.environ,
    STENCIL_SPOTLIGHT_URL="http://127.0.0.1:8077/v1/spotlight",
    STENCIL_API_KEY="sk-omp-mocktest",
    PI_SPOTLIGHT_EXPERIMENT="1",
)
FILES = {
    "/tmp/spotresp.json": '{"answers":{"line":{"scores":[]}}}',
    "/tmp/spotstatus.txt": "200",
    "/tmp/spotgetstatus.txt": "",
    "/tmp/spotheaders.json": "{}",
    "/tmp/spotsleep.txt": "",
}


def reset():
    for path, value in FILES.items():
        open(path, "w").write(value)


def write(path, value):
    open(path, "w").write(value if isinstance(value, str) else json.dumps(value))


def spot(label, query="verifying a session token"):
    mark = len(open("/tmp/spotcap.log").read().splitlines())
    t0 = time.time()
    r = subprocess.run(
        ["omp", "spot", "/tmp/sample-auth.py", "--query", query, "--json"],
        capture_output=True,
        text=True,
        env=ENV,
        timeout=180,
    )
    dt = time.time() - t0
    lines = [json.loads(x) for x in open("/tmp/spotcap.log").read().splitlines()[mark:]]
    seq = "+".join(f"{e['method']}:{e['path']}" for e in lines) or "none"
    out = (r.stdout or "").strip()
    err = (r.stderr or "").strip()
    summary = out[:1] and "OK json" if r.returncode == 0 else err[:150]
    print(f"## {label}: rc={r.returncode} {dt:.1f}s reqs=[{seq}] :: {summary}")
    return r


if __name__ == "__main__":
    n = len([l for l in open("/tmp/sample-auth.py") if l.strip()])
    good = {"answers": {"line": {"scores": [i / n for i in range(n)]}}}

    reset()
    write("/tmp/spotresp.json", good)
    write("/tmp/spotgetstatus.txt", "404")
    spot("access check unsupported (GET 404)")

    reset()
    write("/tmp/spotresp.json", good)
    write("/tmp/spotgetstatus.txt", "403")
    write("/tmp/spotstatus.txt", "403")
    write("/tmp/spotresp.json", {"error": "forbidden", "message": "plan has no Spotlight"})
    spot("403 forbidden envelope")

    reset()
    write("/tmp/spotresp.json", {"error": "waitlisted", "message": "you are on the waitlist"})
    spot("waitlisted (200 envelope)")

    reset()
    write("/tmp/spotresp.json", good)
    spot("good, right after a waitlisted reply")

    write("/tmp/spotresp.json", {"error": "unauthorized", "message": "bad key"})
    write("/tmp/spotstatus.txt", "401")
    spot("401 unauthorized")

    reset()
    write("/tmp/spotresp.json", good)
    spot("good, right after a 401")

    write("/tmp/spotstatus.txt", "429")
    write("/tmp/spotresp.json", {"error": "rate_limited", "message": "slow down"})
    write("/tmp/spotheaders.json", {"retry-after": "2"})
    spot("429 with retry-after 2")

    reset()
    write("/tmp/spotstatus.txt", "500")
    write("/tmp/spotresp.json", {"error": "server_error", "message": "boom"})
    spot("500 server error")

    reset()
    write("/tmp/spotresp.json", "not json at all")
    spot("reply not JSON")

    reset()
    write("/tmp/spotresp.json", '{"answers":{"line":{"scores":[0.1, null' + ",0.2]" * (n - 2) + "]}}}")
    spot("scores contain null")

    reset()
    write("/tmp/spotresp.json", {"answers": {"line": {"scores": ["0.5"] * n}}})
    spot("scores as strings")

    reset()
    write("/tmp/spotresp.json", {"answers": {"line": {"scores": [i / n for i in range(n)]}, "other": {"scores": [0.5] * n}}})
    spot("extra unanswered question id")

    reset()
    write("/tmp/spotresp.json", good)
    write("/tmp/spotsleep.txt", "6")
    spot("6s delay (default spotlight.timeoutMs=5000)")

    reset()
    write("/tmp/spotresp.json", good)
    write("/tmp/spotsleep.txt", "6")
    open("/tmp/omp-spot-settings.yml", "w").write("spotlight:\n   timeoutMs: 9000\n   thinking: max\n")
    mark = len(open("/tmp/spotcap.log").read().splitlines())
    t0 = time.time()
    r = subprocess.run(
        ["omp", "spot", "/tmp/sample-auth.py", "--query", "token", "--json", "--config", "/tmp/omp-spot-settings.yml"],
        capture_output=True,
        text=True,
        env=ENV,
        timeout=180,
    )
    body = json.loads(open("/tmp/spotcap.log").read().splitlines()[mark])["decoded"]
    print(f"## timeoutMs=9000 + thinking=max: rc={r.returncode} {time.time()-t0:.1f}s sentThinking={json.loads(body).get('thinking')}" if r.returncode == 0 else f"## timeoutMs=9000: rc={r.returncode} {(r.stderr or r.stdout).strip()[:160]}")
