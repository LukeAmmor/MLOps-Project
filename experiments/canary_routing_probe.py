"""Which pod answers, per path and per client connection mode (read-only: GET /model only).

    python3 experiments/canary_routing_probe.py [requests per mode, default 300] [endpoint 1-3, default 1]

An operator diagnostic, run on the host with the current kubectl context (never by a job, and
not part of any image), for the canary traffic-share question of 2026-11-04
(experiments/deployments.md). It was run then against credit-serving/credit-api; since the
per-family endpoints (2026-11-10) it targets model-serving/model-api-N on localhost:8079+N:

    A  kubectl proxy -> the API server's Service proxy, a new connection per request
       (urllib, as tools/release.py check_traffic sends them)
    B  kubectl proxy -> the API server's Service proxy, one keep-alive connection
    C  the Service's LoadBalancer on localhost:8079+N, a new connection per request
    D  the Service's LoadBalancer on localhost:8079+N, one keep-alive connection

Prints the answer count per pod (last 5 characters of its name) for each mode.
"""
import collections
import http.client
import json
import re
import subprocess
import sys
import urllib.request

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ENDPOINT = int(sys.argv[2]) if len(sys.argv) > 2 else 1
if ENDPOINT not in (1, 2, 3):
    sys.exit("endpoint: 1, 2 or 3")
LB_PORT = 8079 + ENDPOINT
SVC_PATH = f"/api/v1/namespaces/model-serving/services/model-api-{ENDPOINT}:http/proxy/model"

proc = subprocess.Popen(["kubectl", "proxy", "--address=127.0.0.1", "--port=0"], stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, text=True)
try:
    port = int(re.search(r"127\.0\.0\.1:(\d+)", proc.stdout.readline()).group(1))

    def new_conn(host, p, path):
        c = collections.Counter()
        for _ in range(N):
            with urllib.request.urlopen(f"http://{host}:{p}{path}", timeout=10) as r:
                c[json.load(r)["served_by"]["pod"][-5:]] += 1
        return c

    def keep_alive(host, p, path):
        c, conn = collections.Counter(), http.client.HTTPConnection(host, p, timeout=10)
        for _ in range(N):
            conn.request("GET", path)
            r = conn.getresponse()
            c[json.loads(r.read())["served_by"]["pod"][-5:]] += 1
        conn.close()
        return c

    for name, fn, host, p, path in [("A proxy, new conn", new_conn, "127.0.0.1", port, SVC_PATH),
                                    ("B proxy, keep-alive", keep_alive, "127.0.0.1", port, SVC_PATH),
                                    (f"C :{LB_PORT}, new conn", new_conn, "localhost", LB_PORT, "/model"),
                                    (f"D :{LB_PORT}, keep-alive", keep_alive, "localhost", LB_PORT, "/model")]:
        print(f"{name:22s} n={N} {dict(sorted(fn(host, p, path).items()))}", flush=True)
finally:
    proc.terminate()
