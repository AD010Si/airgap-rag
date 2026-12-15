"""Start the service, or prove it works without a network.

    python scripts/serve.py serve [--port 8000]
    python scripts/serve.py selftest      # used with: docker run --network none ... selftest
"""
import json
import os
import socket
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def network_reachable():
    """Try the outside world: a DNS lookup and a TCP connection to a public IP."""
    results = {}
    try:
        socket.getaddrinfo("huggingface.co", 443)
        results["dns huggingface.co"] = "resolved"
    except OSError as e:
        results["dns huggingface.co"] = f"failed ({e.__class__.__name__})"
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=3).close()
        results["tcp 1.1.1.1:443"] = "connected"
    except OSError as e:
        results["tcp 1.1.1.1:443"] = f"failed ({e.__class__.__name__})"
    return results


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


def selftest(port):
    import uvicorn

    from airgap.server import build_app

    print("== network check")
    net = network_reachable()
    for k, v in net.items():
        print(f"   {k}: {v}")
    offline = all(v.startswith("failed") for v in net.values())
    print("   -> no network" if offline else "   -> WARNING: network is reachable (run with --network none)")

    print("== loading retriever, reranker and llama.cpp model")
    t0 = time.time()
    app = build_app()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            print("   health:", json.load(urllib.request.urlopen(base + "/health", timeout=2)), f"({time.time() - t0:.0f} s)")
            break
        except OSError:
            time.sleep(0.5)

    checks = [
        ("rag", "How many steps does the MDMP have?", lambda d: "seven" in d["answer"].lower() and not d["refused"]),
        ("rag", "What is the maximum effective range of the Javelin anti-tank missile?", lambda d: d["refused"]),
        ("agent", "How many casualties did A Company, 1-99IN have?", lambda d: "11" in d["answer"]),
    ]
    ok = True
    for mode, q, check in checks:
        print(f"== [{mode}] {q}")
        d = post(base + "/ask", {"question": q, "mode": mode})
        passed = check(d)
        ok &= passed
        print(f"   {d['answer']}")
        print(f"   sources: {d['sources']}  ({d['seconds']} s)  {'PASS' if passed else 'FAIL'}")
    server.should_exit = True
    print("== selftest", "PASSED" if ok else "FAILED", "| offline:", offline)
    return 0 if ok else 1


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "serve"
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000
    if cmd == "selftest":
        sys.exit(selftest(port))
    import uvicorn

    from airgap.server import build_app
    uvicorn.run(build_app(), host=os.environ.get("AIRGAP_HOST", "0.0.0.0"), port=port)


if __name__ == "__main__":
    main()
