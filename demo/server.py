"""Live backend for the ASTER demo page.

Serves demo/index.html and proxies REAL inference:
  POST /api/run/raw    -> Ollama /v1/chat/completions with json_schema grammar (raw llama.cpp path)
  POST /api/run/aster  -> the real `aster serve` daemon (ticket.ast, optional certified
                          specialized artifact for JIT mode). Returns the daemon's own
                          measured timings, model_calls and token usage.
  GET  /api/health     -> ollama reachability, aster daemon status, artifact certification info

Run:  python demo/server.py [--port 8977]
Env:  ASTER_OLLAMA_URL (default http://127.0.0.1:11434)
      ASTER_MODEL      (default qwen2.5-0.5b-instruct)
      ASTER_BIN        (default <repo>/target/release/aster.exe)
"""

import argparse
import atexit
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parent
BIN = os.environ.get("ASTER_BIN", str(ROOT / "target" / "release" / "aster.exe"))
OLLAMA = os.environ.get("ASTER_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.environ.get("ASTER_MODEL", "qwen2.5-0.5b-instruct")
DAEMON_PORT = 8797
ART_VERIFY = DEMO_DIR / "artifacts" / "classify_ticket_verify.json"
VERIFY_SOURCE = (ROOT / "examples" / "ticket.ast").read_text(encoding="utf-8")

INSTRUCTION = (
    "Classify this support email into exactly one category: billing (charges, invoices, payments, refunds), "
    "technical (crashes, errors, bugs), account (login, password, access), or general (anything else)."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": ["billing", "technical", "account", "general"]},
        "priority": {"type": "integer", "minimum": 1, "maximum": 5},
        "summary": {"type": "string", "minLength": 1},
    },
    "required": ["category", "priority", "summary"],
    "additionalProperties": False,
}
ASTER_SYSTEM = (
    f"{INSTRUCTION}\nJSON schema: {json.dumps(SCHEMA, sort_keys=True, separators=(',', ':'))}\n"
    "Respond with ONLY the JSON object."
)

_daemon = None


def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())


def ollama_up():
    try:
        _, resp = http_json(OLLAMA + "/api/tags", timeout=5)
        names = [m.get("name", "") for m in resp.get("models", [])]
        return True, names
    except Exception:
        return False, []


def daemon_health():
    try:
        status, _ = http_json(f"http://127.0.0.1:{DAEMON_PORT}/health", timeout=3)
        return status == 200
    except Exception:
        return False


def start_daemon():
    global _daemon
    if not Path(BIN).exists():
        print(f"[demo] aster binary not found at {BIN}", flush=True)
        return False
    env = {
        **os.environ,
        "ASTER_USE_REAL_PROVIDER": "1",
        "ASTER_BASE_URL": OLLAMA,
        "ASTER_MODEL": MODEL,
        "ASTER_INFERENCE_CACHE": "0",
        "ASTER_SEMANTIC_CACHE": "0",
    }
    _daemon = subprocess.Popen(
        [BIN, "serve", "--port", str(DAEMON_PORT)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    atexit.register(lambda: _daemon.terminate() if _daemon and _daemon.poll() is None else None)
    for _ in range(120):
        if daemon_health():
            return True
        if _daemon.poll() is not None:
            return False
        time.sleep(0.5)
    return False


def artifact_info():
    if not ART_VERIFY.exists():
        return None
    try:
        doc = json.loads(ART_VERIFY.read_text(encoding="utf-8"))
    except Exception:
        return None
    rules = None
    kinds = []
    for n in doc.get("graph", {}).get("nodes", []):
        kinds.append(n.get("kind"))
        if n.get("learned_rules"):
            rules = n["learned_rules"]
    if not rules:
        return {"present": True, "certified": False, "kinds": kinds}
    return {
        "present": True,
        "certified": bool(rules.get("certified")),
        "kinds": kinds,
        "tau": rules.get("tau"),
        "certified_error_upper_bound": rules.get("certified_error_upper_bound"),
        "certified_coverage": rules.get("certified_coverage"),
        "calibration_size": rules.get("calibration_size"),
        "confidence_level": rules.get("confidence_level"),
        "risk_target": rules.get("risk_target"),
        "trained_on": rules.get("trained_on"),
        "calib_accepted": rules.get("calib_accepted"),
        "calib_errors": rules.get("calib_errors"),
        "rule_version": rules.get("rule_version"),
    }


def extract(content):
    try:
        return json.loads(content)
    except Exception:
        try:
            return json.loads(content[content.index("{") : content.rindex("}") + 1])
        except Exception:
            return None


def run_raw(email):
    body = {
        "model": MODEL,
        "temperature": 0.0,
        "max_tokens": 512,
        "repeat_penalty": 1.1,
        "messages": [
            {"role": "system", "content": ASTER_SYSTEM},
            {"role": "user", "content": email.strip()},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "Ticket", "schema": SCHEMA},
        },
    }
    t0 = time.perf_counter()
    try:
        _, resp = http_json(OLLAMA + "/v1/chat/completions", body, timeout=180)
        ms = (time.perf_counter() - t0) * 1000.0
        usage = resp.get("usage") or {}
        return {
            "ok": True,
            "value": extract(resp["choices"][0]["message"]["content"]),
            "ms": round(ms, 1),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "model_calls": 1,
            "model": resp.get("model", MODEL),
        }
    except Exception as e:
        return {"ok": False, "error": str(e)[:300], "ms": round((time.perf_counter() - t0) * 1000.0, 1)}


def run_aster(email, jit):
    body = {"source": VERIFY_SOURCE, "input": {"email": email}}
    if jit:
        if not ART_VERIFY.exists():
            return {"ok": False, "error": "certified artifact missing (demo/artifacts/classify_ticket_verify.json)", "ms": 0}
        body["specialized_path"] = str(ART_VERIFY)
    t0 = time.perf_counter()
    try:
        _, resp = http_json(f"http://127.0.0.1:{DAEMON_PORT}/run", body, timeout=180)
        ms = (time.perf_counter() - t0) * 1000.0
        timings = resp.get("timings_ms") or {}
        return {
            "ok": True,
            "value": resp.get("result"),
            "ms": round(ms, 1),
            "daemon_total_ms": timings.get("total_ms"),
            "compile_ms": timings.get("compile_ms"),
            "model_calls": resp.get("model_calls"),
            "prompt_tokens": resp.get("prompt_tokens"),
            "completion_tokens": resp.get("completion_tokens"),
            "fallback": resp.get("fallback"),
            "deterministic": resp.get("model_calls") == 0,
        }
    except urllib.error.HTTPError as e:
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            resp = json.loads(e.read().decode())
        except Exception:
            resp = {"error": str(e)}
        err = resp.get("error", f"HTTP {e.code}")
        refused = "verify failed" in err
        return {
            "ok": False,
            "refused": refused,
            "stage": resp.get("stage"),
            "error": err[:400],
            "ms": round(ms, 1),
            # A verify refusal happens after its inference call.
            "model_calls": 1 if refused else None,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)[:300], "ms": round((time.perf_counter() - t0) * 1000.0, 1)}


from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[demo] {self.command} {self.path} - {fmt % args}", flush=True)

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/health":
            up, names = ollama_up()
            version = None
            try:
                out = subprocess.run([BIN, "--version"], capture_output=True, text=True, timeout=10)
                version = (out.stdout or out.stderr).strip()[:80] or None
            except Exception:
                pass
            self._json(
                {
                    "ollama": up,
                    "ollama_url": OLLAMA,
                    "model": MODEL,
                    "ollama_has_model": any(MODEL in n for n in names),
                    "daemon": daemon_health(),
                    "aster_version": version,
                    "artifact": artifact_info(),
                }
            )
            return
        # static files from demo/
        rel = "index.html" if self.path in ("/", "") else self.path.lstrip("/")
        target = (DEMO_DIR / rel).resolve()
        if DEMO_DIR.resolve() not in target.parents and target != DEMO_DIR.resolve():
            self._json({"ok": False, "error": "forbidden"}, 403)
            return
        if not target.is_file() or target.suffix not in {".html", ".json", ".css", ".js", ".png", ".svg"}:
            self._json({"ok": False, "error": "not found"}, 404)
            return
        data = target.read_bytes()
        ctype = {".html": "text/html; charset=utf-8", ".json": "application/json"}.get(target.suffix, "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length).decode() or "{}")
        except Exception:
            self._json({"ok": False, "error": "invalid JSON body"}, 400)
            return
        email = payload.get("email", "")
        if not isinstance(email, str) or not email.strip() or len(email) > 4000:
            self._json({"ok": False, "error": "email must be a non-empty string (<=4000 chars)"}, 400)
            return
        if self.path == "/api/run/raw":
            self._json(run_raw(email))
        elif self.path == "/api/run/aster":
            self._json(run_aster(email, jit=bool(payload.get("jit"))))
        else:
            self._json({"ok": False, "error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8977)
    args = ap.parse_args()
    print(f"[demo] starting aster daemon on :{DAEMON_PORT} (model={MODEL}, ollama={OLLAMA})...", flush=True)
    ok = start_daemon()
    print(f"[demo] aster daemon {'UP' if ok else 'DOWN'}", flush=True)
    up, _ = ollama_up()
    print(f"[demo] ollama {'UP' if up else 'DOWN'} at {OLLAMA}", flush=True)
    if up:
        # Warm the model into memory so the first live race isn't a cold-load.
        try:
            t0 = time.perf_counter()
            http_json(
                OLLAMA + "/v1/chat/completions",
                {
                    "model": MODEL,
                    "temperature": 0.0,
                    "max_tokens": 8,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                timeout=120,
            )
            print(f"[demo] model warm-up done in {(time.perf_counter()-t0):.1f}s", flush=True)
        except Exception as e:
            print(f"[demo] warm-up failed: {e}", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[demo] serving http://127.0.0.1:{args.port}/ (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    finally:
        if _daemon and _daemon.poll() is None:
            _daemon.terminate()


if __name__ == "__main__":
    main()
