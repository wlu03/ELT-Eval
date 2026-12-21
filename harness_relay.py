"""Inside one task container. Local HTTP over the parent process's stdin/stdout only."""

import base64
import http.server
import json
import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path

cfg = json.loads(sys.stdin.buffer.readline())
lock = threading.Lock()
token = uuid.uuid4().hex


def tell(data):
    sys.stdout.write(json.dumps(data) + "\n")
    sys.stdout.flush()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if (
            self.headers.get("Authorization") != "Bearer " + token
            and self.headers.get("x-api-key") != token
        ):
            return self.send_error(401)
        n = int(self.headers.get("Content-Length", 0))
        if n < 1 or n > 8 * 1024 * 1024:
            return self.send_error(413)
        raw = self.rfile.read(n)
        with lock:
            tell({"path": self.path, "data": base64.b64encode(raw).decode()})
            response = json.loads(sys.stdin.buffer.readline())
        body = base64.b64decode(response["data"])
        self.send_response(response["status"])
        self.send_header("Content-Type", response["mime"])
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
root = Path(cfg["root"])
env = dict(
    os.environ,
    HOME=str(root / "home"),
    CODEX_HOME=str(root / "home/.codex"),
    XDG_CONFIG_HOME=str(root / "home/.config"),
    ELT_BRIDGE_TOKEN=token,
    ELT_MODEL_URL="http://127.0.0.1:%d/v1" % server.server_port,
    PATH=":".join(
        str(root / k)
        for k in [
            "opt/elt/javascript/node_modules/.bin",
            "opt/elt/minimax/node_modules/.bin",
            "usr/local/bin",
        ]
    )
    + ":"
    + os.environ["PATH"],
)
(root / "home").mkdir()
python = sys.executable
if cfg["agent"] in ("deep-agents", "mini-swe"):
    python = str(root / "usr/local/bin/python3.11")
    env.update(
        PYTHONHOME=str(root / "usr/local"),
        PYTHONPATH=str(root / "opt/elt/harness-python/lib/python3.11/site-packages"),
        LD_LIBRARY_PATH=str(root / "usr/local/lib"),
    )
if cfg["agent"] == "minimax-code" and cfg.get("summarization") != "off":
    # Undo the pilot's sole compaction override in a private copy of this pinned runtime.
    f = root / "opt/elt/minimax/node_modules/@minimax-ai/code/chunks/chunk-VU2AEIND.js"
    text = f.read_text()
    if text.count("shouldStart:false") != 1:
        raise RuntimeError("MiniMax patch version mismatch")
    f.write_text(
        text.replace(
            "shouldStart:false",
            "shouldStart:e.recovery!==void 0||s.inputTokens>o||!gb(e.model)&&j9c(e,s.serializedBytes)",
        )
    )
source = cfg.pop("runner")
script = root / "agent.py"
script.write_text(source)
result = subprocess.run(
    [python, "-B", str(script)],
    text=True,
    input=json.dumps(cfg),
    env=env,
    capture_output=True,
    errors="replace",
    timeout=cfg["timeout"],
)
entry = next(
    (
        json.loads(line[len("ELT_HARNESS_RESULT ") :])
        for line in reversed(result.stdout.splitlines())
        if line.startswith("ELT_HARNESS_RESULT ")
    ),
    None,
)
with lock:
    tell(
        dict(
            done=True,
            code=result.returncode,
            receipt=entry,
            stdout=result.stdout.replace(token, "[REDACTED]"),
            stderr=result.stderr.replace(token, "[REDACTED]"),
        )
    )
