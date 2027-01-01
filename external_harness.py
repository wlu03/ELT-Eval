"""Adapters for six pinned local clients and Spider, restricted to DuckDB projects."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import repair_policy
import worker_storage
from tinker_backend import model_endpoint, model_usage

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("ELT_ENVIRONMENT_ROOT", HERE.parent / "ELT-Environment")).resolve()
SOURCE = BASE / "agents/harnesses/run.py"
CLIENTS = ("pi", "mini-swe", "opencode", "codex-cli", "deep-agents", "minimax-code")


def runner_source():
    """Adapt the study runner in memory. Fail on a change to any expected override."""
    src = SOURCE.read_text()
    edits = [
        ('URL = "http://elt-model:7802/v1"', 'URL = os.environ["ELT_MODEL_URL"]'),
        ('WORKSPACE = "/workspace"', "WORKSPACE = os.getcwd()"),
        ('Path("/root/.config/opencode/opencode.json")', 'Path.home()/".config/opencode/opencode.json"'),
        ('Path("/root/.codex/config.toml")', 'Path.home()/".codex/config.toml"'),
    ]
    summary_overrides = [
        ('"enabled": False,', '"enabled": True,'),
        (
            '"compaction": {"background": False, "auto": False}',
            '"compaction": {"background": False, "auto": True}',
        ),
        (
            'excluded_middleware=frozenset({"SummarizationMiddleware"})',
            "excluded_middleware=frozenset()",
        ),
        (
            "model_auto_compact_token_limit = 9223372036854775807",
            "model_auto_compact_token_limit = 47001",
        ),
        ('model_auto_compact_token_limit_scope = "body_after_prefix"', ""),
        ("model_post_turn_compact_threshold_percent = 0", ""),
    ]
    if os.getenv("ELT_EVAL_SUMMARY") != "off":
        edits.extend(summary_overrides)
    edits += [
        ("both stages are verified", "the benchmark task is verified"),
        (
            "config = json.load(sys.stdin)",
            """config = json.load(sys.stdin)
    for k in ("PYTHONHOME","PYTHONPATH","LD_LIBRARY_PATH"):
        os.environ.pop(k,None)""",
        ),
    ]
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(f"Unrecognized pinned harness setting {old!r}")
        src = src.replace(old, new)
    compile(src, "agent.py", "exec")
    return src


def payload(agent):
    image = "elt-duckdb-shortlist:20261208"
    if agent == "minimax-code":
        return "elt-minimax-code-duckdb:0.8.5", ["usr/local/bin/node", "opt/elt/minimax"]
    if agent == "opencode":
        return image, ["usr/local/bin/opencode"]
    if agent in ("codex-cli", "pi"):
        return image, ["usr/local/bin/node", "opt/elt/javascript"]
    if agent in ("mini-swe", "deep-agents"):
        return image, [
            "usr/local/bin/python3.11",
            "usr/local/lib/libpython3.11.so.1.0",
            "usr/local/lib/python3.11",
            "opt/elt/harness-python/lib/python3.11/site-packages",
        ]
    raise ValueError(agent)


@contextlib.contextmanager
def runtime(name, agent):
    # The toolchain is external to the submission. No mounts, changes to the
    # shared Docker images, host shell commands from the agent, or Docker socket.
    image, parts = payload(agent)
    root = subprocess.check_output(
        ["docker", "exec", name, "mktemp", "-d", "/tmp/elt-client-XXXXXXXXXXXX"], text=True
    ).strip()
    if not root.startswith("/tmp/elt-client-") or not root[16:].isalnum():
        raise RuntimeError("Invalid staging directory")
    try:
        create = [
            "docker",
            "run",
            "--rm",
            "--read-only",
            "--network",
            "none",
            "--pull=never",
            "--entrypoint",
            "tar",
            image,
            "--exclude=usr/local/lib/python3.11/site-packages",
            "--exclude=__pycache__",
            "-cf",
            "-",
            "-C",
            "/",
            *parts,
        ]
        # The tar stream can finish well before Docker removes its helper on a busy HDD.
        pilot = os.getenv("ELT_EVAL_PROFILE") == "pilot1"
        with subprocess.Popen(create, stdout=subprocess.PIPE) as source:
            try:
                subprocess.run(
                    ["docker", "exec", "-i", name, "tar", "-xf", "-", "-C", root],
                    stdin=source.stdout,
                    check=True,
                    timeout=900 if pilot else 240,
                )
            finally:
                source.stdout.close()
            if source.wait(timeout=300 if pilot else 20):
                raise RuntimeError("Failed to stage pinned client")
        yield root
    finally:
        # Isolated short-lived client directories never enter /app or /workspace.
        # Keep primary exceptions and successful receipts even if removal times out.
        try:
            cleaned = subprocess.run(
                ["docker", "exec", name, "python3", "-c",
                 "import shutil,sys;shutil.rmtree(sys.argv[1])", root],
                timeout=90, check=False, capture_output=True,
            )
            if cleaned.returncode and repair_policy.enabled():
                worker_storage.lifecycle("client_cleanup_deferred", container=name)
        except (OSError, subprocess.TimeoutExpired):
            if not repair_policy.enabled():
                raise
            worker_storage.lifecycle("client_cleanup_deferred", container=name)


def send(endpoint, event):
    path = event["path"].partition("?")[0]
    if path == "/v1/responses/input_tokens":
        # Match the upstream gateway response to the client's optional capability probe.
        return dict(status=404, mime="text/plain", data=base64.b64encode(b"404: Not Found").decode())
    if path not in (
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
    ):
        raise RuntimeError("Unsupported request path " + path[:58])
    url = endpoint["url"].removesuffix("/v1") + path
    raw = base64.b64decode(event["data"], validate=True)
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("Oversized client request")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + endpoint["token"],
            "x-api-key": endpoint["token"],
        },
    )
    # This transport accepts requests to the local Tinker bridge only.
    try:
        reply = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=600)
    except urllib.error.HTTPError as e:
        reply = e
    with reply:
        return dict(
            status=reply.status,
            mime=reply.headers["Content-Type"],
            data=base64.b64encode(reply.read()).decode(),
        )


def communicate(cfg, endpoint, output):
    name = cfg["container"]
    with runtime(name, cfg["agent"]) as root:
        cfg.update(root=root, runner=runner_source(), summarization=os.getenv("ELT_EVAL_SUMMARY","on"))
        relay = (HERE / "harness_relay.py").read_text()
        args = ["docker", "exec", "-i", "-w", cfg["cwd"], name, "python3", "-u", "-c", relay]
        with (
            (output / "relay.log").open("w") as err,
            subprocess.Popen(
                args, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err
            ) as proc,
        ):
            try:
                proc.stdin.write(json.dumps(cfg) + "\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    event = json.loads(line)
                    if event.get("done"):
                        (output / "client.log").write_text(event["stdout"])
                        (output / "client.err").write_text(event["stderr"])
                        if event["code"] or not event["receipt"]:
                            raise RuntimeError("Native client failed. See client.err")
                        return event["receipt"]
                    proc.stdin.write(json.dumps(send(endpoint, event)) + "\n")
                    proc.stdin.flush()
                raise RuntimeError("Native client disconnected. See relay.log")
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.terminate()


def run_spider(cfg, endpoint, output):
    cfg.update(
        url=endpoint["url"],
        token=endpoint["token"],
        source=str(BASE / "agents/spider-agent"),
        log=str(output / "spider_actions.jsonl"),
        structured_actions=repair_policy.enabled(),
    )
    worker = BASE / ".state/workers/bin/python"
    with (output / "client.err").open("w") as err:
        p = subprocess.run(
            [worker, "-B", HERE / "spider_worker.py"],
            input=json.dumps(cfg),
            text=True,
            cwd=HERE,
            stderr=err,
            stdout=subprocess.PIPE,
            timeout=cfg["timeout"],
            check=True,
        )
    return json.loads(p.stdout.splitlines()[-1])


def run_extra(agent, name, prompt, cwd, output, model, timeout, extra, options):
    output = output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    if os.getenv("ELT_COMPARE_ARM"):
        from comparison_policy import validate
        validate(os.environ["ELT_COMPARE_ARM"], os.getenv("ELT_EVAL_SUMMARY"))
    elif os.environ.get("ELT_EVAL_SUMMARY") not in ("on","off"):
        raise ValueError("Explicit context settings required")
    answer = ""
    if cwd == "/workspace" and agent not in ("spider",):
        answer = (
            "\nBefore finishing, write only your final DuckDB filename to /tmp/elt-eval-answer "
            "using the shell. This records your answer for the Spider2-DBT evaluator."
        )
    cfg = dict(
        agent=agent,
        container=name,
        cwd=cwd,
        prompt=prompt + "\n" + (extra or "") + answer,
        timeout=timeout,
        max_tokens=options.max_tokens,
        max_turns=options.max_turns or 100,
        context_length=65536,
    )
    (output / "prompt.txt").write_text(cfg["prompt"])

    async def invoke():
        async with model_endpoint(
            model, output, turns=cfg["max_turns"], max_tokens=cfg["max_tokens"]
        ) as ep:
            if ep is None:
                raise ValueError("This agent adapter requires Tinker")
            result = await asyncio.to_thread(
                run_spider if agent == "spider" else communicate, cfg, ep, output
            )
            usage = model_usage(ep) or {}
            if answer:
                file = subprocess.run(
                    ["docker", "exec", name, "head", "-c", "4096", "/tmp/elt-eval-answer"],
                    text=True,
                    capture_output=True,
                    timeout=120,
                )
                result["result"] = file.stdout.strip() if file.returncode == 0 else ""
            result.update(
                agent=agent,
                model=ep["model"],
                usage=usage,
                num_turns=usage.get("agent_requests", usage.get("requests", 0)),
            )
            (output / "agent.json").write_text(json.dumps(result, indent=2) + "\n")
            return result

    return asyncio.run(invoke())
