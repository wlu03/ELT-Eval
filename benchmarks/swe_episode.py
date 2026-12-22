"""Run the native SWE adapter and tools against scripted loopback replies, offline."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from swe_setup import ROOT, docker, wheel_files
import swe_tools

ORIGINAL = "c485a2e715bbb2557babb80b4500bd7d8baee1a4"


def steps(turns):
    yield "bash", dict(command=r"printf 'id,amount\n' > rows.csv")
    for i in range(1, turns - 2):
        yield "bash", dict(command=rf"printf '{i},{i * i}\n' >> rows.csv && tail -n 1 rows.csv")
    yield (
        "bash",
        dict(
            command=(
                """python -c 'import csv; total=sum(int(row["amount"]) for row in csv.DictReader(open("rows.csv"))); """
                """print(total,file=open("total.txt","w")); print(total)'"""
            )
        ),
    )
    yield "submit", {}


def local_handler(actions, calls):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            n = len(calls)
            if self.path != "/v1/chat/completions" or n >= len(actions):
                self.send_error(404)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            name, args = actions[n]
            if name not in {item["function"]["name"] for item in payload["tools"]}:
                self.send_error(400)
                return
            calls.append(time.monotonic())
            function = dict(name=name, arguments=json.dumps(args))
            message = dict(
                role="assistant",
                content=f"Step {n + 1}",
                tool_calls=[dict(id=f"call_{n}", type="function", function=function)],
            )
            result = dict(
                id=f"chatcmpl-local-{n}",
                object="chat.completion",
                created=1,
                model=payload["model"],
                choices=[dict(index=0, message=message, finish_reason="tool_calls")],
                usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )
            raw = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return Handler


@contextmanager
def task():
    container = (
        docker(
            "run",
            "--detach",
            "--pull=never",
            "--network=none",
            "--cap-drop=ALL",
            "--memory=512m",
            "--cpus=2",
            "--workdir",
            "/workspace",
            "--entrypoint=sleep",
            "python:3.12-slim",
            "600",
        )
        .decode()
        .strip()
    )
    if len(container) != 64 or set(container) - set("0123456789abcdef"):
        raise ValueError("expected a disposable container")
    try:
        yield container
    finally:
        docker("rm", "-f", "-v", container)


def process_cpu():
    return time.process_time() + sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])


def memory_peak(container):
    # Older cgroup v2 kernels expose memory.current but have no high-water mark.
    data = docker(
        "exec", container, "sh", "-c",
        'if [ -r /sys/fs/cgroup/memory.peak ]; then cat /sys/fs/cgroup/memory.peak; fi',
    ).strip()
    return int(data) if data else None


def run_episode(args, backend, cache):
    actions = list(steps(args.turns))
    calls = []

    def cpu():
        return (
            int(
                docker("exec", container, "cat", "/sys/fs/cgroup/cpu.stat")
                .splitlines()[0]
                .split()[1]
            )
            / 1e6
        )

    with (
        task() as container,
        ThreadingHTTPServer(("127.0.0.1", 0), local_handler(actions, calls)) as server,
    ):

        @asynccontextmanager
        async def endpoint(model, output, **options):
            yield dict(
                url=f"http://127.0.0.1:{server.server_port}/v1",
                token="local-test",
                model=model,
                usage_log=str(output / "unused.jsonl"),
            )

        thread = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.05))
        thread.start()
        try:
            output = args.folder
            with (
                patch.object(backend, "model_endpoint", endpoint),
                patch.object(swe_tools, "cache_path", return_value=cache),
            ):
                base = cpu()
                start, host = time.monotonic(), process_cpu()
                result = backend.run_swe(
                    container,
                    "Fill rows.csv, total its amount column, save total.txt and submit.",
                    "/workspace",
                    output,
                    "inkling-mini",
                    timeout=300,
                    protected=[],
                    roots=["/workspace"],
                    extra_instructions="",
                    options=SimpleNamespace(max_turns=args.turns, max_tokens=2048),
                )
                finish = time.monotonic()
                metrics = dict(
                    wall_s=finish - start,
                    host_cpu_s=process_cpu() - host,
                    container_cpu_s=cpu() - base,
                    container_peak_bytes=memory_peak(container),
                )
        finally:
            server.shutdown()
            thread.join()
        if (
            not result["finished"]
            or result["exit_status"] != "submitted"
            or len(calls) != args.turns
        ):
            raise ValueError(
                f"unexpected episode status {result['exit_status']}, calls={len(calls)}"
            )
        metrics.update(first_request_s=calls[0] - start, after_first_s=finish - calls[0])
        total = docker("exec", container, "cat", "/workspace/total.txt")
        if int(total) != sum(i * i for i in range(1, args.turns - 2)):
            raise ValueError("wrong task result")
        trace = output / "swe/attempt/attempt.traj"
        record = json.loads(trace.read_bytes())
        if len(record["trajectory"]) != args.turns:
            raise ValueError("missing checkpoints")
        tools = docker("exec", container, "python", "-m", "flake8", "--version")

        # Keep full records stable across runs of the same backend. The updated
        # AGENTS.md reminder changes the input token count on every turn.
        def digest(record):
            return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()

        inputs = result["usage"]["input_tokens"]
        if inputs <= 0:
            raise ValueError("expected measured prompt usage")
        variant = dict(agent_sha256=digest(result), input_tokens=inputs)
        common = {**result, "usage": {**result["usage"], "input_tokens": None}}
        identity = dict(
            turns=len(calls),
            total=int(total),
            status=result["exit_status"],
            outcome_sha256=digest(common),
            editor_sha256=hashlib.sha256(tools).hexdigest(),
        )
        return dict(
            identity=identity, variant=variant, retained_bytes=trace.stat().st_size, **metrics
        )


def worker(args):
    path = args.folder / "swe_backend.py" if args.step == "original" else ROOT / "agents/swe_backend.py"
    if args.step == "original":
        path.write_bytes(
            subprocess.check_output(["git", "show", f"{ORIGINAL}:swe_backend.py"], cwd=ROOT)
        )
    spec = importlib.util.spec_from_file_location("episode_backend", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return run_episode(args, module, args.archive)


def compare(args):
    reference = json.loads(args.reference.read_bytes()) if args.reference else {}
    expected = reference.get("identity")
    variants = reference.get("variants", {})
    records = {"original": [], "warm": []}
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for name, data in wheel_files(args.archive.read_bytes()).items():
            (root / Path(name).name).write_bytes(data)
        # Neither launcher needs a package index or an external model.
        env = {
            k: os.environ[k]
            for k in (
                "HOME",
                "PATH",
                "LANG",
                "TMPDIR",
                "DOCKER_HOST",
                "DOCKER_CONTEXT",
                "DOCKER_CONFIG",
                "ELT_EVAL_SWE_PYTHON",
            )
            if k in os.environ
        }
        env.update(
            PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT / "agents"))),
            PIP_NO_INDEX="1",
            PIP_FIND_LINKS=root.as_uri(),
            PIP_CONFIG_FILE=os.devnull,
            PYTHONDONTWRITEBYTECODE="1",
            LITELLM_LOCAL_MODEL_COST_MAP="True",
            LITELLM_TELEMETRY="False",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HTTP_PROXY="http://127.0.0.1:1",
            HTTPS_PROXY="http://127.0.0.1:1",
            NO_PROXY="127.0.0.1,localhost",
        )
        for i in range(args.runs):
            for mode in list(records) if i % 2 == 0 else reversed(records):
                output = root / f"{mode}-{i}"
                output.mkdir()
                command = [
                    sys.executable,
                    "-B",
                    __file__,
                    *sys.argv[1:],
                    "--step",
                    mode,
                    "--folder",
                    str(output),
                ]
                try:
                    row = json.loads(subprocess.check_output(command, env=env))
                except subprocess.CalledProcessError:
                    if args.failure_log and (output / "swe.log").is_file():
                        with args.failure_log.open("xb") as stream:
                            stream.write((output / "swe.log").read_bytes())
                    raise
                current = row.pop("identity")
                variant = row.pop("variant")
                if (expected and current != expected) or variants.setdefault(
                    mode, variant
                ) != variant:
                    changes = sorted(
                        k
                        for k in (expected or {}).keys() | current.keys()
                        if current.get(k) != (expected or {}).get(k)
                    )
                    if variants.get(mode) != variant:
                        changes.append("agent record including prompt usage")
                    if args.failure_log:
                        with args.failure_log.open("xb") as stream:
                            for record in sorted(root.glob("*/agent.json")):
                                stream.write(
                                    json.dumps(
                                        [record.parent.name, json.loads(record.read_bytes())]
                                    ).encode()
                                    + b"\n"
                                )
                    raise ValueError(f"episode differs in {mode} on run {i + 1}: {changes}")
                expected = current
                records[mode].append(row)
                print(i + 1, mode, round(row["wall_s"], 3), file=sys.stderr, flush=True)
    if variants["warm"]["input_tokens"] > variants["original"]["input_tokens"]:
        raise ValueError("SWE prompt usage increased")
    summary = {
        k: {
            field: statistics.median(r[field] for r in rows)
            if all(r[field] is not None for r in rows) else None
            for field in rows[0]
        }
        for k, rows in records.items()
    }
    if args.max_ratio:
        for field in ("wall_s", "host_cpu_s"):
            if summary["warm"][field] > summary["original"][field] * args.max_ratio:
                raise ValueError(f"{field} ratio exceeded")
    return dict(
        benchmark="eval_swe_episode",
        original_commit=ORIGINAL,
        runs=args.runs,
        identity=expected,
        variants=variants,
        **summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=swe_tools.cache_path())
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--failure-log", type=Path, help="Keep private worker diagnostics on failure"
    )
    parser.add_argument("--turns", type=int, default=25)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-ratio", type=float)
    parser.add_argument("--step", choices=("original", "warm"), help=argparse.SUPPRESS)
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        args.turns < 4
        or args.runs < 1
        or (
            args.max_ratio is not None
            and not (math.isfinite(args.max_ratio) and args.max_ratio > 0)
        )
    ):
        parser.error("expected at least four turns and positive runs and ratio")
    print(json.dumps(worker(args) if args.step else compare(args), indent=2))
