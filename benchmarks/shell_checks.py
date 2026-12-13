"""Replay syntax checks only. Saved commands never run, and stay off the command line."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from eval_usage import ROOT, cutoff, logs, mini_trajectory
from swe_setup import docker, sandbox
import swe_syntax

SWE = ROOT / "source/ELT-Bench/agents/SWE-agent"
# Use the native input guard and state commands. Skip unrecorded retries,
# installation and turn failures. The task shell itself is never launched.
NATIVE = """
import json,sys,yaml
from pathlib import Path
from sweagent.tools.tools import ToolConfig, ToolHandler
config = yaml.safe_load(Path("config/elt_fc.yaml").read_text())
handler = ToolHandler.from_config(ToolConfig.model_validate(config["agent"]["tools"]))
sessions = []
for actions in json.load(sys.stdin):
    commands = list(handler.config.state_commands)
    for action in actions:
        if not action or handler.should_block_action(action):
            continue
        if action.strip() != "exit":
            commands.append(handler.guard_multiline_input(action).strip())
        commands.extend(handler.config.state_commands)
    sessions.append(commands)
print("BATCH=" + json.dumps(sessions))
"""


def inputs(args):
    actions = []
    for log, manifest in logs(args.root, args.through):
        if path := mini_trajectory(log, manifest):
            steps = json.loads(path.read_bytes())["trajectory"]
            actions.append([step.get("action") for step in steps])
            if args.limit and len(actions) == args.limit:
                break
    if not actions or (args.limit and len(actions) != args.limit):
        raise ValueError("insufficient local SWE histories")
    python = os.environ.get("ELT_EVAL_SWE_PYTHON", SWE / ".venv/bin/python")
    result = subprocess.run(
        [python, "-B", "-c", NATIVE],
        input=json.dumps(actions).encode(),
        cwd=SWE,
        check=True,
        capture_output=True,
        env={
            **os.environ,
            "PYTHONPATH": "",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        },
    )
    (output,) = (r[6:] for r in result.stdout.splitlines() if r.startswith(b"BATCH="))
    sessions = json.loads(output)
    if len(sessions) != len(actions):
        raise ValueError("wrong number of histories")
    return sessions


def host_cpu():
    return time.process_time() + sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])


def trial(mode, sessions):
    calls = errors = 0
    original = swe_syntax.direct

    def counted(argv, command):
        nonlocal calls
        calls += 1
        try:
            return original(argv, command)
        except subprocess.TimeoutExpired as error:
            error.add_note(f"{mode} history {index}, direct call {calls}, {len(command)} characters")
            raise

    def cpu():
        output = docker("exec", container, "cat", "/sys/fs/cgroup/cpu.stat")
        return int(output.splitlines()[0].split()[-1]) / 1e6

    proof = hashlib.sha256()
    with sandbox(lifetime=7200) as container, patch.object(swe_syntax, "direct", counted):
        base = cpu()
        start, host = time.monotonic(), host_cpu()
        for index, commands in enumerate(sessions, 1):
            with closing(swe_syntax.SyntaxChecks(container, "/tmp")) as checker:
                for command in commands:
                    result = (
                        counted(checker.argv, command)
                        if mode == "original"
                        else checker.check(command)
                    )
                    if result is not None:
                        errors += 1
                    proof.update(json.dumps(result).encode())
                if mode == "relay" and not checker.enabled:
                    raise ValueError("syntax relay disconnected")
            if index % 25 == 0:
                print(mode, index, "histories", file=sys.stderr, flush=True)
        elapsed, cost = time.monotonic() - start, host_cpu() - host
        container_cpu = cpu() - base
        peak = int(docker("exec", container, "cat", "/sys/fs/cgroup/memory.peak"))
    return dict(errors=errors, output_sha256=proof.hexdigest()), dict(
        wall_s=elapsed,
        host_cpu_s=cost,
        container_cpu_s=container_cpu,
        direct_checks=calls,
        container_peak_bytes=peak,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs")
    parser.add_argument("--through", type=cutoff)
    parser.add_argument("--limit", type=int, default=3, help="0 for all matching histories")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--max-ratio", type=float)
    args = parser.parse_args()
    if (
        args.limit < 0
        or args.runs < 1
        or (
            args.max_ratio is not None
            and not (math.isfinite(args.max_ratio) and args.max_ratio > 0)
        )
    ):
        parser.error("expected nonnegative limit and positive runs and ratio")
    sessions = inputs(args)
    roster = dict(
        histories=len(sessions),
        checks=sum(map(len, sessions)),
        input_sha256=hashlib.sha256(json.dumps(sessions).encode()).hexdigest(),
    )
    print(roster["histories"], "histories", roster["checks"], "checks", file=sys.stderr, flush=True)
    expected = json.loads(args.reference.read_bytes())["identity"] if args.reference else None
    results = {"original": [], "relay": []}
    for number in range(args.runs):
        for mode in list(results) if number % 2 == 0 else reversed(results):
            output, metrics = trial(mode, sessions)
            identity = dict(**roster, **output)
            if expected and identity != expected:
                raise ValueError("commands or Bash diagnostics changed")
            if mode == "relay" and metrics["direct_checks"] > identity["errors"] + sum(
                len(c) > 65536 or "\0" in c for batch in sessions for c in batch
            ):
                raise ValueError("unexpected syntax fallback")
            expected = identity
            results[mode].append(metrics)
            print(mode, round(metrics["wall_s"], 3), file=sys.stderr, flush=True)
    report = {
        k: {field: statistics.median(row[field] for row in rows) for field in rows[0]}
        for k, rows in results.items()
    }
    if args.max_ratio:
        for field in ("wall_s", "host_cpu_s"):
            if report["relay"][field] > report["original"][field] * args.max_ratio:
                raise ValueError(f"syntax check {field} regression")
    print(
        json.dumps(
            dict(benchmark="swe_shell_checks", runs=args.runs, identity=identity, **report),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
