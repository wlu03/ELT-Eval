"""Replay the saved SWE-agent messages against Eval's exact Inkling stack, offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import resource
import statistics
import struct
import subprocess
import sys
import time
from array import array
from pathlib import Path

if __package__:
    from .eval_usage import ROOT, cutoff, logs, mini_trajectory, sample_log
else:
    from eval_usage import ROOT, cutoff, logs, mini_trajectory, sample_log

SWE = ROOT / "source/ELT-Bench/agents/SWE-agent"
TOOLS = """
import json, yaml
from pathlib import Path
from sweagent.tools.tools import ToolConfig
cfg = yaml.safe_load(Path("config/elt_fc.yaml").read_text())
tools = ToolConfig.model_validate(cfg["agent"]["tools"])
assert tools.use_function_calling
print("SCHEMA=" + json.dumps(tools.tools))
"""


def tool_schema():
    python = os.environ.get("ELT_EVAL_SWE_PYTHON", SWE / ".venv/bin/python")
    result = subprocess.run(
        [python, "-B", "-c", TOOLS],
        cwd=SWE,
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": "", "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
    )
    (schema,) = (line[7:] for line in result.stdout.splitlines() if line.startswith("SCHEMA="))
    return json.loads(schema)


def message(record):
    # Same field selection as the native model's _history_to_messages.
    item = {"role": record["role"], "content": record["content"]}
    if item["role"] == "tool":
        item["tool_call_id"] = record["tool_call_ids"][0]
    elif "tool_calls" in record:
        item["tool_calls"] = record["tool_calls"]
    return item


def requests(steps, usage, tools):
    """Pair at most one sample per step, using the state before the action."""
    from pydantic_core import to_json

    for i, row in enumerate(usage[: len(steps)]):
        # SWE saves messages after the action. The initial prompt ends at
        # the first assistant. Each later prompt uses the previous step.
        if i:
            history = steps[i - 1]["messages"]
        else:
            first = steps[0]["messages"]
            stop = next((n for n, m in enumerate(first) if m["role"] == "assistant"), len(first))
            history = first[:stop]
        payload = (
            to_json(dict(messages=[message(m) for m in history], tools=tools)) if history else b""
        )
        yield payload, row["input_tokens"]


def records(args, tools):
    """One pair of counts per history followed by exactly min(counts) requests."""
    count = 0
    for log, manifest in logs(args.root, args.through):
        path = mini_trajectory(log, manifest)
        if not path:
            continue
        steps = json.loads(path.read_bytes())["trajectory"]
        usage = list(sample_log(log))
        yield len(steps), len(usage)
        yield from requests(steps, usage, tools)
        del steps, usage
        count += 1
        if args.limit and count >= args.limit:
            break


def _feed(pipe, args, tools):
    with pipe:
        for record in records(args, tools):
            pipe.send(record)


def isolated_records(args, tools):
    """Keep complete trajectory JSON out of the renderer's peak RSS."""
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_feed, args=(writer, args, tools))
    process.start()
    writer.close()
    with reader:
        try:
            while True:
                yield reader.recv()
        except EOFError:
            process.join()
            if process.exitcode:
                raise RuntimeError(f"input process exited with {process.exitcode}") from None
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()


def record_tokens(digest, prompt):
    digest.update(struct.pack("<I", len(prompt.chunks)))
    for chunk in prompt.chunks:
        ids = array("I", chunk.tokens)
        if sys.byteorder != "little":
            ids.byteswap()
        digest.update(struct.pack("<I", len(ids)))
        digest.update(ids)


def replay(args):
    sys.path[:0] = [str(ROOT), str(ROOT / "agents")]
    from tinker_backend import INKLING_MINI, tinker_tokenizer_model
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from elt_environment.prompt_cache import release_renderer, session_renderer
    from elt_environment.protocol import parse_request

    tools = tool_schema()
    names = model_info.get_recommended_renderer_names(INKLING_MINI)
    name = next((n for n in names if n.endswith("disable_thinking")), names[0])
    tokenizer = get_tokenizer(tinker_tokenizer_model(INKLING_MINI))
    original = renderers.get_renderer(name, tokenizer=tokenizer)
    original.build_generation_prompt([dict(role="user", content="warmup")])
    counters = dict(
        histories=0,
        requests=0,
        tokens=0,
        same_length=0,
        samples_without_step=0,
        steps_without_sample=0,
        empty_steps=0,
    )
    inputs, outputs = hashlib.sha256(), hashlib.sha256()
    wall = cpu = 0
    rows = isolated_records(args, tools) if args.isolate_reader else records(args, tools)
    for steps, samples in rows:
        counters["histories"] += 1
        renderer = original if args.step == "original" else session_renderer(original)
        if args.step == "cached" and renderer is original:
            raise ValueError("no session optimization on this installation")
        try:
            counters["steps_without_sample"] += max(0, steps - samples)
            counters["samples_without_step"] += max(0, samples - steps)
            inputs.update(struct.pack("<II", steps, samples))
            for _ in range(min(steps, samples)):
                payload, expected = next(rows)
                if not payload:
                    counters["empty_steps"] += 1
                    continue
                inputs.update(payload)
                body = json.loads(payload)
                start, start_cpu = time.perf_counter(), time.process_time()
                prompt = parse_request("chat", body).render(renderer)
                cpu += time.process_time() - start_cpu
                wall += time.perf_counter() - start
                counters["requests"] += 1
                counters["tokens"] += prompt.length
                counters["same_length"] += int(prompt.length == expected)
                record_tokens(outputs, prompt)
                del prompt, body
        finally:
            release_renderer(renderer)
    if not counters["requests"]:
        raise ValueError("no saved requests to replay")
    return dict(
        identity=dict(
            **counters, input_sha256=inputs.hexdigest(), output_sha256=outputs.hexdigest()
        ),
        wall_s=wall,
        cpu_s=cpu,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    )


def paired(args):
    reference = json.loads(args.reference.read_bytes()) if args.reference else None
    identity = reference["identity"] if reference else None
    runs = {"original": [], "cached": []}
    for i in range(args.runs):
        for mode in reversed(runs) if i % 2 else runs:
            row = json.loads(
                subprocess.check_output(
                    [sys.executable, "-B", __file__, *sys.argv[1:], "--step", mode]
                )
            )
            current = row.pop("identity")
            if identity is not None and identity != current:
                raise ValueError(
                    "recorded inputs, token IDs, prompt lengths or chunk boundaries changed"
                )
            identity = current
            runs[mode].append(row)
            print(i + 1, mode, round(row["wall_s"], 2), file=sys.stderr, flush=True)
    summary = {
        k: {f: statistics.median(row[f] for row in rows) for f in rows[0]}
        for k, rows in runs.items()
    }
    for field in ("wall_s", "cpu_s", "peak_rss_bytes"):
        bound = args.max_memory_ratio if field == "peak_rss_bytes" else args.max_ratio
        if bound and summary["cached"][field] > bound * summary["original"][field]:
            raise ValueError(f"rendering {field} exceeded the allowed ratio")
    return dict(
        benchmark="eval_inkling",
        isolate_reader=args.isolate_reader,
        runs=args.runs,
        identity=identity,
        **summary,
    )


if __name__ == "__main__":
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs")
    parser.add_argument("--through", type=cutoff)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--isolate-reader", action="store_true", help="Load full traces in a separate process"
    )
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--max-ratio", type=float)
    parser.add_argument("--max-memory-ratio", type=float)
    parser.add_argument("--step", choices=("original", "cached"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.runs < 1 or (args.limit is not None and args.limit < 1):
        parser.error("runs and limit must be positive")
    for bound in (args.max_ratio, args.max_memory_ratio):
        if bound is not None and (not math.isfinite(bound) or bound <= 0):
            parser.error("ratios must be finite and positive")
    print(json.dumps(replay(args) if args.step else paired(args), indent=2))
