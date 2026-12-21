"""Summarize local Eval usage logs. No prompts, answers or model access."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cutoff(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("a time zone is required")
    return result.astimezone(timezone.utc)


def logs(root, through):
    """Only runner-owned paths. Ignore ad hoc files and solver submissions."""
    patterns = (
        "*/*/*/model_usage.jsonl",
        "ade-bench/*/*/native__none/*/*/agent-logs/model_usage.jsonl",
    )
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            relative = path.relative_to(root)
            run = root.joinpath(*relative.parts[:2])
            manifest = run / "manifest.json"
            if not manifest.is_file() or manifest.is_symlink() or not path.is_file():
                continue
            if path.resolve() != root.resolve() / relative:
                continue
            if through and path.stat().st_mtime > through.timestamp():
                continue
            yield path, json.loads(manifest.read_bytes())


def sample_log(path):
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            for field in ("input_tokens", "output_tokens"):
                if type(row[field]) is not int or row[field] < 0:
                    raise ValueError(f"invalid {field}")
            yield row


def mini_trajectory(path, manifest):
    if manifest.get("requested_model") != "inkling-mini" or manifest.get("agent") != "swe":
        return None
    directory = path.parent
    trace = directory / "swe/attempt/attempt.traj"
    if trace.is_file() and trace.resolve() == directory.resolve() / "swe/attempt/attempt.traj":
        return trace
    return None


def summarize(root, through):
    calls = []
    benchmarks = set()
    counters = dict(
        completed_logs=0,
        mini_histories=0,
        requests=0,
        input_tokens=0,
        output_tokens=0,
        length_stops=0,
    )
    for path, manifest in logs(root, through):
        count = 0
        run = root.joinpath(*path.relative_to(root).parts[:2])
        benchmarks.add(manifest["benchmark"])
        counters["completed_logs"] += int((run / "summary.json").is_file())
        counters["mini_histories"] += int(mini_trajectory(path, manifest) is not None)
        for row in sample_log(path):
            count += 1
            counters["input_tokens"] += row["input_tokens"]
            counters["output_tokens"] += row["output_tokens"]
            counters["length_stops"] += int(row.get("stop_reason") == "length")
        calls.append(count)
        counters["requests"] += count
    if not calls:
        raise ValueError("no local model usage records found")
    return dict(
        through_utc=through.isoformat() if through else None,
        benchmarks=len(benchmarks),
        logs=len(calls),
        **counters,
        median_requests=statistics.median(calls),
        p90_requests=sorted(calls)[math.ceil(len(calls) * 0.9) - 1],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--through", type=cutoff, help="Include logs last written by this timestamp."
    )
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.through), indent=2))
