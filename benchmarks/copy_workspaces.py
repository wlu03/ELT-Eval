"""Compare fresh project and gold staging on two large native DuckDB workloads."""

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapter import workspaces  # noqa: E402


def inventory(directory):
    result = {}
    for file in directory.rglob("*"):
        if file.is_file():
            with file.open("rb") as reader:
                digest = hashlib.file_digest(reader, "sha256").hexdigest()
            result[file.relative_to(directory)] = (file.stat().st_size, digest)
    return result


def private_bytes(directory):
    """APFS bytes freed immediately if the copies were deleted, excluding directory metadata."""
    if sys.platform != "darwin":
        return None
    import ctypes

    # sys/attr.h -- struct attrlist with ATTR_CMN_RETURNED_ATTRS and
    # ATTR_CMNEXT_PRIVATESIZE, queried with FSOPT_ATTR_CMN_EXTENDED.
    getattrlist = ctypes.CDLL(None).getattrlist
    getattrlist.argtypes = (
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_ulong,
    )
    request = struct.pack("=HH5I", 5, 0, 0x80000000, 0, 0, 0, 8)
    data = ctypes.create_string_buffer(32)
    total = 0
    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        if getattrlist(os.fsencode(path), request, data, len(data), 0x20):
            return None
        length, _, _, _, _, returned, size = struct.unpack("=6Iq", data.raw)
        if length != len(data) or returned != 8 or size < 0:
            return None
        total += size
    return total


def write_result(destination):
    """Exercise copy-on-write by checkpointing one result on a disposable copy."""
    import duckdb

    db = max(destination.rglob("*.duckdb"), key=lambda path: path.stat().st_size)
    with duckdb.connect(str(db), config={"threads": 1, "enable_external_access": False}) as con:
        con.execute("CREATE TABLE benchmark_result AS SELECT i, i % 17 AS g FROM range(10000) t(i)")
        con.execute("CHECKPOINT")
        if con.execute("SELECT count(*) FROM benchmark_result").fetchone() != (10000,):
            raise ValueError("copied database did not accept the result")


def measure(source, runs, temp_root, exercise_write):
    expected = inventory(source)
    manifest = sorted((path.as_posix(), *values) for path, values in expected.items())
    digest = hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest()
    total = sum(size for size, _ in expected.values())
    samples = {"copytree": [], "copy_workspace": []}
    clone = workspaces._clone

    for i in range(runs):
        operations = [("copytree", shutil.copytree), ("copy_workspace", workspaces.copy_workspace)]
        for label, copy in operations[:: 1 if i % 2 == 0 else -1]:
            cloned = 0

            def track(src, dest):
                nonlocal cloned
                success = clone(src, dest)
                # Count only the source tree, excluding the small filesystem probe.
                if success and Path(src).is_relative_to(source):
                    cloned += total if src == source else Path(src).stat().st_size
                return success

            with (
                tempfile.TemporaryDirectory(dir=temp_root) as temp,
                patch.object(workspaces, "_clone", track),
            ):
                destination = Path(temp) / "workspace"
                start, cpu = time.perf_counter(), time.process_time()
                copy(source, destination)
                wall, cpu = time.perf_counter() - start, time.process_time() - cpu
                if inventory(destination) != expected:
                    raise ValueError("staged files differ")
                for relative in expected:
                    if (source / relative).samefile(destination / relative):
                        raise ValueError("staging shared an inode with the original")
                private = private_bytes(destination)
                if exercise_write:
                    write_result(destination)
                edited = private_bytes(destination) if exercise_write else None
                samples[label].append((wall, cpu, cloned, private, edited))
    if inventory(source) != expected:
        raise ValueError("the original project changed during the replay")
    for label, timings in samples.items():
        wall, cpu, cloned, private, edited = (
            statistics.median(samples) if None not in samples else None for samples in zip(*timings)
        )
        yield dict(
            directory=source.relative_to(ROOT).as_posix(),
            sha256=digest,
            mode=label,
            runs=runs,
            wall_s=wall,
            cpu_s=cpu,
            cloned_bytes=cloned,
            files=len(expected),
            private_bytes=private,
            after_write_private_bytes=edited,
            logical_bytes=total,
        )


def summarize(rows, exercise_write):
    metrics = {}
    for key in (
        "files",
        "wall_s",
        "cpu_s",
        "logical_bytes",
        "private_bytes",
        "after_write_private_bytes",
    ):
        pair = {}
        for mode, label in (("copytree", "before"), ("copy_workspace", "after")):
            values = [row[key] for row in rows if row["mode"] == mode]
            pair[label] = sum(values) if None not in values else None
        old, new = pair["before"], pair["after"]
        if old is not None and new is not None:
            pair["factor"] = old / new if new else None
            pair["reduction_pct"] = 100 * (1 - new / old) if old else None
        metrics[key] = pair
    return dict(
        benchmark="workspace_copy",
        aggregation="sum of per-directory medians",
        directories=len(rows) // 2,
        exercise_write=exercise_write,
        runs=rows[0]["runs"],
        metrics=metrics,
        observations=rows,
    )


def check_reference(report, saved):
    def signature(data):
        return sorted(
            (r["mode"], r["directory"], r["files"], r["logical_bytes"], r["sha256"])
            for r in data["observations"]
        )

    if (
        saved["benchmark"] != report["benchmark"]
        or saved["exercise_write"] != report["exercise_write"]
        or signature(saved) != signature(report)
    ):
        raise ValueError("workspace files or write workload differ from the reference")


def check_ratio(report, key, limit):
    if limit is None:
        return
    pair = report["metrics"][key]
    if pair["after"] is None or pair["before"] is None:
        raise ValueError(f"{key} is unavailable on this volume")
    if pair["after"] > limit * pair["before"]:
        raise ValueError(f"{key} exceeds {limit:g} times the paired copytree measurement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--temp-root", type=Path, help="Use the same filesystem as the real run")
    parser.add_argument(
        "--exercise-write", action="store_true", help="Checkpoint a 10,000-row table in each copy"
    )
    parser.add_argument("--summary", action="store_true", help="Print one aggregate JSON report")
    parser.add_argument("--reference", type=Path, help="Require the same inputs as this summary")
    parser.add_argument(
        "--max-time-ratio", type=float, help="Maximum wall and CPU time relative to copytree"
    )
    parser.add_argument(
        "--max-private-ratio", type=float, help="Maximum private allocation relative to copytree"
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    for limit in (args.max_time_ratio, args.max_private_ratio):
        if limit is not None and (not math.isfinite(limit) or limit < 0):
            parser.error("ratio limits must be finite and nonnegative")
    rows = []
    for bench, directory, task in (
        ("Spider2/spider2-dbt", "examples", "airbnb001"),
        ("DAComp/dacomp-de", "tasks", "dacomp-de-evol-026"),
    ):
        for part in (directory, "evaluation_suite/gold"):
            for row in measure(
                ROOT / "source" / bench / part / task,
                args.runs,
                args.temp_root,
                args.exercise_write,
            ):
                rows.append(row)
                if not args.summary:
                    print(json.dumps(row), flush=True)
    report = summarize(rows, args.exercise_write)
    if args.reference:
        check_reference(report, json.loads(args.reference.read_text()))
    for key in ("cpu_s", "wall_s"):
        check_ratio(report, key, args.max_time_ratio)
    check_ratio(report, "private_bytes", args.max_private_ratio)
    if args.exercise_write:
        check_ratio(report, "after_write_private_bytes", args.max_private_ratio)
    if args.summary:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
