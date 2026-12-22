"""Compare the old and new SWE tool setup in fresh launchers, with offline pip."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "agents")]
import swe_tools as tools  # noqa: E402

BUNDLES = ROOT / "source/ELT-Bench/agents/SWE-agent/tools"
NAMES = ["registry", "defaults", "search", "edit_replace", "submit"]
WHEELS = "/tmp/elt-eval-swe-wheels"
TARGET = "/tmp/native tools"
VERIFY = """
from pathlib import Path
import hashlib,json,os,sys
proof = hashlib.sha256()
count = 0
for directory in sys.argv[1:]:
    root = Path(directory)
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        assert path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid()
        proof.update(json.dumps([str(path.relative_to(root)), path.stat().st_mode & 0o777,
                    hashlib.sha256(path.read_bytes()).hexdigest()]).encode())
        count += 1
print(count,proof.hexdigest())
"""


def docker(*args, **options):
    return subprocess.run(
        ["docker", *args], timeout=120, check=True, stdout=subprocess.PIPE, **options
    ).stdout


@contextmanager
def sandbox(lifetime=240):
    container = (
        docker(
            "run",
            "--detach",
            "--pull=never",
            "--network=none",
            "--cap-drop=ALL",
            "--user=65534:65534",
            "--read-only",
            "--tmpfs",
            "/tmp:mode=1777,size=96m",
            "--memory=320m",
            "--cpus=1",
            "--entrypoint=sleep",
            "python:3.12-slim",
        str(lifetime),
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


def original_upload(container, path, target):
    with tempfile.TemporaryFile() as stream:
        with tarfile.open(fileobj=stream, mode="w") as archive:
            archive.add(path, arcname=".")
        stream.seek(0)
        docker("exec", container, "mkdir", "-p", "--", target)
        docker(
            "exec",
            "-i",
            container,
            "tar",
            "--no-same-owner",
            "--no-overwrite-dir",
            "-xf",
            "-",
            "-C",
            target,
            stdin=stream,
        )


async def grouped(container):
    sender = tools.BundleUploads(container, WHEELS, TARGET)
    await asyncio.gather(*(sender.upload(BUNDLES / name, f"{TARGET}/{name}") for name in NAMES))


def host_cpu():
    return time.process_time() + sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])


def measure(args):
    with sandbox() if args.docker else nullcontext() as container, ExitStack() as stack:
        original = args.step == "original"
        start, cpu = time.monotonic(), host_cpu()
        if original:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            tools._resolve(root)
        else:
            data = tools._lint_archive(args.cache)
        wheel_time = time.monotonic() - start
        wheel_cpu = host_cpu() - cpu
        if args.docker:
            if original:
                original_upload(container, root, WHEELS)
                for name in NAMES:
                    with tempfile.TemporaryDirectory() as directory:
                        bundle = tools.prepare_bundle(BUNDLES / name, directory, WHEELS)
                        original_upload(container, bundle, f"{TARGET}/{name}")
            else:
                tools._extract(container, WHEELS, input=data)
                asyncio.run(grouped(container))
        elapsed, cost = time.monotonic() - start, host_cpu() - cpu
        peak = max(
            resource.getrusage(who).ru_maxrss
            for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        )
        if original:
            items = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.glob("*/*.whl")}
        else:
            items = wheel_files(data)
        filenames = sorted(
            (name, len(b), hashlib.sha256(b).hexdigest()) for name, b in items.items()
        )
        identity = dict(
            wheels=len(items),
            wheel_bytes=sum(map(len, items.values())),
            wheel_sha256=hashlib.sha256(json.dumps(filenames).encode()).hexdigest(),
        )
        if args.docker:
            count, proof = docker(
                "exec", container, "python", "-I", "-c", VERIFY, WHEELS, TARGET
            ).split()
            identity.update(files=int(count), sha256=proof.decode())
        return dict(
            identity=identity,
            wall_s=elapsed,
            cpu_s=cost,
            wheels_s=wheel_time,
            wheels_cpu_s=wheel_cpu,
            peak_rss_bytes=peak * (1 if sys.platform == "darwin" else 1024),
        )


def wheel_files(data):
    if hashlib.sha256(data).hexdigest() != tools.LINT_ARCHIVE_SHA256:
        raise ValueError("unexpected lint archive")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        return {entry.name: archive.extractfile(entry).read() for entry in archive}


def paired(args):
    expected = json.loads(args.reference.read_bytes())["identity"] if args.reference else None
    rows = {name: [] for name in ("original", "cold", "warm")}
    data = args.archive.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, content in wheel_files(data).items():
            (root / Path(name).name).write_bytes(content)
        os.environ.update(
            PIP_NO_INDEX="1",
            PIP_FIND_LINKS=root.as_uri(),
            PIP_CONFIG_FILE=os.devnull,
            PIP_NO_CACHE_DIR="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for run in range(args.runs):
            for mode in list(rows) if run % 2 == 0 else reversed(rows):
                cached = root / "editor.tar"
                if mode == "warm":
                    cached.write_bytes(data)
                else:
                    cached.unlink(missing_ok=True)
                command = [
                    sys.executable,
                    "-B",
                    __file__,
                    *sys.argv[1:],
                    "--step",
                    mode,
                    "--cache",
                    str(cached),
                ]
                result = json.loads(subprocess.check_output(command))
                current = result.pop("identity")
                if expected is not None and current != expected:
                    raise ValueError("wheel or tool bytes, modes or names differ")
                expected = current
                if mode == "cold" and cached.read_bytes() != data:
                    raise ValueError("cache not populated correctly")
                rows[mode].append(result)
                print(run + 1, mode, round(result["wall_s"], 4), file=sys.stderr, flush=True)
    summary = {
        k: {f: statistics.median(r[f] for r in results) for f in results[0]}
        for k, results in rows.items()
    }
    if args.max_warm_ratio:
        for field in ("wall_s", "cpu_s"):
            if summary["warm"][field] > args.max_warm_ratio * summary["original"][field]:
                raise ValueError(f"warm setup exceeded the requested {field} ratio")
    return dict(
        benchmark="eval_swe_setup",
        runs=args.runs,
        docker=args.docker,
        identity=expected,
        cache_bytes=len(data),
        **summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=tools.cache_path())
    parser.add_argument("--docker", action="store_true")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--max-warm-ratio", type=float)
    parser.add_argument("--step", choices=("original", "cold", "warm"), help=argparse.SUPPRESS)
    parser.add_argument("--cache", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.runs < 1 or (
        args.max_warm_ratio is not None
        and not (math.isfinite(args.max_warm_ratio) and args.max_warm_ratio > 0)
    ):
        parser.error("expected positive run count and ratio")
    print(json.dumps(measure(args) if args.step else paired(args), indent=2))
