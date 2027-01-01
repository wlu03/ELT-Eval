"""Private, image-initialized worker directories on the same filesystem as the runs."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from uuid import uuid4

import repair_policy

STORAGE_ENV = "ELT_EVAL_WORKER_STORAGE"
CLEANER = "python:3.11-slim"
_retain = ContextVar("retain_worker_volume", default=False)


def retain_workspace():
    """Keep this job's named volumes after an unsuccessful snapshot."""
    _retain.set(True)


def worker_slice():
    """Place project containers in the launcher's systemd slice when configured."""
    parent = os.environ.get("ELT_WORKER_SLICE")
    if parent and (not parent.endswith(".slice") or not parent[:-6].isalnum()
                   or not (Path("/sys/fs/cgroup") / parent / "memory.max").is_file()):
        raise RuntimeError("Selected worker slice is unavailable")
    return parent


def prepare_storage(runs):
    """Reject a missing data mount before claiming a job."""
    root = runs.resolve(strict=True) / ".worker-storage"
    if root.parent.stat().st_dev == Path("/").stat().st_dev:
        raise RuntimeError(f"Worker storage would use the system disk: {root}")
    root.mkdir(mode=0o700, exist_ok=True)
    if (root.is_symlink() or not root.is_dir() or root.stat().st_uid != os.getuid()
            or root.stat().st_mode & 0o077 or root.stat().st_dev != root.parent.stat().st_dev):
        raise RuntimeError(f"Expected private worker storage on the runs volume: {root}")
    return root


def enabled():
    return bool(os.environ.get(STORAGE_ENV))


@contextmanager
def worker_volumes(targets):
    """Seed each mount from its image. Detached volumes leave root-owned files behind."""
    if not targets or not enabled():
        yield {}
        return
    from runner import command

    root = Path(os.environ[STORAGE_ENV])
    if root != prepare_storage(root.parent):
        raise RuntimeError("Unexpected worker storage path")
    if any(target not in ("/app", "/tmp", "/seeds") for target in targets):
        raise ValueError("Unexpected worker volume target")
    # Only this trusted helper sees the private parent. Never execute task code for cleanup.
    helper = command("docker", "image", "inspect", "--format", "{{.Id}}", CLEANER,
                     timeout=30).stdout.strip()
    scratch = Path(tempfile.mkdtemp(dir=root, prefix="worker-"))
    token = _retain.set(False)
    volumes = {}
    try:
        for target in targets:
            folder = scratch / target.lstrip("/")
            folder.mkdir(mode=0o700)
            name = "elt-eval-scratch-" + uuid4().hex
            # A client timeout can occur after the daemon has created the volume.
            volumes[target] = name
            command("docker", "volume", "create", "--driver", "local",
                    "--label", "elt.eval.scratch=true", "--opt", "type=none",
                    "--opt", "o=bind", "--opt", f"device={folder}", name, timeout=30)
        yield volumes
    finally:
        retain = _retain.get()
        _retain.reset(token)
        if retain:
            lifecycle("scratch_retained", path=str(scratch), volumes=volumes)
        elif repair_policy.enabled():
            finish_volumes(volumes, scratch, helper)
        else:
            with ExitStack() as releases:
                for name in volumes.values():
                    releases.callback(command, "docker", "volume", "rm", name, timeout=60)
            clean_scratch(command, scratch, helper)


def clean_scratch(command, scratch, helper):
    command("docker", "run", "--pull=never", "--rm", "--network=none", "--read-only",
            "--cap-drop=ALL", "--cap-add=DAC_OVERRIDE", "--cap-add=FOWNER",
            "--security-opt=no-new-privileges", "--entrypoint", "python3",
            "--mount", f"type=bind,src={scratch},dst=/scratch", helper, "-IB", "-c",
            "import shutil, pathlib; "
            "[shutil.rmtree(p) for p in pathlib.Path('/scratch').iterdir()]",
            timeout=180)
    scratch.rmdir()


def lifecycle(event, **details):
    """Append a side-channel audit record, even on an otherwise successful run."""
    line = json.dumps(dict(event=event, time=time.time(), **details))
    path = os.getenv("ELT_EVAL_LIFECYCLE")
    if path:
        try:
            with open(path, "a") as f:
                f.write(line + "\n")
            return
        except OSError:
            pass
    print(line, file=sys.stderr, flush=True)


def release(kind, name):
    """Only release resources created by this attempt. Absence must be verified."""
    from runner import command
    if kind not in ("container", "volume"):
        raise ValueError("Unrecognized Docker resource")
    flags = ["-f"] if kind == "container" else []
    for n, delay in enumerate((0, 1, 3, 8), 1):
        if delay:
            time.sleep(delay)
        try:
            command("docker", kind, "rm", *flags, name, check=False, timeout=60)
            status = command("docker", kind, "inspect", "--format", "{{.Name}}", name,
                             check=False, timeout=20)
            missing = ("no such " + kind, "no such object")
            if status.returncode and name in status.stderr and any(
                    token in status.stderr.lower() for token in missing):
                lifecycle("released", kind=kind, name=name, attempts=n)
                return True
        except (RuntimeError, OSError):
            pass
        lifecycle("release_unverified", kind=kind, name=name, attempt=n)
    lifecycle("cleanup_pending", kind=kind, name=name)
    return False


def finish_volumes(volumes, scratch, helper):
    from runner import command
    # An attached or unverified volume must always retain its backing directory.
    released = [release("volume", name) for name in volumes.values()]
    if not all(released):
        lifecycle("scratch_retained", path=str(scratch))
        return
    try:
        clean_scratch(command, scratch, helper)
    except (RuntimeError, OSError) as exc:
        lifecycle("cleanup_pending", kind="scratch", name=str(scratch), error=type(exc).__name__)


def lifecycle_warnings(path):
    """Surface cleanup issues in the result without replacing the original outcome."""
    warnings = []
    try:
        with path.open("rb") as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                except (ValueError, UnicodeError):
                    warnings.append("incomplete_lifecycle_log")
                    continue
                event = entry.get("event") if isinstance(entry, dict) else None
                if event in ("cleanup_pending", "scratch_retained", "submission_incomplete",
                             "client_cleanup_deferred", "partial_snapshot_failed", "unpause_deferred"):
                    warnings.append(event)
    except FileNotFoundError:
        pass
    except OSError:
        warnings.append("unreadable_lifecycle_log")
    return warnings


def pool_memory(cgroup):
    """Avoid treating cold filesystem cache as an active Docker allocation."""
    unit = 2**30
    used = int((cgroup / "memory.current").read_text())
    stats = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
    dirty = sum(int(stats.get(k, 0)) for k in ("file_dirty", "file_writeback", "file_mapped"))
    cold = max(0, min(used, int(stats.get("inactive_file", 0))) - dirty)
    # Count half the cache against the admission budget even if the kernel can
    # reclaim it all. Keep the cgroup hard cap and react to real memory stalls.
    pressure = 0.0
    for line in (cgroup / "memory.pressure").read_text().splitlines():
        if line.startswith("full "):
            pressure = float(dict(kv.split("=") for kv in line.split()[1:])["avg10"])
    return dict(pool_gib=round(used/unit, 2), pool_cold_gib=round(cold/unit, 2),
                admission_gib=round((used - cold / 2)/unit, 2), memory_full_10=pressure)


def memory_limited(health):
    return (health["available_gib"] < 30 or health["admission_gib"] > 80
            or health["memory_full_10"] >= 1.0)
