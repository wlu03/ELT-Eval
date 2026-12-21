"""Private, image-initialized worker directories on the same filesystem as the runs."""

from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import tempfile
from uuid import uuid4

STORAGE_ENV = "ELT_EVAL_WORKER_STORAGE"
CLEANER = "python:3.11-slim"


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
    volumes = {}
    try:
        for target in targets:
            folder = scratch / target.lstrip("/")
            folder.mkdir(mode=0o700)
            name = "elt-eval-scratch-" + uuid4().hex
            command("docker", "volume", "create", "--driver", "local",
                    "--label", "elt.eval.scratch=true", "--opt", "type=none",
                    "--opt", "o=bind", "--opt", f"device={folder}", name, timeout=30)
            volumes[target] = name
        yield volumes
    finally:
        # Never delete a backing directory while a volume may still be in use.
        with ExitStack() as releases:
            for name in volumes.values():
                releases.callback(command, "docker", "volume", "rm", name, timeout=60)
        command("docker", "run", "--pull=never", "--rm", "--network=none", "--read-only",
                "--cap-drop=ALL", "--cap-add=DAC_OVERRIDE", "--cap-add=FOWNER",
                "--security-opt=no-new-privileges", "--entrypoint", "python3",
                "--mount", f"type=bind,src={scratch},dst=/scratch", helper, "-IB", "-c",
                "import shutil, pathlib; "
                "[shutil.rmtree(p) for p in pathlib.Path('/scratch').iterdir()]",
                timeout=180)
        scratch.rmdir()
