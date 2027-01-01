"""Seal completed traces losslessly. Interrupted writes keep the original data."""

import hashlib
from pathlib import Path
import subprocess


def seal(path: Path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size < 1024**2:
        return 0
    target = path.with_suffix(".jsonl.zst")
    temp = target.with_suffix(".zst.partial")
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with path.open("rb") as f:
        original = hashlib.file_digest(f, "sha256").digest()
    size = path.stat().st_size
    with temp.open("xb") as f:
        subprocess.run(
            ["zstd", "-q", "-1", "-c", str(path)], stdout=f, check=True, timeout=300
        )
    with subprocess.Popen(["zstd", "-qdc", str(temp)], stdout=subprocess.PIPE) as proc:
        digest = hashlib.file_digest(proc.stdout, "sha256").digest()
        proc.stdout.close()
        if proc.wait(timeout=300) or original != digest or path.stat().st_size != size:
            raise RuntimeError("Trace round trip failed")
    target.hardlink_to(temp)
    temp.unlink()
    path.unlink()
    return size - target.stat().st_size
