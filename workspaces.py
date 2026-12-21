"""Make independent writable copies of native projects and verifier inputs."""

import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path


def _clone(source, destination):
    """Create a new copy-on-write file, or return False if unavailable."""
    if sys.platform == "darwin":
        import ctypes

        # Python 3.12's shutil on macOS copies data with fcopyfile. Request
        # an APFS clone instead. Leave ownership with the current user.
        clonefile = getattr(ctypes.CDLL(None), "clonefile", None)
        if clonefile is None:
            return False
        clone_noownercopy = 0x0002
        return clonefile(os.fsencode(source), os.fsencode(destination), clone_noownercopy) == 0
    if sys.platform.startswith("linux"):
        import fcntl

        if hasattr(fcntl, "FICLONE"):
            with open(source, "rb") as src, open(destination, "xb") as dst:
                try:
                    fcntl.ioctl(dst.fileno(), fcntl.FICLONE, src.fileno())
                except OSError:
                    # Cross-device or non-reflink filesystem. The empty
                    # destination belongs to this copy and can be replaced.
                    return False
            return True
    return False


def _copy_file(source, destination):
    info = os.stat(source, follow_symlinks=False)
    if stat.S_ISREG(info.st_mode) and info.st_size >= 1024 * 1024:
        if _clone(source, destination):
            shutil.copystat(source, destination)
            return destination
    return shutil.copy2(source, destination)


def _regular_tree(root):
    # clonefile preserves symbolic links in directories. copytree's default
    # behavior is to dereference them, so leave those projects to copytree.
    pending = [root]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif not entry.is_file(follow_symlinks=False):
                    return False
    return True


def _can_clone_files(source, destination):
    """Probe with a tiny local file before attempting to clone a large database."""
    if not sys.platform.startswith("linux"):
        return sys.platform == "darwin"
    try:
        device = source.stat().st_dev
        destination.parent.mkdir(exist_ok=True, parents=True)
        if destination.parent.stat().st_dev != device:
            return False
        with tempfile.TemporaryDirectory(dir=destination.parent) as test:
            src = Path(test) / "probe"
            src.write_bytes(b"probe")
            return _clone(src, Path(test) / "copy")
    except OSError:
        return False


def copy_workspace(source: Path, destination: Path) -> Path:
    """Never merge attempts or hard-link files writable by an agent or grader."""
    if sys.platform == "darwin" and not source.is_symlink() and _regular_tree(source):
        # APFS can clone a whole directory in one operation, including the
        # hundreds of tiny SQL and YAML files in a typical dbt project.
        destination.parent.mkdir(exist_ok=True, parents=True)
        if _clone(source, destination):
            return destination
    if not _can_clone_files(source, destination):
        # Use the standard DirEntry fast path on ext4 and cross-device copies.
        return shutil.copytree(source, destination)
    return shutil.copytree(source, destination, copy_function=_copy_file)
