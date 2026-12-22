"""Stage the offline linter and native tool bundles as the container user."""

import asyncio
import hashlib
import importlib.util
import io
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from contextlib import suppress
from functools import cache
from pathlib import Path

PYTHON38_FLAKE8 = "7.1.2"
DEFAULT_FLAKE8 = "7.3.0"
# Digest of the eight public wheels in deterministic ustar order. See
# benchmarks/swe_setup.py for the dependency versions and reproducible check.
LINT_ARCHIVE_SHA256 = "954c17a642300286eee8ae98458900344466af66e79994641c9f4c58affb04a8"


def _resolve(root):
    env = os.environ.copy()
    if importlib.util.find_spec("pip") is None:
        # The pilot interpreter includes the bundled wheel but no pip module.
        import ensurepip
        wheel = next((Path(ensurepip.__file__).parent / "_bundled").glob("pip-*.whl"))
        env["PYTHONPATH"] = str(wheel)
    # Keep each wheel set separate for the older resolver on Python 3.8.
    for python_version, flake8_version in (("3.8.10", PYTHON38_FLAKE8), ("3.9", DEFAULT_FLAKE8)):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--disable-pip-version-check",
                "--only-binary=:all:",
                "--dest",
                str(root / flake8_version),
                "--python-version",
                python_version,
                f"flake8=={flake8_version}",
            ],
            check=True,
            timeout=90,
            env=env,
            capture_output=True,
        )


def _download_lint_archive():
    """Resolve both editor profiles using the launcher's pip configuration."""
    with tempfile.TemporaryDirectory(prefix="elt-eval-swe-wheels-") as folder:
        root = Path(folder)
        _resolve(root)
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for path in sorted(root.glob("*/*.whl")):
                item = tarfile.TarInfo(path.relative_to(root).as_posix())
                item.size = path.stat().st_size
                with path.open("rb") as source:
                    archive.addfile(item, source)
        return stream.getvalue()


@cache
def _lint_wheels():
    """Reuse only a known complete archive. No task data enters this cache."""
    return _lint_archive(cache_path())


def cache_path():
    root = Path(__file__).resolve().parents[1] / ".state/swe-wheels"
    filename = f"{PYTHON38_FLAKE8}-{DEFAULT_FLAKE8}-{LINT_ARCHIVE_SHA256}.tar"
    return root / filename


def _lint_archive(path):
    if path.is_file() and not path.is_symlink():
        with suppress(OSError), path.open("rb") as handle:
            data = handle.read(1 << 20)
            if hashlib.sha256(data).hexdigest() == LINT_ARCHIVE_SHA256:
                return data
    data = _download_lint_archive()
    # Other pip indexes or updated transitive wheels still work as before.
    # Only persist the measured set. A read-only checkout needs no special setup.
    if hashlib.sha256(data).hexdigest() == LINT_ARCHIVE_SHA256:
        with suppress(OSError):
            path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / "archive"
                staged.write_bytes(data)
                staged.replace(path)
    return data


def _extract(container, destination, **source):
    # Use the container user even in cap-dropped sandboxes. Keep the path
    # separate from the fixed shell command.
    command = 'mkdir -p -- "$1" && exec tar --no-same-owner --no-overwrite-dir -xf - -C "$1"'
    subprocess.run(
        ["docker", "exec", "-i", container, "sh", "-c", command, "sh", destination],
        **source,
        check=True,
        timeout=120,
    )


def install_wheels(container):
    wheelhouse = "/tmp/elt-eval-swe-wheels"
    _extract(container, wheelhouse, input=_lint_wheels())
    return wheelhouse


def prepare_bundle(source, directory, wheelhouse):
    if source.name not in {"submit", "edit_replace"}:
        return source
    bundle = Path(directory) / source.name
    shutil.copytree(source, bundle, symlinks=True)
    if source.name == "submit":
        # External graders consume the workspace itself.
        (bundle / "bin/submit").write_text(
            'printf "%s\\n" "<<SUBMISSION||" "Workspace submitted." "||SUBMISSION>>"\n'
        )
    else:
        path = bundle / "install.sh"
        script = path.read_text()
        if "pip install flake8" not in script:
            raise RuntimeError("The upstream SWE editor installer changed")
        select_version = (
            f'import sys; print("{PYTHON38_FLAKE8}" if sys.version_info < (3, 9) '
            f'else "{DEFAULT_FLAKE8}")'
        )
        install = (
            f"elt_eval_flake8_version=$(python -c {shlex.quote(select_version)}) &&\n"
            f'    python -m pip install --no-index --find-links "{wheelhouse}/$elt_eval_flake8_version" '
            '"flake8==$elt_eval_flake8_version"'
        )
        path.write_text(script.replace("pip install flake8", install))
    return bundle


class BundleUploads:
    """The native SWE tool handler requests its directories together using gather."""

    def __init__(self, container, wheelhouse, root="/root/tools"):
        self.container = container
        self.wheelhouse = wheelhouse
        self.root = root
        self.pending = None

    async def upload(self, source, destination):
        if (
            source.name not in {"registry", "defaults", "search", "edit_replace", "submit"}
            or source.is_symlink()
            or destination != f"{self.root}/{source.name}"
        ):
            self._send([source], destination, grouped=False)
            return
        if self.pending is None:
            loop = asyncio.get_running_loop()
            self.pending = loop.create_future(), []
            loop.call_soon(self._flush)
        finished, sources = self.pending
        sources.append(source)
        await asyncio.shield(finished)

    def _flush(self):
        finished, sources = self.pending
        self.pending = None
        try:
            self._send(sources, self.root, grouped=True)
        except Exception as error:
            finished.set_exception(error)
        else:
            finished.set_result(None)

    def _send(self, sources, destination, *, grouped):
        with tempfile.TemporaryFile() as staged:
            with tarfile.open(fileobj=staged, mode="w") as archive:
                for source in sources:
                    with tempfile.TemporaryDirectory(prefix="elt-eval-swe-tool-") as directory:
                        bundle = prepare_bundle(source, directory, self.wheelhouse)
                        archive.add(bundle, arcname=source.name if grouped else ".")
            staged.seek(0)
            _extract(self.container, destination, stdin=staged)
