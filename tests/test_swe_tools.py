"""Offline SWE setup and syntax validation contracts."""

import asyncio
import hashlib
import os
import shutil
import tarfile
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
import swe_syntax  # noqa: E402
import swe_tools  # noqa: E402


class WheelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "cache/tools.tar"
        self.payload = b"complete archive"
        self.enterContext(
            patch.object(swe_tools, "LINT_ARCHIVE_SHA256", hashlib.sha256(self.payload).hexdigest())
        )
        self.resolve = self.enterContext(
            patch.object(swe_tools, "_download_lint_archive", return_value=self.payload)
        )

    def test_cold_verified_hit_and_repair(self):
        self.assertEqual(swe_tools._lint_archive(self.path), self.payload)
        self.assertEqual(swe_tools._lint_archive(self.path), self.payload)
        self.resolve.assert_called_once()
        self.path.write_bytes(b"corrupt")
        self.assertEqual(swe_tools._lint_archive(self.path), self.payload)
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual(self.resolve.call_count, 2)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_different_resolution_and_failed_writes_are_usable_for_current_run(self):
        self.resolve.return_value = b"alternate mirror"
        self.assertEqual(swe_tools._lint_archive(self.path), b"alternate mirror")
        self.assertFalse(self.path.exists())
        self.resolve.return_value = self.payload
        self.path.parent.write_bytes(b"unavailable")
        self.assertEqual(swe_tools._lint_archive(self.path), self.payload)
        self.assertEqual(self.path.parent.read_bytes(), b"unavailable")

    def test_publication_is_atomic_and_cache_symlinks_are_not_followed(self):
        target = self.root / "unrelated"
        target.write_bytes(b"unrelated")
        self.path.parent.mkdir()
        self.path.symlink_to(target)
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(
                list(pool.map(swe_tools._lint_archive, [self.path] * 10)), [self.payload] * 10
            )
        self.assertGreaterEqual(self.resolve.call_count, 1)
        self.assertEqual(target.read_bytes(), b"unrelated")
        self.assertFalse(self.path.is_symlink())
        self.assertEqual(self.path.read_bytes(), self.payload)


class ToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.sender = swe_tools.BundleUploads("container", "/wheels")
        self.sent = []

        def extract(container, destination, *, stdin):
            self.assertEqual(container, "container")
            with tarfile.open(fileobj=stdin) as archive:
                self.sent.append(
                    (
                        destination,
                        {
                            entry.name: archive.extractfile(entry).read()
                            for entry in archive
                            if entry.isfile()
                        },
                    )
                )

        self.enterContext(patch.object(swe_tools, "_extract", extract))

    def bundle(self, name, file="bin/tool", content="untouched"):
        target = self.root / name / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return self.root / name

    async def test_batch_preserves_tool_files_and_applies_native_edit_and_submit_hooks(self):
        sources = [
            self.bundle("registry"),
            self.bundle("submit", "bin/submit"),
            self.bundle("edit_replace", "install.sh", "pip install flake8\n"),
        ]
        await asyncio.gather(
            *(self.sender.upload(src, f"/root/tools/{src.name}") for src in sources)
        )
        ((destination, files),) = self.sent
        self.assertEqual(destination, "/root/tools")
        self.assertEqual(files["registry/bin/tool"], b"untouched")
        self.assertIn(b"<<SUBMISSION||", files["submit/bin/submit"])
        self.assertIn(b"pip install --no-index", files["edit_replace/install.sh"])
        self.assertIn(b"/wheels/", files["edit_replace/install.sh"])
        self.assertEqual((sources[2] / "install.sh").read_text(), "pip install flake8\n")
        self.assertEqual((sources[1] / "bin/submit").read_text(), "untouched")

    async def test_all_callers_observe_batch_failure_and_later_uploads_still_work(self):
        jobs = [
            self.sender.upload(self.bundle("registry"), "/root/tools/registry"),
            self.sender.upload(
                self.bundle("edit_replace", "install.sh"), "/root/tools/edit_replace"
            ),
        ]
        results = await asyncio.gather(*jobs, return_exceptions=True)
        self.assertTrue(all(isinstance(r, RuntimeError) for r in results))
        self.assertFalse(self.sent)
        await self.sender.upload(self.root / "registry", "/root/tools/registry")
        self.assertEqual(len(self.sent), 1)

    async def test_unrecognized_or_moved_bundle_keeps_independent_destination(self):
        for name in ("custom", "search"):
            await self.sender.upload(self.bundle(name), "/tmp/other dir")
        self.assertEqual(self.sent, [("/tmp/other dir", {"./bin/tool": b"untouched"})] * 2)


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "needs Bash and socketpair")
class SyntaxTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"BASH_ENV": os.devnull}))
        self.checker = self.enterContext(closing(swe_syntax.SyntaxChecks("unused", "/tmp")))
        # Exercise the exact framing and parser on synthetic inputs without Docker.
        self.checker.argv = []

    def test_pilot_timeout_covers_relay_and_direct_fallback(self):
        for profile, timeout in (("pilot1", 180), ("", 15)):
            with self.subTest(profile=profile), patch.dict(os.environ, ELT_EVAL_PROFILE=profile):
                with patch("swe_syntax.socket.socketpair") as pair, patch("swe_syntax.subprocess.Popen"):
                    channel, remote = MagicMock(), MagicMock()
                    pair.return_value = channel, remote
                    with closing(swe_syntax.SyntaxChecks("test", "/app")) as checks:
                        checks._start()
                        channel.settimeout.assert_called_once_with(timeout)
                with patch("swe_syntax.subprocess.run") as direct:
                    direct.return_value.returncode = 0
                    swe_syntax.direct(["docker", "exec", "test"], "printf 1")
                    self.assertEqual(direct.call_args.kwargs["timeout"], timeout)

    def test_multiline_diagnostics_and_no_execution(self):
        target = Path(self.enterContext(tempfile.TemporaryDirectory())) / "marker"
        commands = [
            "",
            "echo 'unclosed",
            "if true; then",
            ")\n",
            "echo 'ß 🪶'",
            "cat <<'EOF'\n a\nEOF\n",
            "echo \x00text",
            "a" * 65537,
            "printf '\\n'   ",
            f"touch '{target}'",
        ]
        for command in commands:
            with self.subTest(size=len(command)):
                self.assertEqual(self.checker.check(command), swe_syntax.direct([], command))
        self.assertTrue(self.checker.enabled)
        self.assertFalse(target.exists())

    def test_transport_failure_rechecks_current_command_and_keeps_native_diagnostics(self):
        self.assertIsNone(self.checker.check("true"))
        self.checker.process.kill()
        self.checker.process.wait()
        for command in ("if", "printf x", "echo '"):
            self.assertEqual(self.checker.check(command), swe_syntax.direct([], command))
        self.assertFalse(self.checker.enabled)
        self.assertIsNone(self.checker.process)

    def test_commands_cannot_interleave(self):
        values = ["echo one", "false", "echo '", "{"] * 5
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(
                list(pool.map(self.checker.check, values)),
                [swe_syntax.direct([], s) for s in values],
            )
