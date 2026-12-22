"""Independent writable workspaces and native task discovery."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adapter import workspaces
from adapter import ade_bench, dacomp_de
from benchmarks import copy_workspaces


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.database = self.source / "warehouse.duckdb"
        self.database.write_bytes(b"abcd" * (1024 * 512))
        self.database.chmod(0o600)
        (self.source / "nested").mkdir()
        (self.source / "nested" / "run.py").write_text("print(1)")
        self.target = self.root / "attempt" / "copy"

    def check_copy(self):
        self.assertEqual(workspaces.copy_workspace(self.source, self.target), self.target)
        copy = self.target / self.database.name
        self.assertFalse(copy.samefile(self.database))
        self.assertEqual(copy.stat().st_mode, self.database.stat().st_mode)
        self.assertEqual(copy.read_bytes(), self.database.read_bytes())
        with copy.open("r+b") as writer:
            writer.write(b"new!")
        self.assertEqual(self.database.read_bytes()[:4], b"abcd")
        self.assertEqual((self.target / "nested" / "run.py").read_text(), "print(1)")
        with self.assertRaises(FileExistsError):
            workspaces.copy_workspace(self.source, self.target)
        self.assertEqual(copy.read_bytes()[:4], b"new!")

    def test_copy_is_isolated_and_never_merges(self):
        self.check_copy()

    def test_reference_detects_a_same_size_change_and_requires_the_same_write_check(self):
        def report():
            with patch.object(copy_workspaces, "ROOT", self.root):
                rows = list(copy_workspaces.measure(self.source, 1, self.root, False))
            return copy_workspaces.summarize(rows, False)

        original = report()
        copy_workspaces.check_reference(report(), original)
        with self.assertRaises(ValueError):
            copy_workspaces.check_reference(dict(original, exercise_write=True), original)
        with self.database.open("r+b") as handle:
            handle.write(b"edit")
        with self.assertRaises(ValueError):
            copy_workspaces.check_reference(report(), original)

    def test_allocation_budgets_reject_unavailable_and_regressed_measurements(self):
        pair = {"before": 1000, "after": 100}
        report = {"metrics": {"private_bytes": pair}}
        copy_workspaces.check_ratio(report, "private_bytes", 0.1)
        for allocation in (101, None):
            pair["after"] = allocation
            with self.assertRaises(ValueError):
                copy_workspaces.check_ratio(report, "private_bytes", 0.1)

    def test_unsupported_filesystem(self):
        with (patch.object(workspaces, "_can_clone_files", return_value=True),
              patch.object(workspaces, "_clone", return_value=False) as clone):
            self.check_copy()
            self.assertTrue(clone.called)

    def test_unsupported_mount_skips_large_file_clone_attempts(self):
        with (patch.object(workspaces, "_can_clone_files", return_value=False),
              patch.object(workspaces, "_regular_tree", return_value=False),
              patch.object(workspaces, "_clone", side_effect=AssertionError("unexpected clone"))):
            self.check_copy()

    def test_linked_files_preserve_copytree_semantics(self):
        os.symlink("warehouse.duckdb", self.source / "data")
        self.check_copy()
        data = self.target / "data"
        self.assertFalse(data.is_symlink())
        self.assertFalse(data.samefile(self.database))
        self.assertEqual(data.read_bytes(), self.database.read_bytes())


class NativeMetadataTests(unittest.TestCase):
    def test_ade_validates_one_task_without_a_stale_roster(self):
        valid = (
            "status: ready\nvariants: [{db_type: duckdb, project_type: dbt}]\n"
            "prompts: [{key: base}]\n"
        )
        with tempfile.TemporaryDirectory() as temp, patch.object(ade_bench, "REPO", Path(temp)):
            root = Path(temp) / "tasks"
            for name in ("a", "b"):
                (root / name).mkdir(parents=True)
                (root / name / "task.yaml").write_text(valid)
            self.assertEqual(ade_bench.tasks("duckdb"), ["a", "b"])
            (root / "b" / "task.yaml").write_text("invalid [ syntax: [")
            self.assertEqual(ade_bench._selected_task("a", "duckdb")["status"], "ready")
            for task in ("a/../a", "../a", "/a", "..", "", "unknown"):
                with self.subTest(task=task), self.assertRaises(ValueError):
                    ade_bench._selected_task(task, "duckdb")
            with self.assertRaises(ValueError):
                ade_bench._selected_task("a", "postgresql")
            (root / "a" / "task.yaml").write_text(valid.replace("ready", "draft"))
            with self.assertRaises(ValueError):
                ade_bench._selected_task("a", "duckdb")

    def test_dacomp_config_cache_uses_file_contents(self):
        text = "examples: {a: {database_file: one.db}}"
        self.assertEqual(dacomp_de._examples(text)["a"]["database_file"], "one.db")
        self.assertEqual(
            dacomp_de._examples(text.replace("one", "two"))["a"]["database_file"], "two.db"
        )
