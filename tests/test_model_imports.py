import tempfile
import unittest
from pathlib import Path

import model_queue as queue


class ImportedResultsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.source = root / "source" / "task-repeat-01" / "task"
        self.copy = root / "local" / "task-repeat-01" / "task"
        self.source.mkdir(parents=True)
        (self.source / "result.json").write_text('{"score": 1}')
        (self.source / "trace").mkdir()
        (self.source / "trace" / "partial.jsonl").write_text("one")
        (self.source.parent / "summary.json").write_text("{}")

    def test_repeat_is_copied_once_and_source_is_unchanged(self):
        for _ in range(2):
            self.assertEqual(queue.copy_import(self.copy, self.source), "copy")
        self.assertEqual((self.copy.parent / "summary.json").read_text(), "{}")
        trace = self.copy / "trace" / "partial.jsonl"
        self.assertEqual(trace.read_text(), "one")
        trace.write_text("two")
        self.assertEqual((self.source / "trace" / "partial.jsonl").read_text(), "one")
        with self.assertRaises(ValueError):
            queue.copy_import(self.copy, self.source)
        self.assertEqual(trace.read_text(), "two")

    def test_changed_grade_fails_startup_check(self):
        queue.copy_import(self.copy, self.source)
        (self.copy / "result.json").write_text('{"score": 0}')
        with self.assertRaises(ValueError):
            queue.check_import(self.copy, self.source)

    def test_external_link_is_never_published(self):
        (self.source / "linked").symlink_to(self.source.parent / "summary.json")
        with self.assertRaises(ValueError):
            queue.copy_import(self.copy, self.source)
        self.assertFalse(self.copy.parent.exists())

    def test_legacy_link_must_resolve_to_the_exact_source(self):
        self.copy.parent.mkdir(parents=True)
        self.copy.symlink_to(self.source, target_is_directory=True)
        self.assertEqual(queue.check_import(self.copy, self.source), "link")
        with self.assertRaises(ValueError):
            queue.check_import(self.copy, self.source.parent)
