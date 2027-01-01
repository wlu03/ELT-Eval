import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import model_queue as queue


class AirbyteStartupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        location = patch.object(queue.c, "location", lambda j: self.folder / j["task"])
        location.start()
        self.addCleanup(location.stop)
        self.jobs = {
            1: {"benchmark": "elt-bench", "task": "restaurant"},
            2: {"benchmark": "elt-bench", "task": "shipping"},
            3: {"benchmark": "ade-bench", "task": "airbnb003"},
        }
        self.rows = [
            (i, "original", j["benchmark"], j["task"], "pi",
             "running" if i == 1 else "queued", None)
            for i, j in self.jobs.items()
        ]
        self.log = self.folder / "restaurant" / "stdout.log"
        self.log.parent.mkdir()

    def test_pending_registration_only_holds_other_elt_starts(self):
        self.assertEqual(queue.next_job(self.rows, [], self.jobs), 3)
        self.log.write_text("Starting model on ELT-Bench task restaurant\n")
        self.assertIsNone(queue.next_job(self.rows[:2], [], self.jobs))
        self.assertEqual(queue.next_job(self.rows, [], self.jobs), 3)
        self.assertEqual(queue.next_job(self.rows[1:], [], self.jobs), 2)

    def test_registered_jobs_can_overlap_but_task_isolation_still_applies(self):
        self.log.write_text("Starting isolated Docker sources\n")
        self.assertEqual(queue.next_job(self.rows, [], self.jobs), 2)
        old = [("elt-bench", "shipping", 1)]
        self.assertEqual(queue.next_job(self.rows, old, self.jobs), 3)
        self.assertEqual(len(self.rows), 3)

    def test_any_incomplete_registration_blocks_the_next_one(self):
        self.log.write_text("Starting isolated Docker sources\n")
        rows = self.rows + [(4, "original", "elt-bench", "world", "pi", "running", 1)]
        jobs = {**self.jobs, 4: {"benchmark": "elt-bench", "task": "world"}}
        self.assertEqual(queue.next_job(rows, [], jobs), 3)

    def test_only_zero_request_file_registration_502_matches(self):
        job = self.jobs[1]
        metrics = {"requests": 0}
        self.assertFalse(queue.registration_failed(job, metrics))
        line = ("restaurant: attempt 1 unscored: AirbyteError: Airbyte POST "
                "/api/v1/source_definitions/create_custom failed with HTTP 502\n")
        self.log.write_text(line)
        self.assertTrue(queue.registration_failed(job, metrics))
        self.assertFalse(queue.registration_failed(job, {"requests": 1}))
        self.assertFalse(queue.registration_failed(job, {}))
        self.assertFalse(queue.registration_failed(dict(job, benchmark="ade-bench"), metrics))
        self.log.write_text(line.replace("502", "403"))
        self.assertFalse(queue.registration_failed(job, metrics))
