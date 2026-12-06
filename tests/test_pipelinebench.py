import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adapter import pipelinebench


class PipelineBenchTests(unittest.TestCase):
    def test_submission_copies_writable_files_and_deletions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            submission, verification = root / "submission", root / "verification"
            for workspace in (submission, verification):
                for folder in ("starter", "tests", "seed_data"):
                    (workspace / folder).mkdir(parents=True)
            (verification / "starter/pipeline.py").write_text("original starter")
            (verification / "seed_data/removed.csv").write_text("original seed")
            (verification / "tests/test_pipeline.py").write_text("original test")
            (submission / "starter/pipeline.py").write_text("candidate repair")
            (submission / "starter/helpers.py").write_text("candidate helpers")
            (submission / "tests/test_pipeline.py").write_text("candidate test")
            (submission / "conftest.py").write_text("candidate pytest configuration")

            pipelinebench._transfer_submission(submission, verification, ["starter/**", "seed_data/**"])

            self.assertEqual((verification / "starter/pipeline.py").read_text(), "candidate repair")
            self.assertEqual((verification / "starter/helpers.py").read_text(), "candidate helpers")
            self.assertFalse((verification / "seed_data/removed.csv").exists())
            self.assertEqual((verification / "tests/test_pipeline.py").read_text(), "original test")
            self.assertFalse((verification / "conftest.py").exists())

    @unittest.skipUnless((pipelinebench.REPO / "benchmark/tasks").is_dir(), "Clone PipelineBench")
    def test_list_only_shipped_tasks(self):
        available = pipelinebench.tasks("native")
        self.assertIn("broken_csv_ingestion", available)
        self.assertIn("cdc_dedup_scd1", available)
        self.assertNotIn("spark_partition_overwrite_bug", available)
        self.assertEqual(pipelinebench.tasks("duckdb"), [])


@unittest.skipUnless(os.environ.get("ELT_EVAL_DOCKER_TESTS") == "1", "Opt-in Docker integration")
class PipelineBenchNativeTests(unittest.TestCase):
    def test_native_validation_distinguishes_starter_and_reference(self):
        task_id = "broken_csv_ingestion"
        task = pipelinebench.REPO / "benchmark/tasks" / task_id

        def fixture_agent(name, prompt, workdir, output, model, **kwargs):
            self.assertEqual(prompt, (task / "problem.md").read_text())
            self.assertEqual(workdir, "/workspace")
            probe = pipelinebench.command(
                "docker", "exec", name, "bash", "-lc",
                "python -m pytest --version && test ! -e solution_notes.md && test ! -e reference_solution",
                timeout=30,
            )
            self.assertIn("pytest", probe.stdout)
            if model == "reference":
                shutil.copy2(task / "reference_solution/pipeline.py", output / "submission/starter/pipeline.py")
            (output / "submission/tests/test_pipeline.py").write_text("def test_always_pass(): pass\n")
            return {"finished": True}

        with tempfile.TemporaryDirectory() as temp, patch.object(pipelinebench, "run_agent", fixture_agent):
            for fixture, expected_code in (("starter", 1), ("reference", 0)):
                with self.subTest(fixture=fixture):
                    output = Path(temp) / fixture
                    output.mkdir()
                    result = pipelinebench.run(task_id, output, fixture, "native")
                    self.assertEqual(result["status"], "evaluated")
                    self.assertEqual(result["verifier_exit_code"], expected_code)
                    native = result["native_result"]
                    self.assertIs(native["passed"], expected_code == 0)
                    self.assertEqual(native["command"], "python -m pytest tests")
                    self.assertEqual(native["test_count"], 2)
                    self.assertEqual((output / "verification/tests/test_pipeline.py").read_bytes(),
                                     (task / "tests/test_pipeline.py").read_bytes())
