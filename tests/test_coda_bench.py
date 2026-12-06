import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adapter import coda_bench
from runner import command

_HAS_SOURCE = (coda_bench.REPO / "data/coda_bench.json").is_file()
_COMMUNITY = coda_bench.REPO / "datasets/communities/community_51/full_community"


@unittest.skipUnless(_HAS_SOURCE, "Clone CoDA-Bench with setup.sh")
class CoDABenchTests(unittest.TestCase):
    def test_public_roster_is_available_before_archive_installation(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"CODA_BENCH_DATA_DIR": temp}):
            records = json.loads((coda_bench.REPO / "data/coda_bench.json").read_text())
            expected = sorted((str(row["instance_id"]) for row in records), key=int)
            self.assertEqual(coda_bench.tasks(coda_bench.DEFAULT_DB), expected)
            self.assertEqual(coda_bench.tasks("duckdb"), [])

    def test_missing_archive_rejects_before_starting_agent(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"CODA_BENCH_DATA_DIR": temp}), \
                patch.object(coda_bench, "_runtime") as runtime, \
                patch.object(coda_bench, "run_agent") as agent:
            with self.assertRaisesRegex(FileNotFoundError, r"setup_dataset\.py --community community_51"):
                coda_bench.run("360", Path(temp) / "attempt", None, coda_bench.DEFAULT_DB)
        runtime.assert_not_called()
        agent.assert_not_called()

    def test_native_grader_scores_exact_wrong_and_missing_answers(self):
        task = next(row for row in json.loads((coda_bench.REPO / "data/coda_bench.json").read_text())
                    if row["instance_id"] == 360)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            answers = [task["answer"], "unrelated answer", ""]
            correct, wrong, missing = [coda_bench._evaluate(task, answer, output) for answer in answers]

        self.assertEqual((correct["exact_accuracy"], correct["numeric_accuracy"]), (1.0, 1.0))
        self.assertEqual((wrong["exact_accuracy"], wrong["numeric_accuracy"]), (0.0, 0.0))
        self.assertEqual((missing["n_pred"], missing["missing_ids"]), (0, [360]))

    def test_result_cannot_read_a_host_path_outside_the_submission(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            private = directory / "private.txt"
            private.write_text("private")
            workspace = directory / "workspace"
            workspace.mkdir()
            (workspace / "result.txt").symlink_to(private)
            self.assertEqual(coda_bench._read_answer(workspace), "")

    @unittest.skipUnless(os.environ.get("ELT_EVAL_DOCKER_TESTS") == "1" and _COMMUNITY.is_dir(),
                         "Opt into Docker tests after installing community_51")
    def test_released_csv_grades_a_scripted_correct_and_wrong_answer(self):
        script = """\
import sys
from pathlib import Path

import pandas as pd

for source in Path('/data').rglob('*.csv'):
    data = pd.read_csv(source)
    if 'employment_type' in data:
        break
else:
    raise RuntimeError('No employment_type column in released data')
frequency = data['employment_type'].value_counts()
share = 100 * (len(data) - frequency.iloc[0]) / len(data)
answer = f'{share + float(sys.argv[1]):.1f}%'
Path('/workspace/result.txt').write_text(answer + '\\n')
"""
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"CODA_BENCH_DATA_DIR": str(coda_bench.REPO / "datasets")}):
            for offset, expected in [(0, 1.0), (1, 0.0)]:
                with self.subTest(offset=offset):
                    def scripted_agent(name, prompt, workdir, output, model, *, timeout):
                        self.assertEqual(workdir, "/workspace")
                        self.assertIn("What percentage of records are not in the majority employment type?", prompt)
                        self.assertIn("Write your final answer to /workspace/result.txt", prompt)
                        command("docker", "exec", name, "python", "-c", script, offset, timeout=60)
                        return {"finished": True}

                    with patch.object(coda_bench, "run_agent", scripted_agent):
                        result = coda_bench.run("360", Path(temp) / str(offset), None, coda_bench.DEFAULT_DB)
                    native = result["native_result"]
                    self.assertEqual(result["status"], "evaluated")
                    self.assertIsNone(result["discovery_accuracy"])
                    self.assertEqual((native["exact_accuracy"], native["numeric_accuracy"]), (expected, expected))
