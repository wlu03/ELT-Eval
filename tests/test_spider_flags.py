import json
import os
from pathlib import Path
import sqlite3
import tempfile
from unittest import TestCase
from unittest.mock import patch

from adapter import spider2_dbt as spider
import evaluation_queue as q
from pilot_flags import refresh


class SpiderFlags(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name)
        self.enterContext(patch.object(spider, "BENCH", self.d))
        self.enterContext(patch.object(q, "ROOT", self.d))
        self.enterContext(patch.object(q, "PILOT1", True))

    def setup_project(self, task, missing_input=False):
        name = spider.DEFERRED_GOLD.get(task, "example.duckdb")
        project = self.d / "examples" / task
        project.mkdir(parents=True)
        (project / "dbt_project.yml").write_text("profile: local")
        (project / "profiles.yml").write_text(
            "local: {target: dev, outputs: {dev: {type: duckdb, path: " + name + "}}}"
        )
        if not missing_input:
            (project / name).touch()
        gold = self.d / "evaluation_suite/gold"
        gold.mkdir(parents=True)
        (gold / "spider2_eval.jsonl").write_text(
            json.dumps(
                dict(instance_id=task, evaluation=dict(func="duckdb_match", parameters=dict(gold=name)))
            )
        )
        (project.parent / "spider2-dbt.jsonl").write_text(
            json.dumps(dict(instance_id=task, instruction="test"))
        )
        self.enterContext(
            patch.dict(os.environ, ELT_EVAL_PROFILE="pilot1", ELT_EVAL_UNGRADED_SPIDER=task)
        )
        return project

    def test_gitcoin_runs_without_input_or_grading(self):
        project = self.setup_project("gitcoin001", True)
        out = self.d / "attempt"
        workspace = out / "submission/gitcoin001"
        workspace.mkdir(parents=True)
        with (
            patch.object(spider, "run_project", return_value=(workspace, dict(finished=True))) as run,
            patch.object(spider, "container") as grader,
            patch.object(spider, "native_prompt", return_value="task"),
        ):
            result = spider.run("gitcoin001", out, "inkling-mini", "duckdb")
            run.assert_called_once()
            grader.assert_not_called()
        self.assertEqual(result["status"], "ungraded")
        self.assertIsNone(result["score"])
        self.assertEqual(set(result["asset_flags"]), {"missing_input", "missing_reference"})
        self.assertFalse((project / "gitcoin.duckdb").exists())
        self.assertTrue((out / "submission/results_metadata.jsonl").is_file())

    def test_missing_gold_preserves_submission(self):
        project = self.setup_project("airbnb002")
        out = self.d / "attempt"
        workspace = out / "submission/airbnb002"
        workspace.mkdir(parents=True)
        agent = dict(finished=True, result="airbnb.duckdb")
        (workspace / "airbnb.duckdb").touch()
        with (
            patch.object(spider, "run_project", return_value=(workspace, agent)),
            patch.object(spider, "container") as grader,
            patch.object(spider, "native_prompt", return_value="task"),
        ):
            result = spider.run("airbnb002", out, "inkling-mini", "duckdb")
            grader.assert_not_called()
        self.assertEqual(result["grading_status"], "deferred")
        self.assertIsNone(result["score"])
        self.assertEqual(set(result["asset_flags"]), {"missing_reference"})
        self.assertTrue((project / "airbnb.duckdb").is_file())
        self.assertEqual(
            json.loads((out / "submission/results_metadata.jsonl").read_text())["answer_type"], "file"
        )

    def test_unlisted_task_still_requires_gold(self):
        self.setup_project("other001")
        with self.assertRaises(FileNotFoundError):
            spider.run("other001", self.d, "inkling-mini", "duckdb")

    def test_missing_input_in_another_project_stays_required(self):
        self.setup_project("biketheft001", True)
        job = dict(
            benchmark="spider2-dbt",
            task="biketheft001",
            harness="swe",
            required_files=[str(f.relative_to(q.ROOT)) for f in q.reqs("spider2-dbt", "biketheft001")],
        )
        self.assertEqual(q.missing(q.allow_pending_grades(job)), "missing_asset")
        with self.assertRaises(FileNotFoundError):
            spider.run("biketheft001", self.d, "inkling-mini", "duckdb")

    def test_incident_log_is_idempotent(self):
        with sqlite3.connect(":memory:") as db:
            db.execute("create table jobs (seq,job,state,worker,output)")
            for seq, agent, bench in ((1, "spider", "spider2-dbt"), (2, "opencode", "ade-bench")):
                task = f"t{seq}"
                folder = self.d / task
                (folder / "pilot_trace").mkdir(parents=True)
                (folder / "result.json").write_text(json.dumps(dict(harness_errors=["test_timeout"])))
                (folder / "pilot_trace/trajectory.jsonl").write_text('{"status":"format_error"}\n')
                job = dict(key=task, task=task, benchmark=bench, harness=agent)
                db.execute(
                    "insert into jobs values(?,?,'error',?,?)",
                    (seq, json.dumps(job), f"worker{seq}", str(self.d)),
                )
            for _ in range(2):
                self.assertEqual(
                    refresh(self.d, db, q.write), {"ade_grader_timeout": 1, "spider_format_error": 1}
                )
        self.assertEqual(len((self.d / "flags/events.jsonl").read_text().splitlines()), 2)
