"""BIRD-CRITIC contracts and opt-in replay against PostgreSQL 14.12."""

import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from adapter import bird_critic_pg as bird

HAS_REPO = (bird.REPO / "baseline/data/post_schema.jsonl").is_file()
TASK_ID = "PostgreSQL_0"


@unittest.skipUnless(HAS_REPO, "Run setup.sh to clone BIRD-CRITIC")
class BirdCriticTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.public = self.root / "public.jsonl"
        self.gold = self.root / "pg530-gold.jsonl"
        environment = patch.dict(os.environ, {
            "BIRD_CRITIC_PG_DATA": str(self.public),
            "BIRD_CRITIC_PG_GOLD": str(self.gold),
            "BIRD_CRITIC_PG_DUMPS": str(self.root),
        })
        environment.start()
        self.addCleanup(environment.stop)

    def test_task_roster_and_native_prompt(self):
        self.assertEqual(bird.tasks("duckdb"), [])
        self.assertEqual(len(set(bird.tasks("postgresql"))), 530)
        self.assertIn(TASK_ID, bird.tasks("postgresql"))
        record = {
            "query": "Count open loans.",
            "issue_sql": ["select count(*) from loan"],
            "preprocess_schema": "CREATE TABLE loan (status text);",
            "sol_sql": ["select count(*) from loan where status = 'open'"],
            "test_cases": ["PRIVATE"],
        }
        prompt = bird.native_prompt(record)
        self.assertIn(record["query"], prompt)
        self.assertIn(record["issue_sql"][0], prompt)
        self.assertIn(record["preprocess_schema"], prompt)
        self.assertNotIn(record["sol_sql"][0], prompt)
        self.assertNotIn(record["test_cases"][0], prompt)

    def test_missing_bundle_fails_before_any_runtime_or_agent(self):
        with patch.object(bird, "command") as command, patch.object(bird, "run_agent") as agent:
            with self.assertRaisesRegex(FileNotFoundError, "BIRD_CRITIC_PG_GOLD"):
                bird.run(TASK_ID, self.root, "fixture", "postgresql")
            command.assert_not_called()
            agent.assert_not_called()

    def test_prediction_follows_upstream_split_and_response_rules(self):
        response = {"result": "Proposed repair:\n```sql\nSELECT 1;\n```\n```SQL\nSELECT 2;\n```"}
        self.assertEqual(bird._prediction(self.root, response), ["SELECT 1;", "SELECT 2;"])
        solution = self.root / "solution.sql"
        solution.write_text("SELECT 3;\n[split]\nSELECT 4;\n")
        self.assertEqual(bird._prediction(self.root, response), ["SELECT 3;", "SELECT 4;"])
        solution.unlink()
        solution.symlink_to(self.public)
        with self.assertRaisesRegex(ValueError, "regular workspace file"):
            bird._prediction(self.root, response)

    def test_deferred_run_saves_sql_and_regrades_without_sampling(self):
        self.public.write_text(json.dumps({
            "instance_id": TASK_ID, "db_id": "financial", "query": "Count loans.",
            "issue_sql": "SELECT 0;", "preprocess_sql": [],
        }) + "\n")
        grade_dir = self.root / "late-grade"
        grade_dir.mkdir()
        solved = {"finished": True, "result": "```sql\nSELECT 1;\n```"}
        with patch.object(bird, "_task_dumps", return_value=self.root), \
                patch.object(bird, "_build_image", return_value="fixture"), \
                patch.object(bird, "_database", side_effect=lambda *args: nullcontext("network")), \
                patch.object(bird, "_solve", return_value=solved) as solve, \
                patch.object(bird, "_grade", return_value={"status": "success"}) as grader:
            pending = bird.run(TASK_ID, self.root, "fixture", "postgresql", defer_grading=True)
            self.assertEqual(pending["status"], "awaiting_gold")
            self.assertIsNone(pending["native_reward"])
            grader.assert_not_called()
            prediction = self.root / pending["prediction"]
            self.assertEqual(json.loads(prediction.read_text()), {
                "instance_id": TASK_ID, "pred_sqls": ["SELECT 1;"],
            })
            self.gold.write_text(json.dumps({
                "instance_id": TASK_ID, "sol_sql": ["SELECT 1;"], "test_cases": ["SELECT 1;"],
            }) + "\n")
            evaluated = bird.grade_saved(TASK_ID, prediction, grade_dir, "postgresql")
            self.assertEqual(evaluated["native_reward"], 1)
            self.assertEqual(grader.call_args.args[3], ["SELECT 1;"])
            solve.assert_called_once()

    def test_empty_native_tests_are_rejected(self):
        self.gold.write_text(json.dumps({
            "instance_id": TASK_ID, "sol_sql": ["SELECT 1"], "test_cases": [],
        }) + "\n")
        with self.assertRaisesRegex(ValueError, "nonempty test_cases"):
            bird._input_record(TASK_ID)

    @unittest.skipUnless(os.getenv("ELT_EVAL_DOCKER_TESTS") == "1", "Opt in to native Docker tests")
    def test_native_execution_query_plan_and_fresh_grader(self):
        template = self.root / "financial_template"
        template.mkdir()
        for table in ("district", "client", "account", "disp", "trans", "card", "order"):
            (template / f"{table}.sql").write_text(f'CREATE TABLE "{table}" (id integer);\n')
        (template / "loan.sql").write_text(
            "CREATE TABLE loan (account_id integer PRIMARY KEY, amount integer);\n"
            "INSERT INTO loan SELECT id, id * 2 FROM generate_series(1, 20000) AS id;\n"
            "ANALYZE loan;\n"
        )
        for efficiency in (False, True):
            if efficiency:
                issue = "SELECT count(*) FROM loan WHERE account_id + 0 < 20;"
                reference = "SELECT count(*) FROM loan WHERE account_id < 20;"
                test = ("def test_case(pred_sqls, sol_sqls, db_name, conn):\n"
                        "    assert pred_query_result == [(19,)]\n"
                        "    assert performance_compare_by_qep(pred_sqls, sol_sqls, db_name, conn) == 1")
            else:
                issue = "SELECT sum(amount) FROM loan WHERE account_id = 2;"
                reference = "SELECT sum(amount) FROM loan WHERE account_id <= 2;"
                test = ("def test_case(pred_sqls, sol_sqls, db_name, conn):\n"
                        "    assert pred_query_result == [(15,)]\n"
                        "    assert ex_base(pred_sqls, sol_sqls, db_name, conn) == 1")
            public = {"instance_id": TASK_ID, "db_id": "financial", "issue_sql": [issue],
                      "query": "Repair the controlled loan query.",
                      "preprocess_sql": ["UPDATE loan SET amount=11 WHERE account_id=1;"],
                      "clean_up_sql": []}
            gold = {"instance_id": TASK_ID, "db_id": "financial", "sol_sql": [reference],
                    "test_cases": [test], "efficiency": efficiency}
            self.public.write_text(json.dumps(public) + "\n")
            self.gold.write_text(json.dumps(gold) + "\n")
            for prediction, expected in ((issue, "failed"), (reference, "success")):
                with self.subTest(efficiency=efficiency, expected=expected):
                    output = self.root / f"attempt-{efficiency}-{expected}"
                    output.mkdir()

                    def solve(name, prompt, workdir, out, model, **kwargs):
                        self.assertIn(public["query"], prompt)
                        self.assertNotIn(reference, prompt)
                        command = bird.command(
                            "docker", "exec", "-i", name, "psql", "-XAt", "-v", "ON_ERROR_STOP=1",
                            "-c", "SELECT amount FROM loan WHERE account_id=1;", timeout=30,
                        )
                        self.assertEqual(command.stdout.strip(), "11")
                        bird.command("docker", "exec", name, "psql", "-c",
                                     "UPDATE loan SET amount=999 WHERE account_id=1;", timeout=30)
                        (out / "submission/solution.sql").write_text(prediction)
                        return {"finished": True, "result": ""}

                    with patch.object(bird, "run_agent", solve):
                        result = bird.run(TASK_ID, output, "fixture", "postgresql")
                    self.assertEqual(result["status"], "evaluated")
                    verdict = result["native_result"]
                    self.assertEqual(verdict["status"], expected, verdict)
                    self.assertEqual(verdict["passed_test_cases"], int(expected == "success"))
                    self.assertEqual(verdict["total_test_cases"], 1)
                    self.assertFalse(verdict["evaluation_phase_execution_error"])
                    self.assertFalse(verdict["evaluation_phase_timeout_error"])
                    self.assertEqual(verdict["evaluation_phase_assertion_error"], expected == "failed")
                    saved = json.loads((output / "evaluation/prediction.jsonl").read_text())
                    self.assertEqual(saved, {"instance_id": TASK_ID, "pred_sqls": [prediction]})
                    self.assertFalse((output / "evaluation/input.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
