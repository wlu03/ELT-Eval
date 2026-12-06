"""DataClawEval adapter contracts and opt-in native MySQL grading proof."""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from adapter import dataclaw_eval as dataclaw


SOURCE_READY = (dataclaw.REPO / "src/utils/task_parser.py").is_file()
SOURCE_TASK = "mysql_004_en"


class DataClawEvalTests(unittest.TestCase):
    def test_task_ids_and_backend_selection(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(dataclaw, "REPO", Path(temp)):
            for category, engine, task in (
                ("online-compute", "FlinkSQL", "flinksql_001_en"),
                ("offline-compute", "HiveSQL", "hivesql_001_en"),
            ):
                directory = Path(temp) / "tasks" / category / engine / task
                directory.mkdir(parents=True)
                (directory / "task.md").touch()
            self.assertEqual(dataclaw.DEFAULT_DB, "native")
            self.assertEqual(dataclaw.tasks("native"), ["flinksql_001_en", "hivesql_001_en"])
            self.assertEqual(dataclaw.tasks("duckdb"), [])

    def test_swe_editor_operations_keep_the_file_path(self):
        operation = dataclaw.transcript_operations({
            "name": "shell",
            "arguments": {"commands": ['open "/tmp_workspace/my schema.sql"']},
            "raw": {"state": {"open_file": "/tmp_workspace/my schema.sql"}},
        }, swe=True)
        self.assertEqual(operation, [("Read", {"file_path": "/tmp_workspace/my schema.sql"})])
        operation = dataclaw.transcript_operations({
            "name": "shell", "arguments": {"commands": ["edit old new"]},
            "raw": {"state": {"open_file": "/tmp_workspace/result.py"}},
        }, swe=True)
        self.assertEqual(operation, [("Write", {
            "file_path": "/tmp_workspace/result.py", "change_type": "edit",
        })])

    def test_sdk_shell_operations_keep_the_command(self):
        for arguments in ({"command_text": "DESCRIBE source"},
                          '{"command_text": "DESCRIBE source", "summary": "Inspect schema"}'):
            with self.subTest(arguments=arguments):
                operations = dataclaw.transcript_operations({"name": "container_bash",
                                                             "arguments": arguments})
                self.assertEqual(operations, [("Bash", {"command": "DESCRIBE source"})])

    @unittest.skipUnless(SOURCE_READY, "DataClawEval source is required")
    def test_native_ir_uses_real_commands_and_ordered_results(self):
        agent = {
            "model": "smoke-model",
            "num_turns": 2,
            "usage": {"input_tokens": 18, "output_tokens": 22,
                      "input_tokens_details": {"cached_tokens": 10}},
            "result": "complete",
            "trajectory": [
                {"type": "tool_call", "name": "shell", "raw": {"call_id": "call1"},
                 "arguments": {"commands": ["describe source", "select count(*) from source"]}},
                {"type": "tool_output", "raw": {"call_id": "call1", "output": [
                    {"stdout": "", "stderr": "missing source", "outcome": {"exit_code": 1}},
                    {"stdout": "8", "stderr": "", "outcome": {"exit_code": 0}},
                ]}},
                {"type": "tool_call", "name": "apply_patch_call", "raw": {"call_id": "call2",
                 "operation": {"path": "/tmp_workspace/result.sql", "type": "create_file"}}},
                {"type": "tool_output", "raw": {"call_id": "call2", "output": "created result.sql"}},
            ],
        }
        events = [json.loads(line) for line in dataclaw.native_transcript(agent).splitlines()]
        content = [event["content"][0] for event in events[:-1]]
        self.assertIn("name='Bash', input={'command': 'describe source'}", content[0])
        self.assertIn("'select count(*) from source'", content[1])
        self.assertIn("tool_use_id='elt_eval_0_0'", content[2])
        self.assertIn(r"Exit Code: 1\nmissing source", content[2])
        self.assertIn(r"Exit Code: 0\n8", content[3])
        self.assertIn("name='Write', input={'file_path': '/tmp_workspace/result.sql'", content[4])
        self.assertIn("created result.sql", content[5])
        self.assertEqual(events[-1]["num_turns"], 2)
        self.assertIn("cache_read_input_tokens=10", events[-1]["usage"])

    @unittest.skipUnless(SOURCE_READY, "DataClawEval source is required")
    def test_grading_runs_in_fresh_container_and_preserves_native_score(self):
        events = []
        scores = {
            "overall_score": 0.37,
            "product_points": 31,
            "process_points": 6,
            "details": {"E_labels": {"score": 4}},
        }

        @contextmanager
        def prepared(task, workspace, output, phase):
            self.assertEqual(task["engine"], "mysql")
            events.append(("start", phase))
            yield phase
            events.append(("stop", phase))

        def command(*args, **kwargs):
            events.append(args)

        def solve(name, prompt, workdir, output, model, timeout):
            self.assertEqual(name, "solver")
            self.assertEqual(workdir, dataclaw.WORKDIR)
            self.assertIn("## Available Services & Tools", prompt)
            self.assertIn("Ceph path coldness", prompt)
            events.append(("agent",))
            return {"finished": True, "trajectory": []}

        def grade(name, automated_checks, output):
            self.assertEqual(name, "verifier")
            events.append(("grade", name))
            return scores

        def helper(relative):
            if relative == "utils/grading.py":
                return SimpleNamespace(run_grading=grade)
            return dataclaw.load_helper(dataclaw.REPO / "src" / relative)

        with tempfile.TemporaryDirectory() as temp, patch.multiple(
            dataclaw, prepared=prepared, command=command, run_agent=solve, helpers=helper,
        ):
            result = dataclaw.run(SOURCE_TASK, Path(temp), "smoke-model", "native")
        gt_injection = next(i for i, args in enumerate(events)
                            if args[:2] == ("docker", "cp") and str(args[-1]).endswith("/gt"))
        self.assertLess(events.index(("stop", "solver")), gt_injection)
        self.assertLess(events.index(("start", "verifier")), gt_injection)
        self.assertLess(gt_injection, events.index(("grade", "verifier")))
        self.assertEqual(result["status"], "evaluated")
        self.assertIs(result["native_result"], scores)
        self.assertEqual(result["native_engine"], "mysql")

    @unittest.skipUnless(
        SOURCE_READY and os.environ.get("ELT_EVAL_DATACLAW_TESTS") == "1",
        "Set ELT_EVAL_DATACLAW_TESTS=1 after pulling the pinned DataClawEval image",
    )
    def test_native_mysql_scores_missing_and_reference_submissions(self):
        reference = dataclaw.task_files()[SOURCE_TASK].parent / "gt/ground_truth.py"

        def check_solver(name, workdir):
            dataclaw.command("docker", "exec", name, "test", "!", "-e", f"{workdir}/gt", timeout=30)
            dataclaw.command("docker", "exec", name, "test", "!", "-e", "/app/verify_grade.py",
                             timeout=30)

        def solve(name, prompt, workdir, output, model, timeout):
            check_solver(name, workdir)
            if output.name == "reference":
                dataclaw.command("docker", "cp", reference, f"{name}:{workdir}/result.py", timeout=30)
            return {"finished": True, "model": "scripted-reference", "trajectory": []}

        with tempfile.TemporaryDirectory() as temp, patch.object(dataclaw, "run_agent", solve):
            for label, expected in (("missing", 0.0), ("reference", 0.7)):
                with self.subTest(label=label):
                    output = Path(temp) / label
                    output.mkdir()
                    result = dataclaw.run(SOURCE_TASK, output, "scripted-reference", "native")
                    self.assertEqual(result["status"], "evaluated")
                    score = result["native_result"]
                    self.assertEqual(score["overall_score"], expected)
                    self.assertEqual(score["product_points"], expected * 100)
                    self.assertEqual(score["process_points"], 0)
