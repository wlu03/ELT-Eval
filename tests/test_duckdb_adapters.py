"""Offline validation of adapter decisions. These tests do not run benchmarks."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import runner
from adapter import ade_bench, data_eng_bench, spider2_dbt


class DuckDBAdapterTests(unittest.TestCase):
    def test_spider_requires_the_answered_file(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "task"
            workspace.mkdir()
            (workspace / "starting.duckdb").touch()
            (workspace / "other.duckdb").touch()
            (workspace / "link.duckdb").symlink_to(workspace / "other.duckdb")
            (workspace.parent / "outside.duckdb").touch()
            for answer in ("", None, "missing.duckdb", "link.duckdb", "../outside.duckdb",
                           "/outside.duckdb", "data.csv", "a\x00.duckdb"):
                with self.subTest(answer=answer):
                    record = spider2_dbt.submission_metadata("task", workspace, answer)
                    self.assertEqual(record["answer_type"], "answer")
            record = spider2_dbt.submission_metadata("task", workspace, "/workspace/other.duckdb")
            self.assertEqual(record["answer_type"], "file")
            self.assertEqual(record["answer_or_path"], "other.duckdb")

    def test_spider_backend_tools(self):
        for agent, tool in (("codex", "apply_patch"), ("swe", "submit"),
                            ("claude", "container_bash"), ("openhands", "container_bash")):
            with runner.agent_options(runner.AgentOptions(agent=agent)):
                instructions = spider2_dbt.tool_instructions()
                self.assertIn(tool, instructions)
                if agent != "codex":
                    self.assertNotIn("apply_patch", instructions)

    def test_ade_agent_failures(self):
        modes = SimpleNamespace(NONE="none", AGENT_TIMEOUT="timeout",
                                QUOTA_EXCEEDED="quota", CONTEXT_LENGTH_EXCEEDED="context",
                                UNKNOWN_AGENT_ERROR="unknown")
        for message, expected in (("TimeoutError", "timeout"), ("rate_limited", "quota"),
                                  ("context_length_exceeded", "context"), ("other", "unknown")):
            result = {"finished": False, "error": message}
            self.assertEqual(ade_bench.failure_mode(result, modes), expected)
        self.assertEqual(ade_bench.failure_mode({"finished": True}, modes), "none")

    def test_ade_filters_variants(self):
        task = {"status": "ready", "variants": [{"db_type": "duckdb", "project_type": "dbt"}],
                "prompts": [{"key": "base"}]}
        self.assertTrue(ade_bench.supported(task, "duckdb"))
        self.assertFalse(ade_bench.supported(dict(task, status="draft"), "duckdb"))
        self.assertFalse(ade_bench.supported(dict(task, prompts=[]), "duckdb"))

    def test_data_eng_limits(self):
        with patch.dict(os.environ, {"ELT_EVAL_ALLOW_UNLIMITED_STORAGE": "0"}):
            self.assertEqual(data_eng_bench.resource_limits({"storage_mb": 10240}, "duckdb"),
                             ["--cpus", "2", "--memory", "8000m", "--storage-opt", "size=10240m"])
            os.environ["ELT_EVAL_ALLOW_UNLIMITED_STORAGE"] = "1"
            self.assertNotIn("--storage-opt", data_eng_bench.resource_limits({"storage_mb": 10}, "duckdb"))

    def test_data_eng_rejects_unsupported_databases(self):
        for db in ("native", "postgresql"):
            self.assertEqual(data_eng_bench.tasks(db), [])
