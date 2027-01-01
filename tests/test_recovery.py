from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from adapter import ade_bench, data_eng_bench
import repair_policy
import swe_backend
import worker_storage


@dataclass(frozen=True)
class Limits:
    setup: int = 120
    cleanup: int = 30
    agent_execution: int = 7200
    test_execution: int = 30


@patch.dict(os.environ, {"ELT_EVAL_PROFILE": "pilot1", "ELT_EVAL_REPAIRS": repair_policy.VERSION})
class TestRecovery(TestCase):
    def test_duckdb_grading_only(self):
        f = data_eng_bench.verifier_env
        self.assertEqual(f("dbt-price-elasticity", "duckdb"),
                         {"DBT_PROJECT_DIR_DUCKDB": "/app/dbt_project"})
        self.assertEqual(f("dbt-price-elasticity", "snowflake"), {})
        self.assertEqual(f("dbt-rfm-customer-segmentation", "duckdb"), {})
        with patch.dict(os.environ, {"ELT_EVAL_PROFILE": ""}):
            self.assertEqual(f("dbt-price-elasticity", "duckdb"), {})

    def test_preserve_native_limits(self):
        self.assertEqual(ade_bench.effective_limits(Limits(), "duckdb"), Limits(setup=420, cleanup=301, agent_execution=7200, test_execution=300))
        self.assertEqual(ade_bench.effective_limits(Limits(900), "duckdb").setup, 900)
        self.assertEqual(ade_bench.effective_limits(Limits(), "snowflake").setup, 120)
        self.assertEqual(swe_backend.transport_wait(30, 180), 180)
        self.assertEqual(swe_backend.transport_wait(.2, 10), 10)
        self.assertEqual(swe_backend.transport_wait(400, 180), 400)
        self.assertIsNone(swe_backend.transport_wait(None, 180))
        with patch.dict(os.environ, {"ELT_EVAL_REPAIRS": ""}):
            self.assertEqual(swe_backend.transport_wait(30, 180), 30)

    def test_admission_cache_and_pressure(self):
        with TemporaryDirectory() as d:
            cg = Path(d)
            (cg / "memory.current").write_text(str(84 * 2**30))
            (cg / "memory.stat").write_text(f"inactive_file {60*2**30}\nfile_dirty {2**30}\n")
            (cg / "memory.pressure").write_text("full avg10=0.00 avg60=0.00")
            mem = worker_storage.pool_memory(cg)
            self.assertEqual(mem["pool_gib"], 84)
            self.assertEqual(mem["pool_cold_gib"], 59)
            self.assertFalse(worker_storage.memory_limited(dict(mem, available_gib=100)))
            self.assertTrue(worker_storage.memory_limited(dict(mem, available_gib=25)))
            self.assertTrue(worker_storage.memory_limited(dict(mem, available_gib=90, memory_full_10=2)))
            (cg / "memory.stat").write_text("inactive_file 0\n")
            self.assertTrue(worker_storage.memory_limited(dict(worker_storage.pool_memory(cg), available_gib=100)))

    def test_format_retry_keeps_native_budget_and_tool_set(self):
        import spider_actions
        from tinker_backend import correction_hint
        self.assertIn("Escape quotes", correction_hint("spider", [], False))
        self.assertEqual(correction_hint("swe", [], False), "")
        self.assertEqual(correction_hint("minimax-code", [], False), "")
        self.assertIn("run_code", correction_hint("minimax-code", [{"name": "run_code"}], False))
        self.assertEqual(correction_hint("minimax-code", [{"name": "run_code"}], True), "")
        self.assertEqual(spider_actions.retry_observation("ordinary output"), "ordinary output")
        old = "Failed to parse action from response, make sure you provide a valid action."
        hint = spider_actions.retry_observation(old)
        self.assertIn("structured function call", hint)
        import json
        self.assertIn('"hello"', json.loads(hint.split("arguments: ")[1])["code"])
