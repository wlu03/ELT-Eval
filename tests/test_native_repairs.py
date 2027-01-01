"""Versioned Pilot 1 fixes. These checks use neither Docker nor a model provider."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from adapter import ade_bench, data_eng_bench, spider2_dbt
import repair_policy
import runner
from spider_actions import TOOLS, action_args
from tinker_backend import _pilot_reply
import worker_storage


@dataclass(frozen=True)
class Limits:
    setup: float = 180
    cleanup: float = 30
    agent_execution: float = 180
    test_execution: float = 30


def action(name, args):
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@patch.dict(os.environ, {"ELT_EVAL_PROFILE": "pilot1", "ELT_EVAL_REPAIRS": repair_policy.VERSION})
class NativeRepairs(TestCase):
    def test_pilot_instructions_remain_separate_from_standalone_defaults(self):
        for agent, marker in (
            ("codex", "Use absolute paths with apply_patch"),
            ("swe", "Use the submit tool to finish"),
            ("claude", "Use container_bash for inspection"),
            ("openhands", "Use container_bash for inspection"),
        ):
            with self.subTest(agent=agent):
                body = runner.container_instructions(
                    agent, "/app", ["/app"], ["/app/task.yml"], "Pilot task", tinker=True
                )
                self.assertIn(marker, body)
                self.assertEqual(body.count("/app/task.yml"), 1)
                self.assertEqual(body.count("Pilot task"), 1)
                self.assertEqual("JSON array" in body, agent == "codex")
                self.assertEqual("submit tool" in body, agent == "swe")

    def test_all_spider_adapters_keep_the_pilot_filename_contract(self):
        for agent in runner.AGENTS:
            with self.subTest(agent=agent), runner.agent_options(runner.AgentOptions(agent)):
                body = spider2_dbt.tool_instructions()
                self.assertIn("DuckDB filename", body)
                self.assertIn("LOCAL_DB_SQL", body)
                if agent == "spider":
                    self.assertIn("as the Terminate output", body)
                elif agent in runner.EXTRA:
                    self.assertIn("/tmp/elt-eval-answer", body)
                else:
                    self.assertIn("without Markdown", body)

    def test_pilot_keeps_injected_openhands_sdk(self):
        import sys
        import run

        args = ["run.py", "--agent", "openhands", "--benchmark", "spider2-dbt", "--task", "airbnb001"]
        with (patch.object(sys, "argv", args), patch.object(Path, "is_file", return_value=True),
              patch.object(run.importlib, "import_module", side_effect=StopIteration),
              patch.object(os, "execv", side_effect=AssertionError("unexpected SDK switch"))):
            with self.assertRaises(StopIteration):
                run.main()

    def test_limits(self):
        adjusted = ade_bench.effective_limits(Limits(), "duckdb")
        self.assertEqual(adjusted, Limits(setup=420, agent_execution=7200, test_execution=300, cleanup=301))
        longer = Limits(test_execution=700)
        self.assertEqual(ade_bench.effective_limits(longer, "duckdb").test_execution, 700)
        self.assertEqual(ade_bench.effective_limits(Limits(), "snowflake").test_execution, 30)
        with patch.dict(os.environ, {"ELT_EVAL_REPAIRS": ""}):
            self.assertEqual(ade_bench.effective_limits(Limits(), "duckdb").test_execution, 30)

    def test_ade_submission_copy_budget(self):
        self.assertEqual(ade_bench.submission_copy_timeout(30, "duckdb"), 300)
        self.assertEqual(ade_bench.submission_copy_timeout(30, "snowflake"), 29)
        self.assertEqual(ade_bench.submission_copy_timeout(600, "duckdb"), 599)
        self.assertEqual(ade_bench.effective_limits(Limits(cleanup=600), "duckdb").cleanup, 600)
        self.assertEqual(ade_bench.effective_limits(Limits(), "snowflake").cleanup, 30)
        with patch.dict(os.environ, {"ELT_EVAL_REPAIRS": ""}):
            self.assertEqual(ade_bench.submission_copy_timeout(30, "duckdb"), 29)
            self.assertEqual(ade_bench.effective_limits(Limits(), "duckdb").cleanup, 30)

    def test_structured_actions_preserve_arguments(self):
        self.assertEqual({t["function"]["name"] for t in TOOLS},
                         {"Bash", "EditFile", "CreateFile", "Terminate"})
        value = 'echo "a"\n# Action: Terminate(output="wrong")\n雪 $PATH'
        for name, args in [("Bash", dict(code=value)), ("EditFile", dict(code=value, filepath="f")),
                           ("CreateFile", dict(code=value, filepath="f")), ("Terminate", dict(output="a.duckdb"))]:
            self.assertEqual(action_args([action(name, args)]), (name, args))

    def test_malformed_or_multiple_actions(self):
        tool = action("Bash", {"code": "pwd"})
        for bad in ([], [tool, tool], [action("submit", {})], [action("Bash", {"code": None})],
                    [action("Bash", {"cmd": "pwd"})], [action("Bash", {"code": "pwd", "k": 1})],
                    [action("EditFile", {"code": "x"})], [{"type": "function"}]):
            with self.assertRaises(ValueError):
                action_args(bad)

    def test_text_reply_stays_native(self):
        # A plain response is still returned directly to the original client.
        for h in ("spider", "swe", "openhands", "codex", "claude", "pi", "mini-swe",
                  "opencode", "codex-cli", "deep-agents", "minimax-code"):
            renderer = Mock()
            message = {"role": "assistant", "content": "Let me check."}
            renderer.parse_response.return_value = (message, SimpleNamespace(is_clean=True))
            complete = Mock(return_value="delivered")
            result = _pilot_reply(None, renderer, SimpleNamespace(tokens=[2], stop_reason="stop"),
                                  100, complete, h, Mock())
            self.assertEqual(result, "delivered")
            self.assertEqual(complete.call_args.args[1], message)

    def test_reject_invalid_call_before_dispatch(self):
        renderer = Mock()
        renderer.parse_response.return_value = (
            {"role": "assistant", "tool_calls": [Mock(model_dump=lambda: action("Bash", {}))]},
            SimpleNamespace(is_clean=True))
        send = Mock()
        self.assertIsNone(_pilot_reply(None, renderer, SimpleNamespace(tokens=[2], stop_reason="stop"),
                                       100, send, "spider", Mock()))
        send.assert_not_called()

    def test_no_inferred_answer(self):
        with TemporaryDirectory() as w:
            workspace = Path(w)
            (workspace / "valid.duckdb").touch()
            self.assertEqual(spider2_dbt.submission_metadata("t", workspace, "finished!")["answer_type"], "answer")

    @patch("worker_storage.lifecycle")
    def test_copy_before_removal(self, events):
        commands = []

        def execute(*args, **kwargs):
            commands.append(args[1])
            if args[1] == "cp":
                self.assertFalse((out / "submission").exists())
                args[3].mkdir()
                (args[3] / "identity").write_text("original")
            if args[1] == "unpause":
                raise RuntimeError("daemon busy")
        with TemporaryDirectory() as w, patch.object(data_eng_bench, "command", side_effect=execute):
            out = Path(w)
            data_eng_bench.save_workspace("owned", out)
            self.assertEqual((out / "submission/identity").read_text(), "original")
            self.assertEqual(commands, ["pause", "cp", "unpause"])
            with self.assertRaises(FileExistsError):
                data_eng_bench.save_workspace("owned", out)
            events.assert_any_call("unpause_deferred", container="owned")

    @patch("worker_storage.retain_workspace")
    @patch("worker_storage.lifecycle")
    def test_copy_failure_retains_scratch(self, events, retain):
        with TemporaryDirectory() as w, patch.object(data_eng_bench, "command",
                 side_effect=[None, RuntimeError("copy error"), None]):
            with self.assertRaisesRegex(RuntimeError, "copy error"):
                data_eng_bench.save_workspace("owned", Path(w))
            self.assertFalse((Path(w) / "submission").exists())
            retain.assert_called_once()

    @patch("time.sleep")
    @patch("worker_storage.lifecycle")
    def test_busy_release_retries_and_checks_absence(self, events, sleep):
        values = [CompletedProcess([], 1), CompletedProcess([], 0, "owned", ""),
                  CompletedProcess([], 0), CompletedProcess([], 1, "", "get owned: no such volume")]
        with patch.object(runner, "command", side_effect=values) as run:
            self.assertTrue(worker_storage.release("volume", "owned"))
            self.assertEqual(run.call_count, 4)
            events.assert_called_with("released", kind="volume", name="owned", attempts=2)

    @patch("worker_storage.lifecycle")
    @patch("worker_storage.clean_scratch")
    def test_attached_scratch_never_cleaned(self, clean, events):
        with patch.object(worker_storage, "release", side_effect=[False, True]) as release:
            worker_storage.finish_volumes({"/app": "first", "/tmp": "second"}, Path("scratch"), "id")
        clean.assert_not_called()
        self.assertEqual(release.call_count, 2)

    def test_timeout_keeps_partial_logs(self):
        with TemporaryDirectory() as w, patch("runner.subprocess.run",
                side_effect=TimeoutExpired(["cmd"], 3, output=b"start", stderr=b"warning")):
            path = Path(w) / "verify.log"
            with self.assertRaises(RuntimeError):
                runner.command("cmd", log=path, timeout=3)
            self.assertIn("startwarning", path.read_text())
            self.assertIn("timed out", path.read_text())

    def test_unreadable_log_cannot_discard_a_grade(self):
        with TemporaryDirectory() as temp:
            p = Path(temp) / "log"
            self.assertEqual(worker_storage.lifecycle_warnings(p), [])
            p.write_bytes(b'{"event":"released"}\n{"event":"cleanup_pending"}\n{')
            self.assertEqual(worker_storage.lifecycle_warnings(p),
                             ["cleanup_pending", "incomplete_lifecycle_log"])
            self.assertEqual(worker_storage.lifecycle_warnings(Path(temp)), ["unreadable_lifecycle_log"])

    @patch("time.sleep")
    @patch("worker_storage.lifecycle")
    def test_teardown_timeout_preserves_primary_exception(self, events, sleep):
        with patch.object(runner, "command", side_effect=[None] + [RuntimeError("late")] * 4):
            with self.assertRaisesRegex(RuntimeError, "primary"):
                with runner.container("fake", "/app", scratch=()):
                    raise RuntimeError("primary")
        self.assertEqual(events.call_args.args[0], "cleanup_pending")

    def test_versioned_queue_has_native_termination(self):
        import importlib.util
        import evaluation_queue
        spec = importlib.util.spec_from_file_location("trial_queue", evaluation_queue.__file__)
        with patch.dict(os.environ, {"ELT_QUEUE_PROFILE": "pilot1"}):
            q = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(q)
        self.assertEqual(q.CONFIG["repairs"], repair_policy.VERSION)
        self.assertEqual(q.CONFIG["agent_finish"], "native (no explicit-finish intervention)")
        self.assertEqual(q.CONFIG["summarization"], "off")
        self.assertEqual(q.CONFIG["max_turns"], 100)
        with TemporaryDirectory() as temp, patch.object(q, "DIR", Path(temp)):
            (Path(temp) / "control").mkdir()
            (Path(temp) / "control/pause").touch()
            with self.assertRaisesRegex(RuntimeError, "paused"):
                q.dispatch_one()
