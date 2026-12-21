"""Compare the isolated queue against the original pilot without launching jobs."""

import importlib.util
import os
from unittest import TestCase
from unittest.mock import patch

import evaluation_queue
import external_harness


class PilotOne(TestCase):
    @staticmethod
    def profile():
        spec = importlib.util.spec_from_file_location("test_queue", evaluation_queue.__file__)
        queue = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, {"ELT_QUEUE_PROFILE": "pilot1"}):
            spec.loader.exec_module(queue)
        return queue

    def test_profile(self):
        queue = self.profile()
        self.assertEqual(queue.DIR.name, "pilot1-duckdb")
        cfg = queue.CONFIG
        self.assertEqual(cfg["agent_temperature"], 1)
        self.assertEqual(cfg["agent_timeout_s"], 7200)
        self.assertEqual(cfg["max_tokens"], 10240)
        self.assertEqual(cfg["input_budget"], cfg["context_length"] - cfg["max_tokens"])
        self.assertEqual(cfg["input_budget"], 55296)
        self.assertFalse(cfg["agent_feedback"])
        self.assertIsNone(cfg["summary_threshold"])
        self.assertEqual(cfg["summarization"], "off")
        self.assertEqual(cfg["max_turns"], 100)
        self.assertEqual(cfg["renderer"], "tml_v0")

    def test_use_pinned_runtime(self):
        import runner
        from types import SimpleNamespace
        image = runner.PILOT_RUNTIME.split("@")[1]
        with patch.object(runner, "RUNTIME_IMAGE", runner.PILOT_RUNTIME), patch.object(
            runner, "command", return_value=SimpleNamespace(stdout=image)
        ) as run:
            runner.build_runtime.__wrapped__()
            self.assertEqual(run.call_args.args[:3], ("docker", "image", "inspect"))
            run.return_value.stdout = "changed"
            with self.assertRaises(RuntimeError):
                runner.build_runtime.__wrapped__()

    def test_matrix(self):
        queue = self.profile()

        class Tasks:
            def tasks(self, db):
                return list(map(str, range(self.n)))

        queue.SUITES = {
            k: (type("A", (Tasks,), {"n": n})(), db, n) for k, (_, db, n) in queue.SUITES.items()
        }
        queue.reqs = lambda *_: []
        matrix = queue.matrix()
        self.assertEqual(len(set(i["key"] for i in matrix)), 2541)
        self.assertEqual({i["db"] for i in matrix}, {"duckdb"})
        self.assertEqual({i["summarization"] for i in matrix}, {"off"})
        self.assertEqual({tuple(i["argv"][-2:]) for i in matrix}, {("--summarization", "off")})

    def test_native_clients(self):
        if not external_harness.SOURCE.is_file():
            self.skipTest("Study clients are not installed")
        with patch.dict(os.environ, {"ELT_EVAL_SUMMARY": "off"}):
            src = external_harness.runner_source()
        self.assertIn("model_auto_compact_token_limit = 9223372036854775807", src)
        self.assertIn('"compaction": {"background": False, "auto": False}', src)
        self.assertIn('excluded_middleware=frozenset({"SummarizationMiddleware"})', src)
        self.assertIn('"enabled": False,', src)

    def test_length_retry_preserves_request(self):
        from dataclasses import dataclass
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tinker_backend import _pilot_reply, _pilot_correction

        @dataclass
        class Request:
            messages: list

            def render(self, renderer, max_input_tokens):
                return self.messages, max_input_tokens

        req = Request([{"role": "user", "content": "original"}])
        trace = Mock()
        sample = SimpleNamespace(tokens=[123], stop_reason="length")
        complete = Mock()
        self.assertIsNone(_pilot_reply(req, None, sample, 7, complete, "pi", trace))
        complete.assert_not_called()
        msgs, budget = _pilot_correction(req, True, None, 55296, trace)
        self.assertEqual(req.messages, msgs[:-1])
        self.assertIn("output limit", msgs[-1]["content"])
        self.assertEqual(budget, 55296)
        self.assertEqual(trace.begin.call_args.args[1], "format_retry")
        self.assertEqual(len(req.messages), 1)

    def test_openhands_response(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tinker_backend import _pilot_reply

        renderer = Mock()
        renderer.parse_response.return_value = (
            {"role": "assistant", "content": "done"},
            SimpleNamespace(is_clean=True),
        )
        complete = Mock(return_value={"id": "response"})
        sample = SimpleNamespace(tokens=[124], stop_reason="stop")
        sent = _pilot_reply(None, renderer, sample, 7, complete, "openhands", Mock())
        self.assertEqual(sent["id"], "response")
        self.assertEqual(complete.call_args.kwargs["default_terminal_timeout_s"], 60)
        self.assertTrue(complete.call_args.kwargs["unique_chat_tool_ids"])
