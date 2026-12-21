"""Offline contracts for model selection and the native agent transport."""

import asyncio
import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import runner
from tinker_backend import (
    FORMAT_ERROR_TOOL, INKLING_MINI, _sampling_reply, normalize_native_calls, tinker_model,
    tinker_tokenizer_model,
)


class AgentBackendTests(unittest.TestCase):
    def test_container_clients_share_scope_and_only_get_applicable_tools(self):
        from adapter.dec_bench import PROMPT_NOTE

        extra = "Native task rule.\nKeep the original filenames."
        scope = (
            "You are a data engineer. Follow the task rules and read applicable AGENTS.md files "
            "before editing. Start in /project. Edit only under /project/src, /output. "
            "Do not modify /project/src/config."
        )
        for agent, tool in (
            ("codex", "apply_patch with absolute paths"),
            ("claude", "mcp__elt__container_bash"),
            ("openhands", "Use container_bash"),
            ("swe", "submit tool"),
        ):
            for tinker in (False, True):
                with self.subTest(agent=agent, tinker=tinker):
                    text = runner.container_instructions(
                        agent, "/project", ["/project/src", "/output"], ["/project/src/config"],
                        extra, tinker=tinker,
                    )
                    self.assertTrue(text.startswith(scope))
                    self.assertTrue(text.endswith("\n\n" + extra))
                    self.assertEqual(text.count(extra), 1)
                    self.assertIn("Verify your work", text)
                    self.assertIn(tool, text)
                    self.assertEqual("submit tool" in text, agent == "swe")
                    self.assertEqual("apply_patch" in text, agent == "codex")
                    self.assertEqual("JSON array" in text, agent == "codex" and tinker)
                    self.assertNotRegex(
                        (text + PROMPT_NOTE).lower(),
                        r"\b(reward|score|scored|gold|oracle|rubric|grader|assertions|hint)\b",
                    )

    def test_model_aliases(self):
        self.assertEqual(tinker_model("inkling-mini"), INKLING_MINI)
        self.assertEqual(tinker_model("smoke-qwen"), "Qwen/Qwen3.5-4B")
        self.assertEqual(tinker_model("tinker:Qwen/Qwen3-8B"), "Qwen/Qwen3-8B")
        self.assertIsNone(tinker_model("gpt-5-codex"))
        with self.assertRaises(ValueError):
            tinker_model("tinker:")

    def test_mini_uses_the_h200k_tokenizer_with_released_cookbook(self):
        self.assertEqual(tinker_tokenizer_model(INKLING_MINI), "thinkingmachines/Inkling-2-Small")
        self.assertEqual(tinker_tokenizer_model("Qwen/Qwen3.5-4B"), "Qwen/Qwen3.5-4B")

    def test_truncated_chat_sample_reports_length_without_parsing_a_partial_call(self):
        request = SimpleNamespace(protocol="chat")
        sample = SimpleNamespace(stop_reason="length", tokens=[1, 2, 3])

        def complete(actual_request, message, input_tokens, output_tokens):
            self.assertIs(actual_request, request)
            self.assertEqual(message, {"role": "assistant", "content": ""})
            self.assertEqual((input_tokens, output_tokens), (9, 3))
            return {"choices": [{"finish_reason": "stop"}]}

        reply = _sampling_reply(request, None, sample, 9, complete)
        self.assertEqual(reply["choices"][0]["finish_reason"], "length")

    def test_agent_options_are_attempt_scoped(self):
        defaults = runner.agent_defaults().max_turns
        with runner.agent_options(runner.AgentOptions("swe", 7)):
            self.assertEqual(runner.current_agent(), "swe")
            self.assertEqual(runner.agent_defaults().max_turns, 7)
        self.assertEqual(runner.current_agent(), "codex")
        self.assertEqual(runner.agent_defaults().max_turns, defaults)

    def test_sdk_prompt_budgets_do_not_import_the_codex_sdk(self):
        for agent, model in (("claude", "claude-sonnet-4-5"), ("openhands", "anthropic/claude-sonnet-4-5")):
            with self.subTest(agent=agent), patch.object(runner, "elt_runner", side_effect=ImportError("agents")):
                with runner.agent_options(runner.AgentOptions(agent)):
                    self.assertEqual(runner.agent_defaults().model, model)
                    self.assertEqual(runner.agent_defaults().max_turns, 100)
                with runner.agent_options(runner.AgentOptions(agent, 9)):
                    self.assertEqual(runner.agent_defaults().max_turns, 9)

    def test_inkling_selection_uses_responses_sdk_without_sampling(self):
        module = runner.elt_runner()

        @asynccontextmanager
        async def endpoint(model, output, *, turns, max_tokens):
            self.assertEqual(tinker_model(model), INKLING_MINI)
            self.assertEqual((turns, max_tokens), (3, 512))
            yield {"url": "http://127.0.0.1:9123/v1", "token": "test-token", "model": INKLING_MINI}

        class Stream:
            final_output = "finished"

            async def stream_events(self):
                yield SimpleNamespace(type="run_item_stream_event", item=SimpleNamespace(
                    type="tool_call_item", raw_item={"type": "shell_call", "call_id": "call-1",
                                                         "action": {"commands": ["pwd"]}},
                ))

        with tempfile.TemporaryDirectory() as directory, \
                runner.agent_options(runner.AgentOptions("codex", 3, 512)), \
                patch.object(runner, "model_endpoint", endpoint), \
                patch.object(module.Runner, "run_streamed", return_value=Stream()) as launch:
            result = runner.run_codex_tools("Native prompt", "System", Path(directory), "inkling-mini", [])
        model = launch.call_args.args[0].model
        self.assertEqual(model.model, INKLING_MINI)
        self.assertTrue(launch.call_args.kwargs["run_config"].tracing_disabled)
        self.assertEqual(result["trajectory"][0]["raw"]["call_id"], "call-1")
        self.assertTrue(result["finished"])

    def test_long_shell_observation_preserves_outcome_and_small_output(self):
        first = SimpleNamespace(stdout="a" * 15000, stderr="", outcome="exit-1")
        second = SimpleNamespace(stdout="normal", stderr="fine", outcome="exit-0")

        async def executor(request):
            return SimpleNamespace(output=[first, second], max_output_length=1000)

        asyncio.run(runner.limit_shell_output(executor)(None))
        self.assertIn("truncated", first.stdout)
        self.assertLess(len(first.stdout), 300)
        self.assertEqual(first.outcome, "exit-1")
        self.assertEqual((second.stdout, second.stderr), ("normal", "fine"))

    def test_tinker_native_shell_recovers_json_array_without_rewriting_commands(self):
        function = SimpleNamespace(name="shell", arguments=json.dumps({"commands": '["pwd", "ls"]'}))
        normalize_native_calls(SimpleNamespace(native_tools={"shell"}),
                               {"tool_calls": [SimpleNamespace(function=function)]})
        self.assertEqual(json.loads(function.arguments), {"commands": ["pwd", "ls"]})

    def test_malformed_shell_commands_get_feedback_without_running(self):
        function = SimpleNamespace(name="shell", arguments=json.dumps({"commands": '["find . -name "*.csv""]'}))
        request = SimpleNamespace(native_tools={"shell"}, tools=[{"name": FORMAT_ERROR_TOOL}])
        normalize_native_calls(request, {"tool_calls": [SimpleNamespace(function=function)]})
        self.assertEqual(function.name, FORMAT_ERROR_TOOL)
        self.assertIn("Retry the tool call", json.loads(function.arguments)["message"])
