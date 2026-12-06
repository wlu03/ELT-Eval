import ast
import asyncio
import json
import logging
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from zipfile import ZipFile

from adapter import spider2_v
from runner import native_functions

EXAMPLE = "22ef9058-6188-422a-9c12-e6934e4ed936"
TREE = """<desktop xmlns:st="uri:deskat:state.at-spi.gnome.org"
xmlns:cp="uri:deskat:component.at-spi.gnome.org">
  <button name="Materialize" st:showing="true" st:visible="true"
          cp:screencoord="(10, 20)" cp:size="(50, 25)" />
  <button name="Hidden" st:showing="false" st:visible="false"
          cp:screencoord="(15, 25)" cp:size="(50, 25)" />
  <button name="Offscreen" st:showing="true" st:visible="true"
          cp:screencoord="(2000, 20)" cp:size="(50, 25)" />
</desktop>"""
OBSERVATION = {"accessibility_tree": TREE, "screenshot": b"unexposed-screenshot"}


def invoke(tools, name, **arguments):
    from agents.tool_context import ToolContext

    tool = next(tool for tool in tools if tool.name == name)
    arguments_json = json.dumps(arguments)
    context = ToolContext(context=None, tool_name=name, tool_call_id="test", tool_arguments=arguments_json)
    return asyncio.run(tool.on_invoke_tool(context, arguments_json))


class Spider2VToolsTests(unittest.TestCase):
    def test_observation_and_actions_only_use_guest_controls(self):
        env = mock.Mock(vm_screen_size={"width": 1280, "height": 720})
        env.step.side_effect = [
            (OBSERVATION, 0, False, {"status": "success"}),
            (OBSERVATION, 0, True, {"status": "success"}),
        ]
        trajectory = []
        tools = spider2_v._tools(env, OBSERVATION, {"ctrl", "a"}, trajectory)
        result = invoke(tools, "desktop_observe")
        self.assertIn("(10, 20, 50, 25) | Materialize", result)
        self.assertNotIn("Hidden", result)
        self.assertNotIn("Offscreen", result)
        self.assertNotIn("unexposed-screenshot", result)
        self.assertIn("inside the guest screen", invoke(tools, "desktop_mouse", action="CLICK", x=1280, y=5))
        self.assertIn("Use named keys", invoke(tools, "desktop_keyboard", action="HOTKEY", keys=["ctrl", "unknown"]))
        env.step.assert_not_called()
        invoke(tools, "desktop_mouse", action="CLICK", x=20, y=25)
        invoke(tools, "desktop_status", action="DONE")
        invoke(tools, "desktop_type", text="ignored after finish")
        self.assertEqual(env.step.call_args_list, [
            mock.call({"action_type": "CLICK", "parameters": {"x": 20, "y": 25}}),
            mock.call("DONE"),
        ])
        self.assertEqual(len(trajectory), 2)

    def test_missing_a11y_tree_is_an_infrastructure_error(self):
        with self.assertRaisesRegex(RuntimeError, "did not return a guest accessibility tree"):
            spider2_v._accessibility_text({"accessibility_tree": None}, {"width": 1280, "height": 720})


@unittest.skipUnless((spider2_v.REPO / "evaluation_examples/test_all.json").is_file(), "Clone Spider2-V")
class Spider2VNativeTests(unittest.TestCase):
    def test_discovery_matches_upstream_manifest(self):
        manifest = json.loads((spider2_v.REPO / "evaluation_examples/test_all.json").read_text())
        expected = [task_id for group in manifest.values() for task_id in group]
        self.assertEqual(spider2_v.tasks("native"), expected)
        self.assertEqual(spider2_v.tasks("duckdb"), [])

    def test_vmware_is_required_before_inference(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(spider2_v.shutil, "which", return_value=None), \
                mock.patch.object(spider2_v, "run_codex_tools") as agent:
            with self.assertRaisesRegex(FileNotFoundError, "requires VMware"):
                spider2_v.run(EXAMPLE, Path(directory), None, "native")
        agent.assert_not_called()

    def test_guest_connection_loss_is_an_infrastructure_error(self):
        guest = mock.Mock(vm_screen_size={"width": 1280, "height": 720})
        guest.reset.return_value = OBSERVATION
        guest.step.return_value = (OBSERVATION, 0, False, {
            "status": "error", "message": ConnectionError("guest disconnected"),
        })

        @contextmanager
        def fake_desktop(output):
            yield guest, {"enter"}

        def solve(prompt, system, attempt, model, tools, timeout):
            invoke(tools, "desktop_mouse", action="CLICK", x=20, y=25)
            return {"finished": True}

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(spider2_v, "_desktop", fake_desktop), \
                mock.patch.object(spider2_v, "run_codex_tools", solve):
            output = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "Cannot reach the Spider2-V guest controller"):
                spider2_v.run(EXAMPLE, output, None, "native")
            actions = json.loads((output / "desktop_actions.json").read_text())
            self.assertIn("infrastructure_error", actions[0])
            guest.evaluate.assert_not_called()
            self.assertFalse((output / "native.json").exists())

    def test_upstream_dagster_evaluator_accepts_exact_output_and_rejects_wrong_output(self):
        # Load the published task and native scoring code. Only the guest VM's
        # HTTP and file operations are substituted, so this can run without VMware.
        _, task_path = spider2_v._roster(spider2_v.REPO)[EXAMPLE]
        task = json.loads(task_path.read_text())
        with ZipFile(task_path.with_name("golden_hacker_news.zip")) as archive:
            golden = archive.read("golden_hacker_news/data/story_ids.json")

        desktop = spider2_v.REPO / "desktop_env"
        metrics_root = desktop / "evaluators/metrics"
        getters_root = desktop / "evaluators/getters"
        check_content = native_functions(metrics_root / "chrome.py", {"compare_json_file"}, {"json": json})
        check_script = native_functions(metrics_root / "general.py", {"check_include_exclude"})
        metrics = SimpleNamespace(compare_json_file=check_content["compare_json_file"],
                                  check_include_exclude=check_script["check_include_exclude"])
        mocks = SimpleNamespace(
            post=mock.Mock(return_value=SimpleNamespace(status_code=200, json=lambda: {"output": "succeeded"})),
        )
        get_script = native_functions(getters_root / "general.py", {"get_vm_script_output"},
                                      {"requests": mocks, "platform": SimpleNamespace(system=lambda: "Linux")})
        get_file = native_functions(getters_root / "file.py", {"get_vm_file"}, {"os": os})
        get_rule = native_functions(getters_root / "misc.py", {"get_rule"})
        getters = SimpleNamespace(**{key: value for ns in (get_script, get_file, get_rule)
                                     for key, value in ns.items() if key.startswith("get_")})

        source = desktop / "envs/desktop_env.py"
        tree = ast.parse(source.read_text())
        class_node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DesktopEnv")
        methods = ast.parse("from __future__ import annotations").body
        methods += [node for node in class_node.body
                    if isinstance(node, ast.FunctionDef) and node.name in {"_set_task_info", "evaluate"}]
        scope = {"os": os, "metrics": metrics, "getters": getters, "logger": logging.getLogger(__name__)}
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), scope)

        class NativeGuest:
            _set_task_info = scope["_set_task_info"]
            evaluate = scope["evaluate"]
            vm_screen_size = {"width": 1280, "height": 720}
            vm_ip = "vm-fixture"

            def __init__(self, output):
                self.action_history = []
                self.cache_dir_base = str(output)
                self.setup_controller = mock.Mock()
                self.files = {task["evaluator"]["expected"][1]["path"]: golden}
                self.controller = SimpleNamespace(get_file=lambda path: self.files.get(path))

            def reset(self, *, task_config):
                self._set_task_info(task_config)
                self.setup_controller.setup(self.config)
                return OBSERVATION

            def step(self, action):
                self.action_history.append(action)
                return OBSERVATION, 0, action == "DONE", {"status": "success"}

        for contents, expected_score in ((golden, 1.0), (b"[]", 0.0)):
            with self.subTest(score=expected_score), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                guest = NativeGuest(output)

                @contextmanager
                def fake_desktop(output):
                    yield guest, {"enter"}

                def solve(prompt, system, attempt, model, tools, timeout):
                    self.assertEqual(prompt, task["instruction"])
                    self.assertNotIn("golden_hacker_news", system)
                    self.assertEqual({tool.name for tool in tools}, {"desktop_observe", "desktop_mouse",
                                     "desktop_keyboard", "desktop_type", "desktop_scroll", "desktop_status"})
                    self.assertEqual(guest.setup_controller.setup.call_count, 1)
                    invoke(tools, "desktop_mouse", action="CLICK", x=20, y=25)
                    guest.files[task["evaluator"]["result"][1]["path"]] = contents
                    invoke(tools, "desktop_status", action="DONE")
                    return {"finished": True}

                with mock.patch.object(spider2_v, "_desktop", fake_desktop), \
                        mock.patch.object(spider2_v, "run_codex_tools", solve), \
                        mock.patch("builtins.print"):
                    result = spider2_v.run(EXAMPLE, output, None, "native")
                self.assertEqual(result["native_result"]["score"], expected_score)
                self.assertEqual(result["native_result"]["observation_space"], "a11y_tree")
                self.assertEqual(json.loads((output / "native.json").read_text()), result["native_result"])
                self.assertEqual(guest.setup_controller.setup.call_args_list[1],
                                 mock.call(task["evaluator"]["postconfig"]))
