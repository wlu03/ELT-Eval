"""Check Kimi's actual renderer offline with the model-comparison dependency overlay."""
import unittest
from kimi_codex import KimiCodex, kimi_history


class KimiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        from tinker_cookbook import renderers
        cls.tok = get_tokenizer("moonshotai/Kimi-K2.6:peft:131072")
        cls.renderer = KimiCodex(renderers.get_renderer("kimi_k26", tokenizer=cls.tok))

    def test_keeps_wire_ids_and_maps_results(self):
        from elt_environment.protocol import call
        ids = ["call_" + "a" * 32 + "_" + str(i) for i in range(2)]
        history = [
            dict(role="user", content="test"),
            dict(role="assistant", content="", tool_calls=[
                call("exec_command", {"cmd": "ls"}, key) for key in ids
            ]),
            *(dict(role="tool", name="exec_command", tool_call_id=key, content="ok") for key in reversed(ids))
        ]
        native = kimi_history(history)
        self.assertEqual(native[2]["tool_call_id"], "functions.exec_command:1")
        self.assertEqual(native[3]["tool_call_id"], "functions.exec_command:0")
        self.assertEqual(history[1]["tool_calls"][0].id, ids[0])
        self.assertEqual(history[2]["tool_call_id"], ids[1])
        self.assertEqual(kimi_history(native), native)
        rendered = self.tok.decode(self.renderer.build_generation_prompt(history).to_ints())
        for i, key in enumerate(ids):
            self.assertNotIn(key, rendered)
            self.assertIn(f"functions.exec_command:{i}", rendered)

    def test_format_rejection(self):
        def parse(header):
            msg, _ = self.renderer.parse_response(self.tok.encode(
                "<|tool_calls_section_begin|><|tool_call_begin|>" + header +
                '<|tool_call_argument_begin|>{"cmd":"ls"}<|tool_call_end|><|tool_calls_section_end|><|im_end|>'
            ))
            return msg
        self.assertTrue(parse("call_" + "a" * 32 + "_0").get("unparsed_tool_calls"))
        control = parse("functions.exec_command:0")
        self.assertFalse(control.get("unparsed_tool_calls"))
        self.assertEqual(control["tool_calls"][0].function.name, "exec_command")
