"""Kimi K2.6 tool IDs for the 128K Codex CLI cohort only."""
import re

CHECKPOINT = "moonshotai/Kimi-K2.6:peft:131072"
VERSION = "kimi-tool-ids-v1"
WIRE = re.compile(r"call_[0-9a-f]{32}_\d+")
HEADER = re.compile(r"<\|tool_call_begin\|>\s*([^<]*?)\s*<\|tool_call_argument_begin\|>")


def kimi_history(messages):
    """Give the model native call IDs. Keep the Responses wire history unchanged."""
    result = []
    names = {}
    for item in messages:
        if item.get("tool_calls"):
            tools = []
            for tc in item["tool_calls"]:
                if tc.id and WIRE.fullmatch(tc.id):
                    key = f"functions.{tc.function.name}:{len(names)}"
                    if tc.id in names:
                        raise ValueError("Duplicate Codex call ID")
                    names[tc.id] = key
                    tc = tc.model_copy(update={"id": key})
                tools.append(tc)
            item = {**item, "tool_calls": tools}
        if item.get("role") == "tool" and item.get("tool_call_id") in names:
            item = {**item, "tool_call_id": names[item["tool_call_id"]]}
        result.append(item)
    return result


class KimiCodex:
    def __init__(self, renderer):
        self.base = renderer

    def __getattr__(self, name):
        return getattr(self.base, name)

    def build_generation_prompt(self, messages, *args, **kwargs):
        return self.base.build_generation_prompt(kimi_history(messages), *args, **kwargs)

    def parse_response(self, response):
        message, termination = self.base.parse_response(response)
        if termination.is_clean and not message.get("unparsed_tool_calls"):
            # K2's parser silently skips non-native IDs inside complete tool sections.
            # Mark malformed output so normal format handling applies to the whole batch.
            from tinker_cookbook.messages import UnparsedToolCall
            tokens = self.base.tokenizer
            begin = tokens.encode("<|tool_calls_section_begin|>")[0]
            if begin in response:
                section = tokens.decode(response[response.index(begin):])
                headers = HEADER.findall(section)
                count = len(message.get("tool_calls") or [])
                if any(WIRE.fullmatch(h) for h in headers) or len(headers) != count:
                    message = dict(message, unparsed_tool_calls=[UnparsedToolCall(
                        raw_text=section, error="Expected functions.<tool_name>:<index>"
                    )])
        return message, termination
