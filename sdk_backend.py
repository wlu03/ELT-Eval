"""Run ELT-Bench's Claude and OpenHands SDKs with benchmark-owned tools."""

import asyncio
import inspect
import os
from functools import cache
from pathlib import Path
from threading import Lock
from typing import get_type_hints
from unittest.mock import patch

from tinker_backend import model_endpoint, model_usage

DEFAULT_MODELS = {"claude": "claude-sonnet-4-5", "openhands": "anthropic/claude-sonnet-4-5"}
DEFAULT_TURNS = 100


def _tool_call(name, call_id, arguments):
    return {"type": "tool_call", "name": name, "arguments": arguments,
            "raw": {"call_id": call_id}}


def _tool_output(call_id, output):
    return {"type": "tool_output", "output": output, "raw": {"call_id": call_id}}


async def _claude(upstream, prompt, system, state, model, endpoint, functions, turns, timeout):
    from agents import function_tool
    from claude_agent_sdk import create_sdk_mcp_server, tool

    lock = asyncio.Lock()

    def bind(function):
        definition = function_tool(function, strict_mode=False)

        async def invoke(arguments):
            try:
                async with lock:
                    result = await asyncio.to_thread(function, **arguments)
                return {"content": [{"type": "text", "text": result}]}
            except (TypeError, ValueError, RuntimeError) as error:
                return {"content": [{"type": "text", "text": str(error)}], "isError": True}

        return tool(definition.name, definition.description,
                             definition.params_json_schema)(invoke)

    server = create_sdk_mcp_server("elt", tools=[bind(f) for f in functions])
    env = {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
    if os.getenv("ELT_EVAL_SUMMARY") == "off":
        env.update(DISABLE_AUTO_COMPACT="1", DISABLE_COMPACT="1")
    if endpoint:
        env.update(ANTHROPIC_BASE_URL=endpoint["url"].removesuffix("/v1"),
                   ANTHROPIC_API_KEY=endpoint["token"], ANTHROPIC_AUTH_TOKEN="")
        model = "claude-sonnet-4-5"
    options = upstream.ClaudeAgentOptions(
        system_prompt=system, cwd=str(state), tools=[], setting_sources=[],
        allowed_tools=[f"mcp__elt__{f.__name__}" for f in functions],
        mcp_servers={"elt": server}, permission_mode="acceptEdits", max_turns=turns,
        model=model or DEFAULT_MODELS["claude"], env=env,
        cli_path=os.environ.get("ELT_EVAL_CLAUDE_CLI"),
        extra_args={"strict-mcp-config": None},
    )
    if endpoint:
        options.thinking = {"type": "disabled"}

    async def messages():
        yield {"type": "user", "message": {"role": "user", "content": prompt}}

    recorder = upstream.TrajectoryRecorder()
    async with asyncio.timeout(timeout):
        async for message in upstream.query(prompt=messages(), options=options):
            recorder.record(message)
    recorder.finalize()
    trajectory = []
    for turn in recorder.turns:
        for block in turn["content"]:
            if block["type"] == "tool_use":
                trajectory.append(_tool_call(block["name"].removeprefix("mcp__elt__"),
                                             block["id"], block["input"]))
            elif block["type"] == "tool_result":
                result = upstream.ToolResultBlock(tool_use_id=block["tool_use_id"],
                                                  content=block["content"], is_error=block["is_error"])
                trajectory.append(_tool_output(block["tool_use_id"], recorder._tool_result_text(result)))
    usage = dict(recorder.usage or {})
    if not endpoint and recorder.total_cost_usd is not None:
        usage["total_cost_usd"] = recorder.total_cost_usd
    return recorder, trajectory, usage


@cache
def _openhands_schema(name, fields):
    from openhands.sdk.tool import Action, ToolDefinition
    from pydantic import create_model

    action = create_model(f"{name}Arguments", __base__=Action, __module__=__name__,
                          **{key: (hint, default) for key, hint, default in fields})

    def create(cls, conv_state=None, **parameters):
        return [cls(**parameters)]

    tool = type(f"{name}Tool", (ToolDefinition,), {
        "__module__": __name__, "name": name, "create": classmethod(create),
    })
    return action, tool


def _openhands(upstream, prompt, system, state, model, endpoint, functions, turns, timeout):
    from openhands.sdk.mcp.definition import MCPToolObservation
    from openhands.sdk.tool import ToolExecutor, register_tool

    lock = Lock()

    def register(function):
        name = function.__name__
        hints = get_type_hints(function)
        fields = tuple(
            (param.name, hints[param.name], ... if param.default is param.empty else param.default)
            for param in inspect.signature(function).parameters.values()
        )
        arguments, tool = _openhands_schema(name, fields)

        class Executor(ToolExecutor):
            def __call__(self, action, conversation=None):
                try:
                    with lock:
                        output = function(**{field: getattr(action, field) for field, _, _ in fields})
                    return MCPToolObservation.from_text(output, tool_name=name)
                except (TypeError, ValueError, RuntimeError) as error:
                    return MCPToolObservation.from_text(str(error), tool_name=name, is_error=True)

        register_tool(name, tool(description=inspect.getdoc(function), action_type=arguments,
                                 observation_type=MCPToolObservation, executor=Executor()))
        return upstream.Tool(name=name)

    provider = {"model": model or DEFAULT_MODELS["openhands"]}
    if endpoint:
        provider.update(model="openai/gpt-4.1", base_url=endpoint["url"], api_key=endpoint["token"])
    elif key := os.environ.get("LLM_API_KEY"):
        provider["api_key"] = key
    provider.update(num_retries=0, timeout=min(300, timeout))
    agent = upstream.Agent(
        llm=upstream.LLM(**provider, usage_id="agent"), tools=[register(f) for f in functions],
        system_prompt=system,
        condenser=None if os.getenv("ELT_EVAL_SUMMARY") == "off" else upstream.LLMSummarizingCondenser(
            llm=upstream.LLM(**provider, usage_id="condenser"), max_size=240, keep_first=4,
        ),
    )
    recorder = upstream.TrajectoryRecorder()
    trajectory = []

    def on_event(event):
        recorder.record(event)
        if isinstance(event, upstream.ActionEvent):
            trajectory.append(_tool_call(event.tool_name, event.tool_call_id,
                                         event.tool_call.arguments))
        elif isinstance(event, upstream.ObservationEvent):
            trajectory.append(_tool_output(event.tool_call_id, event.observation.text))

    conversation = upstream.Conversation(
        agent=agent, workspace=str(state), callbacks=[on_event], max_iteration_per_run=turns,
        persistence_dir=state.parent / "openhands",
    )
    try:
        conversation.send_message(upstream.Message(role="user", content=[upstream.TextContent(text=prompt)]))
        conversation.run()
        recorder.finalize(conversation.state.execution_status.value, None)
        combined = conversation.conversation_stats.get_combined_metrics()
        usage = combined.get_snapshot().model_dump(mode="json")
        return recorder, trajectory, usage
    finally:
        conversation.close()


def run_sdk_tools(agent, prompt, system, output, model, functions, *, options, timeout):
    from runner import elt_runner, write_json

    if agent == "openhands":
        import lmnr

        observe = lmnr.observe
        if "rollout_entrypoint" not in inspect.signature(observe).parameters:
            # OpenHands 1.19.1 passes an optional Laminar telemetry flag that
            # its public dependency does not accept.
            def compatible_observe(*, rollout_entrypoint=False, **kwargs):
                return observe(**kwargs)

            with patch.object(lmnr, "observe", compatible_observe):
                upstream = elt_runner(agent)
        else:
            upstream = elt_runner(agent)
    else:
        upstream = elt_runner(agent)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "prompt.txt").write_text(prompt)
    (output / "system_prompt.txt").write_text(system)
    # SDK control files stay separate from the task and native grader.
    state = output / "sdk-workspace"
    state.mkdir()

    async def execute():
        turns = options.max_turns or DEFAULT_TURNS
        selected = model or DEFAULT_MODELS[agent]
        async with model_endpoint(model, output, turns=turns, max_tokens=options.max_tokens) as endpoint:
            arguments = (upstream, prompt, system, state, selected, endpoint, functions, turns, timeout)
            if agent == "claude":
                recorder, trajectory, usage = await _claude(*arguments)
            else:
                async with asyncio.timeout(timeout):
                    recorder, trajectory, usage = await asyncio.to_thread(_openhands, *arguments)
        record = {
            "agent": agent, "model": endpoint["model"] if endpoint else selected,
            "exit_status": recorder.status, "error": recorder.error_text or None,
            "finished": not recorder.is_error, "num_turns": recorder.num_turns,
            "result": recorder.final_text, "usage": model_usage(endpoint) or usage,
            "trajectory": trajectory, "sdk_trajectory": recorder.turns,
        }
        write_json(output / "agent.json", record)
        return record

    return asyncio.run(execute())
