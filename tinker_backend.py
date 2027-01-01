"""Inference-only adapter for ELT-Environment's provider gateway."""

import asyncio
import json
import os
import sys
from dataclasses import replace
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import repair_policy

ROOT = Path(__file__).resolve().parent
INKLING_MINI = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
TINKER_ALIASES = {
    "inkling-mini": INKLING_MINI,
    "smoke-qwen": "Qwen/Qwen3.5-4B",
}
FORMAT_ERROR_TOOL = "elt_tool_format_error"


def tinker_model(model):
    if model in TINKER_ALIASES:
        return TINKER_ALIASES[model]
    if model and model.startswith("tinker:"):
        if not model.removeprefix("tinker:"):
            raise ValueError("tinker: requires a base model name")
        return model.removeprefix("tinker:")
    return None


def tinker_tokenizer_model(model):
    # Released Cookbook 0.6.x omits Mini from its h200k tokenizer mapping.
    # Mini and Inkling 2 Small use the same h200k vocabulary and TML framing.
    if model.partition(":")[0] == "thinkingmachines/Inkling-2-Mini":
        return "thinkingmachines/Inkling-2-Small"
    return model


def model_usage(endpoint):
    if not endpoint or not endpoint.get("usage_log"):
        return None
    path = Path(endpoint["usage_log"])
    if not path.is_file():
        return None
    samples = [json.loads(line) for line in path.read_text().splitlines()]
    usage = {
        "input_tokens": sum(item["input_tokens"] for item in samples),
        "output_tokens": sum(item["output_tokens"] for item in samples),
        "requests": len(samples),
    }
    if any("kind" in row for row in samples):
        summaries = [x for x in samples if x.get("kind") == "summary"]
        usage.update(agent_requests=len(samples)-len(summaries), summary_requests=len(summaries),
                     summary_input_tokens=sum(x["input_tokens"] for x in summaries),
                     summary_output_tokens=sum(x["output_tokens"] for x in summaries))
    return usage


def _sampling_reply(request, renderer, sample, input_tokens, complete):
    if sample.stop_reason == "length" and request.protocol == "chat":
        # Return the cap to the agent so it can handle an incomplete tool turn.
        # An HTTP error makes the client retry the same deterministic sample.
        reply = complete(request, {"role": "assistant", "content": ""},
                         input_tokens, len(sample.tokens))
        reply["choices"][0]["finish_reason"] = "length"
        return reply
    message, termination = renderer.parse_response(sample.tokens)
    if not termination.is_clean or message.get("unparsed_tool_calls"):
        raise RuntimeError("Tinker response ended without a complete message or tool call")
    normalize_native_calls(request, message)
    return complete(request, message, input_tokens, len(sample.tokens))


def normalize_native_calls(request, message):
    """Restore native types when a renderer returns JSON-encoded parameters."""
    recovery_available = any(spec["name"] == FORMAT_ERROR_TOOL for spec in getattr(request, "tools", ()))
    for call in message.get("tool_calls", ()):
        function = call.function
        if function.name not in request.native_tools:
            continue
        try:
            decoded_args = json.loads(function.arguments)
        except (TypeError, json.JSONDecodeError):
            decoded_args = None
        args = decoded_args if isinstance(decoded_args, dict) else {}
        problem = None
        if function.name == "shell":
            commands = args.get("commands")
            try:
                decoded = json.loads(commands) if isinstance(commands, str) else commands
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, list) and decoded and all(isinstance(command, str) for command in decoded):
                args["commands"] = decoded
            else:
                problem = ("shell requires a JSON array of command strings. Use single quotes for "
                           "shell patterns inside each double-quoted JSON string. Retry the tool call.")
        if function.name == "apply_patch":
            if isinstance(args.get("diff"), (dict, list)):
                # XML renderers can decode intended JSON file content as data.
                args["diff"] = json.dumps(args["diff"], ensure_ascii=False)
            operation, path = args.get("type"), args.get("path")
            if operation not in ("create_file", "update_file", "delete_file") or not isinstance(path, str) or not path:
                problem = "apply_patch requires a file operation type and absolute path. Retry the tool call."
            elif operation in {"create_file", "update_file"} and not args.get("diff"):
                problem = "apply_patch requires a V4A diff string for file creation or updates. Retry the tool call."
        if problem and recovery_available:
            function.name = FORMAT_ERROR_TOOL
            args = {"message": problem}
        function.arguments = json.dumps(args)


def _environment(environment_root):
    env = os.environ.copy()
    # No pilot tracing flags on an independent ELT-Eval request.
    for k in ("ELT_PILOT_TRACE","ELT_PILOT_EXPLICIT_FINISH"):
        env.pop(k,None)
    for path in (ROOT / ".env", environment_root / ".env"):
        if path.is_file():
            for line in path.read_text().splitlines():
                key, sep, value = line.strip().removeprefix("export ").partition("=")
                if sep and key.strip() in {"TINKER_API_KEY", "TINKER_PROJECT_ID"}:
                    env.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    if not env.get("TINKER_API_KEY"):
        raise ValueError("Set TINKER_API_KEY in the environment or ELT-Eval/.env")
    installed = environment_root / ".state/elt-eval-tinker"
    configured = env.get("ELT_EVAL_TINKER_DEPS")
    deps = str(ROOT / configured) if configured else str(installed) if installed.is_dir() else None
    parts = [deps, str(environment_root / "src"), env.get("PYTHONPATH")]
    env["PYTHONPATH"] = os.pathsep.join(part for part in parts if part)
    return env


def environment_root():
    return ROOT / os.environ.get("ELT_ENVIRONMENT_ROOT", ROOT.parent / "ELT-Environment")


@asynccontextmanager
async def model_endpoint(model, output, *, turns, max_tokens, context_length=65536):
    """Expose a loopback Responses/Chat bridge to the original agent SDK."""
    base = tinker_model(model)
    if base is None:
        yield None
        return
    root = environment_root()
    if not (root / "src/elt_environment/bridge.py").is_file():
        raise FileNotFoundError("ELT_ENVIRONMENT_ROOT must point to the ELT-Environment checkout")
    python = os.environ.get("ELT_EVAL_TINKER_PYTHON", str(root / ".venv/bin/python"))
    log_path = Path(output) / "model.log"
    usage_log = Path(output).resolve() / "model_usage.jsonl"
    config = json.dumps({"model": base, "turns": turns, "max_tokens": max_tokens,
                         "temperature": 1.0 if os.getenv("ELT_EVAL_PROFILE") == "pilot1" else 0.0,
                         "summarization": os.environ.get("ELT_EVAL_SUMMARY","native"),
                         "context_length": context_length,
                         "renderer": os.environ.get("ELT_EVAL_TINKER_RENDERER"),
                         "usage_log": str(usage_log)})
    with log_path.open("wb") as log:
        child = await asyncio.create_subprocess_exec(
            python, str(Path(__file__).resolve()), config, env=_environment(root),
            stdout=asyncio.subprocess.PIPE, stderr=log,
        )
        try:
            ready = await asyncio.wait_for(child.stdout.readline(), timeout=180)
            try:
                endpoint = json.loads(ready)
                if not endpoint["url"].startswith("http://127.0.0.1:") or not endpoint["token"]:
                    raise ValueError("invalid endpoint")
            except (ValueError, TypeError, KeyError) as error:
                raise RuntimeError(f"Tinker gateway startup failed. See {log_path}") from error
            yield {**endpoint, "model": base, "usage_log": str(usage_log)}
        finally:
            if child.returncode is None:
                with suppress(ProcessLookupError):
                    child.terminate()
                try:
                    await asyncio.wait_for(child.wait(), timeout=5)
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        child.kill()
                    await child.wait()


def _pilot_reply(request, renderer, sample, length, complete, harness, trace, policy=None, turn=None):
    """Match the native Pilot 1 response policy before any client sees the reply."""
    trace.emit("model_responses", stage="sampler", tokens=list(sample.tokens),
               finish_reason=sample.stop_reason)
    if sample.stop_reason == "length":
        trace.emit("reasoning", status="unavailable", cause="length")
        return None
    message, termination = renderer.parse_response(sample.tokens)
    trace.response(message, sample.stop_reason)
    if not termination.is_clean or message.get("unparsed_tool_calls"):
        return None
    if repair_policy.enabled() and harness == "spider" and message.get("tool_calls"):
        from spider_actions import action_args
        try:
            action_args([item.model_dump() for item in message["tool_calls"]])
        except ValueError:
            return None
    if policy:
        from tinker_cookbook import renderers
        visible = renderers.get_text_content(message)
        message = policy.inspect(message, visible, turn)
        if policy.action == "invalid":
            return None
        if policy.action == "continue":
            return {"planning_continuation": visible}
    normalize_native_calls(request, message)
    try:
        return complete(request, message, length, len(sample.tokens),
                        default_terminal_timeout_s=60 if harness == "openhands" else None,
                        unique_chat_tool_ids=harness in ("openhands", "minimax-code"))
    except (ValueError, TypeError):
        return None


def correction_hint(harness, tools, truncated):
    """Use only declared tools on the existing format retry. Never run partial syntax."""
    if not repair_policy.enabled():
        return ""
    if harness == "spider":
        from spider_actions import GUIDANCE
        hint = " " + GUIDANCE
        if not truncated:
            hint += " Escape quotes and newlines in code. Example Bash arguments: " + json.dumps(
                {"code": "printf '%s' \"hello\""}
            )
        return hint
    if harness == "minimax-code" and not truncated:
        names = {t.get("name") for t in tools}
        if "run_code" in names and "bash" not in names:
            return (" Use the declared run_code tool for code execution. There is no bash tool. "
                    "Supply code as a JSON string with escaped newlines and quotes.")
    return ""


def _pilot_correction(request, truncated, renderer, budget, trace):
    # Verbatim feedback from ELT-Environment EltEnv._handle_format_error.
    text = (("Your previous reply hit the output limit. No tool call ran. "
             "Split long edits into smaller steps and send only the first complete action.")
            if truncated else
            ("Your previous response could not be parsed. No tool call ran. "
             "Send the next tool call with complete, valid JSON, including every closing brace."))
    text += correction_hint(os.getenv("ELT_EVAL_HARNESS"), getattr(request, "tools", ()), truncated)
    correction = dict(role="user", content=text)
    trace.begin({"correction": correction}, "format_retry", False, None)
    return replace(request, messages=[*request.messages, correction]).render(
        renderer, max_input_tokens=budget)


async def _serve(config):
    import tinker
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.completers import TinkerTokenCompleter
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from elt_environment.bridge import Bridge
    from elt_environment.protocol import completion

    model = config["model"]
    names = model_info.get_recommended_renderer_names(model)
    renderer_name = config.get("renderer") or next(
        (name for name in names if name.endswith("disable_thinking")), names[0]
    )
    tokenizer = get_tokenizer(tinker_tokenizer_model(model))
    renderer = renderers.get_renderer(renderer_name, tokenizer=tokenizer)
    service = tinker.ServiceClient(project_id=os.environ.get("TINKER_PROJECT_ID"))
    sampling = await service.create_sampling_client(base_model=model)
    from elt_environment import pilot_trace as trace
    temperature = config.get("temperature", 0.0)
    sampler = TinkerTokenCompleter(sampling, max_tokens=config["max_tokens"], temperature=temperature)
    off = config.get("summarization") == "off"
    arm = os.getenv("ELT_COMPARE_ARM")
    traced = off or bool(arm)
    budget = config["context_length"] - config["max_tokens"]
    if traced:
        directory = Path(config["usage_log"]).parent / "pilot_trace"
        directory.mkdir(mode=0o700, exist_ok=False)
        os.environ["ELT_PILOT_TRACE"] = str(directory)
    policy = None
    if arm:
        from comparison_policy import validate, configure_bridge, FinishPolicy
        validate(arm, config["summarization"])
        harness = os.environ["ELT_EVAL_HARNESS"]
        if harness == "codex-cli" and model == "moonshotai/Kimi-K2.6:peft:131072":
            from kimi_codex import KimiCodex
            renderer = KimiCodex(renderer)
        bridge = configure_bridge(arm, harness, renderer, budget)
        if arm == "pilot2":
            policy = FinishPolicy(harness, directory.parent)
    else:
        bridge = Bridge(renderer, max_input_tokens=budget if traced else None)
    settings = dict(model=model, renderer=renderer_name, temperature=temperature, max_tokens=config["max_tokens"],
                    input_budget=budget, summarization=config.get("summarization"), max_turns=config["turns"],
                    harness=os.getenv("ELT_EVAL_HARNESS"), explicit_finish=bool(policy))
    if arm:
        settings.update(comparison_arm=arm, native_compaction_allowed=arm == "original")
        if harness == "codex-cli" and model == "moonshotai/Kimi-K2.6:peft:131072":
            from kimi_codex import VERSION
            settings["tool_id_adapter"] = VERSION
    if repair_policy.enabled():
        settings.update(repairs=repair_policy.VERSION, structured_spider=settings["harness"] == "spider")
    Path(config["usage_log"]).with_name("sampler_settings.json").write_text(json.dumps(settings,indent=2))
    trace.emit("trajectory",stage="settings", **settings)
    await bridge.start()
    print(json.dumps({"url": f"http://127.0.0.1:{bridge.port}/v1", "token": bridge.token}), flush=True)
    history = None
    if config.get("summarization") == "on":
        from summary_history import History, Ledger
        summary_sampler = TinkerTokenCompleter(sampling, max_tokens=min(2048,config["max_tokens"]), temperature=0.0)
        ledger = Ledger(Path(config["usage_log"]).with_name("summary_trace.jsonl"),bridge.token)
        async def summarize(prompt,turn):
            sample=await summary_sampler(prompt,renderer.get_stop_sequences())
            with open(config["usage_log"],"a",encoding="utf8") as log:
                log.write(json.dumps(dict(kind="summary",turn=turn,input_tokens=prompt.length,
                                         output_tokens=len(sample.tokens),stop_reason=sample.stop_reason))+"\n")
            message,term=renderer.parse_response(sample.tokens)
            if not term.is_clean or message.get("tool_calls") or sample.stop_reason=="length":
                raise RuntimeError("Incomplete automatic summary")
            return renderers.get_text_content(message)
        history=History(renderer,config["context_length"]-config["max_tokens"],summarize,ledger)
    seen = 0
    retry = None
    planning = None
    try:
        while True:
            retrying = retry is not None
            pending = retry if retrying else planning or await bridge.pending.get()
            retry = planning = None
            if pending.reply.done():
                continue
            try:
                if traced and bridge.failure.done():
                    raise RuntimeError(str(bridge.failure.result()))
                if policy and policy.confirm_cli(pending, seen):
                    pending.reply.set_result(completion(pending.request, {"role": "assistant",
                        "content": "Submitted."}, pending.observation.length, 0))
                    continue
                if seen >= config["turns"]:
                    if traced:
                        trace.emit("trajectory", status="max_turns_exceeded")
                        bridge.fail("max_turns_exceeded")
                    raise RuntimeError("Tinker sample budget exhausted")
                if history is not None:
                    pending.observation=await history.prepare(pending.request,pending.observation,seen+1)
                if pending.observation.length + config["max_tokens"] > config["context_length"]:
                    if traced:
                        trace.emit("trajectory",status="context_length_exceeded")
                        bridge.fail("context_length_exceeded")
                    raise RuntimeError("Rendered prompt exceeds the configured context window")
                seen += 1
                sample = await sampler(pending.observation, renderer.get_stop_sequences())
                if usage_log := config.get("usage_log"):
                    with open(usage_log, "a", encoding="utf-8") as log:
                        log.write(json.dumps({"kind":"agent","turn":seen,"input_tokens": pending.observation.length,
                                              "output_tokens": len(sample.tokens),
                                              "stop_reason": sample.stop_reason}) + "\n")
                if traced:
                    result = _pilot_reply(pending.request, renderer, sample, pending.observation.length,
                                          completion, settings["harness"], trace, policy, seen)
                    if result is not None and "planning_continuation" in result:
                        from elt_environment import explicit_finish
                        text = result["planning_continuation"]
                        trace.emit("trajectory", stage="planning_turn", visible_chars=len(text),
                                   sampled_turn=seen, action_executed=False)
                        if seen >= config["turns"]:
                            trace.emit("trajectory", status="max_turns_exceeded")
                            bridge.fail("max_turns_exceeded")
                            raise RuntimeError("max_turns_exceeded")
                        request = explicit_finish.continuation(pending.request, text)
                        trace.begin({"messages": request.messages, "tools": request.tools,
                                     "source": "in-process continuation"}, "reasoning_continuation", False, None)
                        pending.request = request
                        pending.observation = request.render(renderer, max_input_tokens=budget)
                        planning = pending
                        continue
                    if policy and policy.action == "cli_submit" and result is not None:
                        policy.cli = result
                    if result is None:
                        truncated = sample.stop_reason == "length"
                        if not retrying and seen < config["turns"] and not pending.reply.done():
                            pending.observation = _pilot_correction(pending.request, truncated,
                                                                    renderer, budget, trace)
                            retry = pending
                            continue
                        status = "output_truncated" if truncated else "format_error"
                        trace.emit("trajectory", status=status)
                        bridge.fail(status)
                        raise RuntimeError(status)
                else:
                    result = _sampling_reply(pending.request, renderer, sample,
                                             pending.observation.length, completion)
                if history is not None:
                    parsed,_=renderer.parse_response(sample.tokens)
                    ledger.record("response",turn=seen,message=parsed,stop_reason=sample.stop_reason,
                                  input_tokens=pending.observation.length,output_tokens=len(sample.tokens))
                if not pending.reply.done():
                    pending.reply.set_result(result)
            except Exception as error:
                if not pending.reply.done():
                    pending.reply.set_exception(error)
    finally:
        await bridge.close()


if __name__ == "__main__":
    asyncio.run(_serve(json.loads(sys.argv[1])))
