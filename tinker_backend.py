"""Inference-only adapter for ELT-Environment's provider gateway."""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager, suppress
from pathlib import Path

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
    if not endpoint:
        return None
    path = Path(endpoint["usage_log"])
    if not path.is_file():
        return None
    samples = [json.loads(line) for line in path.read_text().splitlines()]
    return {
        "input_tokens": sum(item["input_tokens"] for item in samples),
        "output_tokens": sum(item["output_tokens"] for item in samples),
        "requests": len(samples),
    }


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
    sampler = TinkerTokenCompleter(sampling, max_tokens=config["max_tokens"], temperature=0.0)
    bridge = Bridge(renderer)
    await bridge.start()
    print(json.dumps({"url": f"http://127.0.0.1:{bridge.port}/v1", "token": bridge.token}), flush=True)
    seen = 0
    try:
        while True:
            pending = await bridge.pending.get()
            if pending.reply.done():
                continue
            try:
                if seen >= config["turns"]:
                    raise RuntimeError("Tinker sample budget exhausted")
                if pending.observation.length + config["max_tokens"] > config["context_length"]:
                    raise RuntimeError("Rendered prompt exceeds the configured context window")
                seen += 1
                sample = await sampler(pending.observation, renderer.get_stop_sequences())
                if usage_log := config.get("usage_log"):
                    with open(usage_log, "a", encoding="utf-8") as log:
                        log.write(json.dumps({"input_tokens": pending.observation.length,
                                              "output_tokens": len(sample.tokens),
                                              "stop_reason": sample.stop_reason}) + "\n")
                result = _sampling_reply(pending.request, renderer, sample,
                                         pending.observation.length, completion)
                if not pending.reply.done():
                    pending.reply.set_result(result)
            except Exception as error:
                if not pending.reply.done():
                    pending.reply.set_exception(error)
    finally:
        await bridge.close()


if __name__ == "__main__":
    asyncio.run(_serve(json.loads(sys.argv[1])))
