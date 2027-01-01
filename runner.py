"""Container transport and shared ELT-Bench agent session; no benchmark grading."""

import ast
import asyncio
import hashlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
import threading
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import repair_policy
import worker_storage
from worker_storage import worker_slice, worker_volumes
from tinker_backend import FORMAT_ERROR_TOOL, model_endpoint, model_usage, tinker_model
from workspaces import copy_workspace

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
PILOT_RUNTIME = "elt-eval-pilot1-runtime@sha256:72735fea92a8c7a26c25e9c86aaa5eac63b51c26bfc46242e3bdcd5dd28f1bea"
RUNTIME_IMAGE = PILOT_RUNTIME if os.getenv("ELT_EVAL_PROFILE") == "pilot1" else "elt-eval-duckdb"
_AGENT_LOCK = threading.Lock()
EXTRA=("pi","mini-swe","opencode","codex-cli","deep-agents","minimax-code","spider")
AGENTS = {
    **{k:"ELT-Environment/agents/"+("spider-agent/spider_agent/agent/agents.py" if k=="spider" else "harnesses/run.py") for k in EXTRA},
    "codex": "ELT-Bench/agents/codex_agent/run.py",
    "swe": "ELT-Bench/agents/SWE-agent/config/elt_fc.yaml",
    "claude": "ELT-Bench/agents/claude_agent/run.py",
    "openhands": "ELT-Bench/agents/openhands/run.py",
}


@dataclass(frozen=True)
class AgentOptions:
    agent: str = "codex"
    max_turns: int | None = None
    max_tokens: int = 4096


_OPTIONS = ContextVar("elt_eval_agent_options", default=AgentOptions())


@contextmanager
def agent_options(options):
    token = _OPTIONS.set(options)
    try:
        yield
    finally:
        _OPTIONS.reset(token)


def current_agent():
    return _OPTIONS.get().agent


def current_options():
    return _OPTIONS.get()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")


def command(*args, cwd=None, log=None, check=True, timeout=None, input=None):
    """Run host-controlled commands; agent commands only use docker exec."""
    try:
        result = subprocess.run(
            [str(arg) for arg in args], cwd=cwd, input=input, text=True,
            capture_output=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        if log:
            def partial(v):
                return v.decode(errors="replace") if isinstance(v, bytes) else (v or "")
            Path(log).write_text(partial(exc.stdout) + partial(exc.stderr)
                                 + f"\nCommand timed out after {timeout}s.\n")
        raise RuntimeError(f"Command timed out after {timeout}s; see {log}") from exc
    if log:
        Path(log).write_text(result.stdout + result.stderr)
    if check and result.returncode:
        # Do not echo argv: container env arguments can contain credentials.
        raise RuntimeError(
            f"{args[0]} exited with {result.returncode}; "
            f"{('see ' + str(log)) if log else result.stderr.strip()[-2000:]}"
        )
    return result


def require(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing benchmark asset: {path}. Run bash setup.sh and the "
            "upstream dataset setup documented in README.md."
        )
    return path


def within(root, relative):
    """Resolve a benchmark-relative path without allowing escapes."""
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Path must stay within {root}: {relative}")
    return path


def native_functions(path, names, namespace=None):
    """Load pure upstream helpers without importing an unrelated agent runtime."""
    path = require(path)
    tree = ast.parse(path.read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in functions} != set(names):
        raise RuntimeError(f"Upstream helper interface changed: {path}")
    module = ast.Module(
        body=ast.parse("from __future__ import annotations").body + functions,
        type_ignores=[],
    )
    scope = dict(namespace or {})
    exec(compile(module, str(path), "exec"), scope)
    return scope


@cache
def build_runtime():
    if RUNTIME_IMAGE == PILOT_RUNTIME:
        recipe = hashlib.sha256((ROOT / "Dockerfile").read_bytes()).hexdigest()
        if recipe != "770911886c19dac3e0481fc80c60f4c1bb114b1898e903d8aed23d36218b8bf2":
            raise RuntimeError("Spider runtime recipe changed")
        image = command("docker", "image", "inspect", "--format", "{{.Id}}",
                        RUNTIME_IMAGE, timeout=60).stdout.strip()
        if image != PILOT_RUNTIME.split("@")[1]:
            raise RuntimeError("Unexpected Spider runtime image")
        return
    print("Preparing the DuckDB runtime image...", flush=True)
    command("docker", "build", "-t", RUNTIME_IMAGE, "-",
            input=(ROOT / "Dockerfile").read_text(), timeout=1800)


@contextmanager
def container(image, workdir, mounts=(), env=None, limits=(), *, scratch=("/tmp",), empty_app=False):
    name = f"elt-eval-{uuid4().hex[:12]}"
    args = ["docker", "run", "-d", "--name", name, "--entrypoint", "sleep",
            "--workdir", workdir, *limits]
    if parent := worker_slice():
        args.extend(["--cgroup-parent", parent])
    for source, target, readonly in mounts:
        mount = f"type=bind,source={require(source).resolve()},target={target}"
        if readonly:
            mount += ",readonly"
        args.extend(["--mount", mount])
    for key, value in (env or {}).items():
        args.extend(["--env", f"{key}={value}"])
    with worker_volumes(scratch) as volumes:
        for target, volume in volumes.items():
            spec = f"type=volume,source={volume},target={target}"
            if empty_app and target == "/app":
                spec += ",volume-nocopy"
            args.extend(["--mount", spec])
        try:
            command(*args, image, "infinity", timeout=900 if os.getenv("ELT_EVAL_PROFILE") == "pilot1" else 300)
            yield name
        finally:
            if repair_policy.enabled():
                worker_storage.release("container", name)
            else:
                command("docker", "rm", "-f", name, check=False, timeout=60)


@cache
def elt_runner(agent="codex"):
    path = require(SOURCE / AGENTS[agent])
    spec = importlib.util.spec_from_file_location(f"elt_eval_{agent}", path)
    module = importlib.util.module_from_spec(spec)
    # Support sibling imports as when running the upstream agent directly.
    with patch.object(sys, "path", [str(path.parent), *sys.path]):
        spec.loader.exec_module(module)
    # Keep per-attempt traces in runs/, not a second transcript in source/.
    for handler in list(module.logger.handlers):
        if isinstance(handler, logging.FileHandler):
            module.logger.removeHandler(handler)
            handler.close()
    return module


def agent_defaults():
    # The separate OpenHands environment intentionally has no Codex SDK.
    # Fetching a task's native turn budget must work in that interpreter too.
    if current_agent() in {"claude", "openhands"}:
        from sdk_backend import DEFAULT_MODELS, DEFAULT_TURNS

        return SimpleNamespace(model=DEFAULT_MODELS[current_agent()],
                               max_turns=current_options().max_turns or DEFAULT_TURNS)
    with patch.object(sys, "argv", ["elt-agent"]):
        defaults = elt_runner().parse_args()
    if _OPTIONS.get().max_turns is not None:
        defaults.max_turns = _OPTIONS.get().max_turns
    return defaults


def limit_shell_output(executor):
    """Keep bulky command output from exhausting the sampling context."""
    async def execute(request):
        result = await executor(request)
        max_chars = max(1, min(12000, result.max_output_length or 12000))
        limit = max(1, max_chars // max(1, 2 * len(result.output)))

        def clipped(value):
            if len(value) <= limit:
                return value
            head = limit // 2
            return value[:head] + "\n[Shell output truncated]\n" + value[-(limit - head):]

        for item in result.output:
            item.stdout = clipped(item.stdout)
            item.stderr = clipped(item.stderr)
        return result

    return execute


def run_codex_tools(prompt, system, output, model, tools, *, timeout=4000):
    """Drive the upstream SDK and recorder with tools bound to a task runtime."""
    if current_agent() != "codex":
        raise ValueError("This task runtime requires the codex agent")
    module = elt_runner()
    defaults = agent_defaults()
    model = model or defaults.model
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "prompt.txt").write_text(prompt)
    (output / "system_prompt.txt").write_text(system)

    class StructuredRecorder(module.TrajectoryRecorder):
        @staticmethod
        def _safe_dump(value):
            if isinstance(value, (dict, list, str, int, float, bool)) or value is None:
                return value
            return module.TrajectoryRecorder._safe_dump(value)

    async def execute():
        recorder = StructuredRecorder()
        failure = None
        result = None
        client = None
        resolved = model
        async with model_endpoint(model, output, turns=defaults.max_turns,
                                  max_tokens=_OPTIONS.get().max_tokens) as endpoint:
            selected_model = model
            run_options = {}
            tools_for_run = tools
            if endpoint is not None:
                from agents import OpenAIResponsesModel, RunConfig, function_tool
                from openai import AsyncOpenAI

                resolved = endpoint["model"]
                client = AsyncOpenAI(base_url=endpoint["url"], api_key=endpoint["token"],
                                     max_retries=0, timeout=timeout)
                selected_model = OpenAIResponsesModel(resolved, client)
                run_options["run_config"] = RunConfig(tracing_disabled=True)
                if any(isinstance(tool, (module.ShellTool, module.ApplyPatchTool)) for tool in tools):
                    def report_format_error(message: str) -> str:
                        return message

                    recovery = function_tool(report_format_error, name_override=FORMAT_ERROR_TOOL,
                                             description_override="Reports a tool-format error without executing a command.")
                    tools_for_run = [*tools, recovery]
            try:
                async with asyncio.timeout(timeout):
                    agent = module.Agent(
                        name="elt-bench-agent", model=selected_model,
                        model_settings=module.ModelSettings(), instructions=system, tools=tools_for_run,
                    )
                    result = module.Runner.run_streamed(
                        agent, input=prompt, max_turns=defaults.max_turns, **run_options,
                    )
                    async for event in result.stream_events():
                        if event.type == "run_item_stream_event":
                            recorder.record_run_item(event.item)
            except Exception as exc:
                failure = exc
                recorder.record_error(exc)
            finally:
                recorder.finalize(failure)
                if result is not None:
                    with suppress(Exception):
                        recorder.finalize_usage(result)
                    if not recorder.final_text:
                        recorder.final_text = str(getattr(result, "final_output", "") or "")
                if client is not None:
                    await client.close()
        record = {
            "model": resolved, "agent": "codex", "exit_status": recorder.status,
            "error": recorder.error_text or None, "finished": not recorder.is_error,
            "num_turns": recorder.num_turns, "usage": model_usage(endpoint) or recorder.usage,
            "result": recorder.final_text, "trajectory": recorder.turns,
        }
        write_json(output / "agent.json", record)
        return record

    return asyncio.run(execute())


def _pilot_instructions(agent, workdir, roots, protected, extra_instructions, tinker):
    """Preserve the existing Pilot 1 prompts for comparisons with saved attempts."""
    if agent in {"claude", "openhands"}:
        system = (
            f"You are a data engineer. Use container_bash for inspection, edits, and verification "
            f"inside the benchmark container. Each command starts in {workdir}. "
            f"Keep edits under {', '.join(map(str, roots))}. Follow the native task instructions."
        )
        if protected:
            system += "\nProtected paths: " + ", ".join(map(str, protected))
        if extra_instructions:
            system += "\n\n" + extra_instructions
        return system
    if agent == "swe":
        system = (
            "You are a data engineer working inside the task's container. Follow the native task "
            "instructions and restrictions. Use one tool call per response and wait for its result. "
            f"Your working directory is {workdir}. Edit files under {', '.join(map(str, roots))}. "
            "Use the submit tool to finish so the benchmark can grade the workspace."
        )
        if protected:
            system += "\nProtected paths " + ", ".join(map(str, protected))
        if extra_instructions:
            system += "\n\n" + extra_instructions
        return system
    if agent != "codex":
        raise ValueError(f"Unsupported container client {agent!r}")
    system = (
        "You are a data engineer skilled in databases, SQL, and building ELT pipelines.\n"
        f"Your working directory is {workdir}. Your shell and apply_patch tools "
        "execute inside this task's container.\n"
        f"Permitted file-edit roots: {', '.join(map(str, roots))}.\n"
        "Follow the original task instructions and restrictions. Use shell for "
        "inspection and execution and apply_patch for file edits.\n"
        "Use absolute paths with apply_patch. Read applicable AGENTS.md and "
        "other project instruction files before editing.\n"
        "First, briefly state what you are going to do next. Then issue the tool "
        "call and wait for its result before continuing."
    )
    if protected:
        system += "\nDo not modify: " + ", ".join(map(str, protected))
    if extra_instructions:
        system += "\n\n" + extra_instructions

    if tinker:
        system += (
            "\n\nPass shell commands as a JSON array of command strings. "
            "To create a file with apply_patch, pass a diff string with a + at the start of each line. "
            "Use your tools to carry out and verify the work before reporting the result."
        )
    return system


def container_instructions(agent, workdir, roots, protected, extra="", *, tinker=False):
    """Give every container client the same task scope and project rules."""
    if os.getenv("ELT_EVAL_PROFILE") == "pilot1":
        return _pilot_instructions(agent, workdir, roots, protected, extra, tinker)
    scope = (
        "You are a data engineer. Follow the task rules and read applicable AGENTS.md files "
        f"before editing. Start in {workdir}. Edit only under {', '.join(map(str, roots))}."
    )
    if protected:
        scope += " Do not modify " + ", ".join(map(str, protected)) + "."
    if agent == "swe":
        tools = ("Use one tool call per response and wait for its result. Verify your work, "
                 "then finish with the submit tool.")
    elif agent == "codex":
        tools = ("Use shell for inspection and execution and apply_patch with absolute paths "
                 "for edits. Verify your work before finishing.")
        if tinker:
            tools += (" Pass shell commands as a JSON array of command strings. "
                      "To create a file with apply_patch, start each diff line with +.")
    elif agent in {"claude", "openhands"}:
        shell = "mcp__elt__container_bash" if agent == "claude" else "container_bash"
        tools = (f"Use {shell} with command_text for inspection, edits and execution. "
                 f"Each command starts in {workdir}. Verify your work before finishing.")
    else:
        raise ValueError(f"Unsupported container client {agent!r}")
    return scope + " " + tools + ("\n\n" + extra if extra else "")


def run_agent(container_name, prompt, workdir, output, model=None,
              timeout=4000, protected=(), writable_roots=None, extra_instructions=""):
    result = _run_agent(container_name, prompt, workdir, output, model, timeout,
                        protected, writable_roots, extra_instructions)
    if os.environ.get("ELT_COMPARE_ARM") == "pilot2":
        from comparison_policy import require_receipt
        require_receipt(current_agent(), output, result)
        write_json(Path(output) / "agent.json", result)
    return result


def _run_agent(container_name, prompt, workdir, output, model, timeout,
               protected, writable_roots, extra_instructions):
    """Use ELT's model loop/tools inside an already initialized container."""
    output = Path(output)
    roots = tuple(PurePosixPath(p) for p in (writable_roots or (workdir,)))
    protected = tuple(PurePosixPath(p) for p in protected)
    agent = current_agent()
    if os.getenv("ELT_EVAL_PROFILE") == "pilot1":
        timeout = 7200
    if agent in EXTRA:
        from external_harness import run_extra
        if protected or writable_roots:
            raise ValueError("Additional harnesses require an isolated native project")
        return run_extra(agent, container_name, prompt, workdir, output, model, timeout,
                         extra_instructions, current_options())
    if agent == "swe":
        from swe_backend import run_swe

        return run_swe(container_name, prompt, workdir, output, model or agent_defaults().model,
                       timeout=timeout, protected=protected, roots=roots,
                       extra_instructions=extra_instructions, options=_OPTIONS.get())

    if agent in {"claude", "openhands"}:
        from sdk_backend import run_sdk_tools

        def container_bash(command_text: str, timeout_seconds: int = 120) -> str:
            """Run a Bash command in the benchmark container and return its output."""
            result = command("docker", "exec", "-w", workdir, container_name, "bash", "-lc",
                             command_text, timeout=min(600, max(1, timeout_seconds)), check=False)
            body = f"Exit Code: {result.returncode}\n{result.stdout}{result.stderr}"
            if len(body) > 12000:
                body = body[:6000] + "\n[Shell output truncated]\n" + body[-6000:]
            return body

        system = container_instructions(agent, workdir, roots, protected, extra_instructions)
        return run_sdk_tools(agent, prompt, system, output, model, [container_bash],
                             options=_OPTIONS.get(), timeout=timeout)

    module = elt_runner()

    def validate_path(path):
        if not PurePosixPath(path).is_absolute():
            return "File-edit paths must be absolute."
        resolved = command("docker", "exec", container_name, "realpath", "-m", "--", path,
                           check=False, timeout=30)
        if resolved.returncode:
            return f"Cannot resolve path: {path}"
        actual = PurePosixPath(resolved.stdout.strip())
        if not any(actual.is_relative_to(root) for root in roots):
            return f"Edits must remain under: {', '.join(map(str, roots))}"
        if any(actual == item or actual.is_relative_to(item) for item in protected):
            return f"Task-protected path: {path}"
        return None

    tinker = tinker_model(model)
    system = container_instructions(agent, workdir, roots, protected, extra_instructions, tinker=tinker)

    # The source module's tools resolve these globals at call time. Serialize
    # sessions and restore them afterward; never invoke its ELT setup/main().
    with _AGENT_LOCK, patch.object(module, "CONTAINER_WORKDIR", workdir), \
            patch.object(module, "_resolve_writable", lambda path: (path, validate_path(path))):
        tools = module.build_tools(container_name)
        if tinker:
            for tool in tools:
                if isinstance(tool, module.ShellTool):
                    tool.executor = limit_shell_output(tool.executor)
        return run_codex_tools(prompt, system, output, model, tools,
                               timeout=timeout)


def run_project(project, task_id, prompt, output, model, protected=(), extra_instructions=""):
    build_runtime()
    workspace = output / "submission" / task_id
    copy_workspace(require(project), workspace)
    mounts = [(workspace, "/workspace", False)]
    for relative in protected:
        mounts.append((require(within(project, relative)), f"/workspace/{relative}", True))
    with container(RUNTIME_IMAGE, "/workspace", mounts,
                   {"DBT_PROFILES_DIR": "/workspace"}) as name:
        result = run_agent(name, prompt, "/workspace", output, model,
                           protected=[f"/workspace/{p}" for p in protected],
                           extra_instructions=extra_instructions)
    return workspace, result  # All agent processes have stopped before grading.
