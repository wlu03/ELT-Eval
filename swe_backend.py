"""Attach the ELT-Bench SWE-agent loop to a benchmark's own task container."""

import asyncio
import hashlib
import json
import os
import shlex
import subprocess
import sys
from contextlib import closing, nullcontext, suppress
from pathlib import Path

import repair_policy
import swe_tools
from tinker_backend import environment_root, model_endpoint, model_usage

# Only replace the exact attempt-zero writer shipped in our native SWE checkout.
NATIVE_SAVE_SHA256 = "cc4f7154d958001c92c6f1fa9464f4bd897d04d34fc20c88b4b51b9af1ecce87"


def transport_wait(native, minimum):
    """Allow Docker attach and prompt recovery to finish under shared host load."""
    if native is None or not repair_policy.enabled():
        return native
    return max(native, minimum)


def _checkpoint_writer(agent):
    """Share the Tinker checkout's atomic writer for this agent instance only."""
    import importlib.util
    import inspect
    from types import MethodType
    from unittest.mock import patch

    path = environment_root() / "agents/SWE-agent/sweagent/agent/checkpoint.py"
    if not path.is_file():
        return nullcontext()
    try:
        source = inspect.getsource(agent.save_trajectory)
        if hashlib.sha256(source.encode()).hexdigest() != NATIVE_SAVE_SHA256:
            return nullcontext()
        spec = importlib.util.spec_from_file_location("elt_checkpoint", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        writer = module.save_agent
    except (AttributeError, ImportError, OSError, TypeError):
        return nullcontext()
    return patch.object(agent, "save_trajectory", MethodType(writer, agent))


def run_swe(container, prompt, workdir, output, model, *, timeout, protected, roots,
            extra_instructions, options):
    from runner import ROOT, SOURCE, container_instructions, write_json

    root = SOURCE / "ELT-Bench/agents/SWE-agent"
    python = ROOT / os.environ.get("ELT_EVAL_SWE_PYTHON", str(root / ".venv/bin/python"))
    if not python.is_file():
        raise FileNotFoundError("Set ELT_EVAL_SWE_PYTHON to a Python with ELT-Bench SWE-agent dependencies")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    wheelhouse = swe_tools.install_wheels(container)
    (output / "prompt.txt").write_text(prompt)
    system = container_instructions("swe", workdir, roots, protected, extra_instructions)
    (output / "system_prompt.txt").write_text(system)

    async def execute():
        turns = options.max_turns or 100
        async with model_endpoint(model, output, turns=turns, max_tokens=options.max_tokens) as endpoint:
            with (output / "swe.log").open("wb") as log:
                child = await asyncio.create_subprocess_exec(
                    python, str(Path(__file__).resolve()), cwd=root,
                    stdin=asyncio.subprocess.PIPE, stdout=log, stderr=log,
                )
                spec = {"container": container, "workdir": workdir, "output": str(output),
                        "prompt": prompt, "system": system, "model": model, "endpoint": endpoint,
                        "turns": turns, "max_tokens": options.max_tokens, "wheelhouse": wheelhouse}
                try:
                    await asyncio.wait_for(child.communicate(json.dumps(spec).encode()), timeout=timeout)
                finally:
                    if child.returncode is None:
                        with suppress(ProcessLookupError):
                            child.kill()
                        await child.wait()
                if child.returncode:
                    raise RuntimeError(f"SWE-agent exited with {child.returncode}. See {output / 'swe.log'}")
        record = json.loads((output / "agent.json").read_text())
        if usage := model_usage(endpoint):
            record["usage"] = usage
            write_json(output / "agent.json", record)
        return record

    return asyncio.run(execute())


def _worker(spec):
    sys.path.insert(0, str(Path.cwd()))
    import pexpect
    import litellm.cost_calculator  # noqa: F401 - required by the pinned SWE model
    import yaml
    from sweagent.agent.agents import Agent
    from sweagent.agent.hooks.abstract import AbstractAgentHook
    from sweagent.environment.swe_env import SWEEnv
    from sweagent.exceptions import InstanceCostLimitExceededError
    from sweagent.run.hooks.abstract import RunHook
    from sweagent.run.run_single import RunSingle, RunSingleConfig
    from swerex.deployment.local import LocalDeployment
    from swerex.exceptions import BashIncorrectSyntaxError, SessionExistsError
    from swerex.runtime import local
    from swe_syntax import SyntaxChecks
    from swerex.runtime.abstract import (
        CreateBashSessionRequest, CreateBashSessionResponse, ReadFileResponse, UploadResponse,
        WriteFileResponse,
    )
    from unittest.mock import patch

    workdir = spec["workdir"]
    container = spec["container"]
    bundles = swe_tools.BundleUploads(container, spec["wheelhouse"])
    checks = SyntaxChecks(container, workdir)
    exec_base = ["docker", "exec", "--workdir", workdir]

    def docker_exec(*args, **kwargs):
        return subprocess.run([*exec_base, "-i", container, *args], check=True, **kwargs)

    def check_bash(command):
        errors = checks.check(command)
        if errors is not None:
            stdout, stderr = errors
            raise BashIncorrectSyntaxError(stderr, extra_info={"bash_stdout": stdout, "bash_stderr": stderr})

    class ContainerSession(local.BashSession):
        async def interrupt(self, action):
            # Keep the command timeout. Wait for the interrupted shell to acknowledge Ctrl-C.
            wait = transport_wait(action.timeout, repair_policy.SWE_MIN_INTERRUPT_SECONDS)
            return await super().interrupt(action.model_copy(update={"timeout": wait}))

        async def start(self):
            wait = transport_wait(self.request.startup_timeout, repair_policy.SWE_MIN_STARTUP_SECONDS)
            self._shell = pexpect.spawn(
                "docker", ["exec", "-it", "-w", workdir, container, "bash", "-c",
                           f"stty -echo && exec env TERM=dumb PS1={shlex.quote(self._ps1)} "
                           "bash --noprofile --norc -i"],
                encoding="utf-8", codec_errors="backslashreplace", echo=False,
            )
            self.shell.expect_exact(self._ps1, timeout=wait)
            # The local PTY has echo off and the prompt confirms stty has run in the task.
            self._shell.delaybeforesend = None
            commands = ["elt_eval_image_path=$PATH"]
            for startup in ("/etc/profile", *self.request.startup_source):
                path = shlex.quote(startup)
                commands.append(f"if [ -r {path} ]; then source {path}; fi")
            commands.append('export PATH="$elt_eval_image_path:$PATH"; unset elt_eval_image_path')
            commands.extend(self._get_reset_commands())
            self.shell.sendline("; ".join(commands))
            self.shell.expect_exact(self._ps1, timeout=wait)
            return CreateBashSessionResponse(output=self.shell.before)

    class ContainerRuntime(local.LocalRuntime):
        async def create_session(self, request):
            if not isinstance(request, CreateBashSessionRequest):
                raise ValueError("Only Bash sessions are supported")
            if request.session in self.sessions:
                raise SessionExistsError(request.session)
            session = ContainerSession(request)
            self.sessions[request.session] = session
            return await session.start()

        async def execute(self, command):
            args = ["docker", "exec", "-w", command.cwd or workdir]
            for key, value in (command.env or {}).items():
                args.extend(["-e", f"{key}={value}"])
            if command.shell:
                argv = ["bash", "-c", command.command] if isinstance(command.command, str) else ["bash", "-c", *command.command]
            else:
                argv = [command.command] if isinstance(command.command, str) else command.command
            return await super().execute(command.model_copy(update={
                "command": [*args, container, *argv], "shell": False, "env": None, "cwd": None,
            }))

        async def read_file(self, request):
            result = docker_exec("cat", "--", request.path, capture_output=True, timeout=60)
            return ReadFileResponse(content=result.stdout.decode(request.encoding or "utf-8",
                                                                 errors=request.errors or "strict"))

        async def write_file(self, request):
            docker_exec("bash", "-c", 'mkdir -p -- "$(dirname -- "$1")" && cat > "$1"',
                        "bash", request.path, input=request.content.encode(), timeout=60)
            return WriteFileResponse()

        async def upload(self, request):
            source = Path(request.source_path)
            if source.is_dir():
                await bundles.upload(source, request.target_path)
            else:
                docker_exec("bash", "-c", 'mkdir -p -- "$(dirname -- "$1")" && cat > "$1"',
                            "bash", request.target_path, input=source.read_bytes(), timeout=120)
            return UploadResponse()

    class AttachedDeployment(LocalDeployment):
        async def start(self):
            self._runtime = ContainerRuntime(logger=self.logger)

    output = Path(spec["output"])
    config = yaml.safe_load(Path("config/elt_fc.yaml").read_text())
    templates = config["agent"]["templates"]
    templates["system_template"] = spec["system"]
    templates["instance_template"] = "{{problem_statement}}\n\n(Open file: {{open_file}})\n(Current directory: {{working_dir}})\nbash-$"
    model = {"name": spec["model"], "per_instance_cost_limit": 0, "total_cost_limit": 0,
             "completion_kwargs": {"max_tokens": spec["max_tokens"]}}
    endpoint = spec["endpoint"]
    if endpoint:
        model.update(name="openai/gpt-4.1", api_base=endpoint["url"], api_key=endpoint["token"])
    config["agent"]["model"] = model
    config.update(env={"repo": None, "deployment": {"type": "local"},
                       "post_startup_commands": [f"cd -- {shlex.quote(workdir)}", "export ROOT=$PWD"]},
                  problem_statement={"type": "text", "id": "attempt", "text": spec["prompt"]},
                  output_dir=str(output / "swe"))
    config = RunSingleConfig.model_validate(config)
    run = RunSingle(
        env=SWEEnv(deployment=AttachedDeployment(), repo=None,
                   post_startup_commands=config.env.post_startup_commands),
        agent=Agent.from_config(config.agent), problem_statement=config.problem_statement,
        output_dir=config.output_dir,
    )

    class CallBudget(AbstractAgentHook):
        calls = 0

        def on_model_query(self, **kwargs):
            if self.calls >= spec["turns"]:
                raise InstanceCostLimitExceededError("Agent turn budget exhausted")
            self.calls += 1

    run.agent.add_hook(CallBudget())

    class Recorder(RunHook):
        def on_instance_completed(self, *, result):
            info = result.info
            status = info.get("exit_status") or "unknown"
            stats = info.get("model_stats") or {}
            trajectory = []
            for index, step in enumerate(result.trajectory):
                if step.get("action"):
                    call_id = f"swe-{index}"
                    trajectory.extend([
                        {"type": "tool_call", "name": "shell", "raw": {"call_id": call_id,
                                                                           "state": step.get("state")},
                         "arguments": {"commands": [step["action"]]}},
                        {"type": "tool_output", "raw": {"call_id": call_id},
                         "output": step.get("observation", "")},
                    ])
            record = {
                "agent": "swe", "model": endpoint["model"] if endpoint else spec["model"],
                "finished": status in {"submitted", "exit_command"}, "exit_status": status,
                "num_turns": len(result.trajectory),
                "usage": {"input_tokens": stats.get("tokens_sent", 0),
                          "output_tokens": stats.get("tokens_received", 0)},
                "result": result.trajectory[-1].get("thought", "") if result.trajectory else "",
                "trajectory": trajectory,
            }
            (output / "agent.json").write_text(json.dumps(record, indent=2, default=str) + "\n")

    run.add_hook(Recorder())
    writer = _checkpoint_writer(run.agent) if endpoint else nullcontext()
    with closing(checks), patch.object(local, "_check_bash_command", check_bash), writer:
        try:
            run.run()
        finally:
            run.env.close()


if __name__ == "__main__":
    _worker(json.load(sys.stdin))
