"""Attach the ELT-Bench SWE-agent loop to a benchmark's own task container."""

import asyncio
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from contextlib import suppress
from functools import cache
from pathlib import Path

from tinker_backend import model_endpoint, model_usage

PYTHON38_FLAKE8 = "7.1.2"
DEFAULT_FLAKE8 = "7.3.0"


@cache
def _lint_wheels():
    """SWE's editor installs flake8 even in a network-isolated task."""
    import importlib.util
    env = os.environ.copy()
    if importlib.util.find_spec("pip") is None:
        # The study's isolated Python ships pip as a wheel, without installing it.
        import ensurepip
        wheel = next((Path(ensurepip.__file__).parent / "_bundled").glob("pip-*.whl"))
        env["PYTHONPATH"] = str(wheel)
    folder = tempfile.TemporaryDirectory(prefix="elt-eval-swe-wheels-")
    try:
        # Keep each wheel set separate for the older resolver on Python 3.8.
        for python_version, flake8_version in (("3.8.10", PYTHON38_FLAKE8), ("3.9", DEFAULT_FLAKE8)):
            subprocess.run([sys.executable, "-m", "pip", "download", "--disable-pip-version-check",
                            "--only-binary=:all:", "--dest", str(Path(folder.name) / flake8_version),
                            "--python-version", python_version, f"flake8=={flake8_version}"],
                           check=True, timeout=90, capture_output=True, env=env)
    except BaseException:
        folder.cleanup()
        raise
    return folder


def _upload_tree(container, source, destination):
    # Extract as the container user, including in cap-dropped sandboxes where
    # docker cp can leave host-owned files the agent cannot edit.
    with tempfile.TemporaryFile() as staged:
        with tarfile.open(fileobj=staged, mode="w") as archive:
            archive.add(source, arcname=".")
        staged.seek(0)
        subprocess.run(["docker", "exec", container, "mkdir", "-p", "--", destination],
                       check=True, timeout=30)
        subprocess.run(["docker", "exec", "-i", container, "tar", "--no-same-owner",
                        "--no-overwrite-dir", "-xf", "-", "-C", destination],
                       stdin=staged, check=True, timeout=120)


def run_swe(container, prompt, workdir, output, model, *, timeout, protected, roots,
            extra_instructions, options):
    from runner import ROOT, SOURCE, write_json

    root = SOURCE / "ELT-Bench/agents/SWE-agent"
    python = ROOT / os.environ.get("ELT_EVAL_SWE_PYTHON", str(root / ".venv/bin/python"))
    if not python.is_file():
        raise FileNotFoundError("Set ELT_EVAL_SWE_PYTHON to a Python with ELT-Bench SWE-agent dependencies")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    wheelhouse = "/tmp/elt-eval-swe-wheels"
    _upload_tree(container, _lint_wheels().name, wheelhouse)
    (output / "prompt.txt").write_text(prompt)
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
    from swerex.runtime.abstract import (
        CreateBashSessionRequest, CreateBashSessionResponse, ReadFileResponse, UploadResponse,
        WriteFileResponse,
    )
    from unittest.mock import patch

    workdir = spec["workdir"]
    container = spec["container"]
    exec_base = ["docker", "exec", "--workdir", workdir]

    def docker_exec(*args, **kwargs):
        return subprocess.run([*exec_base, "-i", container, *args], check=True, **kwargs)

    def check_bash(command):
        # This subprocess only parses syntax. It does not execute the agent's command.
        # Include time for the Docker daemon to attach on the shared data volume.
        syntax_timeout = 180 if os.getenv("ELT_EVAL_PROFILE") == "pilot1" else 15
        result = subprocess.run([*exec_base, "-i", container, "bash", "-n"], input=command,
                                capture_output=True, text=True, timeout=syntax_timeout)
        if result.returncode:
            raise BashIncorrectSyntaxError(result.stderr, extra_info={"bash_stdout": result.stdout,
                                                                      "bash_stderr": result.stderr})

    class ContainerSession(local.BashSession):
        async def start(self):
            self._shell = pexpect.spawn(
                "docker", ["exec", "-it", "-w", workdir, container, "bash", "-c",
                           f"stty -echo && exec env TERM=dumb PS1={shlex.quote(self._ps1)} "
                           "bash --noprofile --norc -i"],
                encoding="utf-8", codec_errors="backslashreplace", echo=False,
            )
            self.shell.expect_exact(self._ps1, timeout=self.request.startup_timeout)
            commands = ["elt_eval_image_path=$PATH"]
            for startup in ("/etc/profile", *self.request.startup_source):
                path = shlex.quote(startup)
                commands.append(f"if [ -r {path} ]; then source {path}; fi")
            commands.append('export PATH="$elt_eval_image_path:$PATH"; unset elt_eval_image_path')
            commands.extend(self._get_reset_commands())
            self.shell.sendline("; ".join(commands))
            self.shell.expect_exact(self._ps1, timeout=self.request.startup_timeout)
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
            if source.name in {"submit", "edit_replace"} and source.is_dir():
                with tempfile.TemporaryDirectory(prefix="elt-eval-swe-tool-") as directory:
                    bundle = Path(directory) / source.name
                    shutil.copytree(source, bundle, symlinks=True)
                    if source.name == "submit":
                        # External graders consume the workspace itself.
                        (bundle / "bin/submit").write_text(
                            'printf "%s\\n" "<<SUBMISSION||" "Workspace submitted." "||SUBMISSION>>"\n'
                        )
                    else:
                        path = bundle / "install.sh"
                        script = path.read_text()
                        if "pip install flake8" not in script:
                            raise RuntimeError("The upstream SWE editor installer changed")
                        select_version = (
                            f'import sys; print("{PYTHON38_FLAKE8}" if sys.version_info < (3, 9) '
                            f'else "{DEFAULT_FLAKE8}")'
                        )
                        install = (
                            f"elt_eval_flake8_version=$(python -c {shlex.quote(select_version)}) &&\n"
                            f'    python -m pip install --no-index --find-links "{spec["wheelhouse"]}/$elt_eval_flake8_version" '
                            '"flake8==$elt_eval_flake8_version"'
                        )
                        path.write_text(script.replace("pip install flake8", install))
                    _upload_tree(container, bundle, request.target_path)
            elif source.is_dir():
                _upload_tree(container, source, request.target_path)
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
    with patch.object(local, "_check_bash_command", check_bash):
        try:
            run.run()
        finally:
            run.env.close()


if __name__ == "__main__":
    _worker(json.load(sys.stdin))
