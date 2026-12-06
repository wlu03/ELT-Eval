"""DataClawEval engine preparation, ELT agent bridge, and native grading."""

import importlib.util
import json
import os
import shlex
import time
from collections import defaultdict
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from uuid import uuid4

from runner import SOURCE, command, require, run_agent, within
from tinker_backend import FORMAT_ERROR_TOOL

REPO = SOURCE / "DataClawEval"
DEFAULT_DB = "native"
IMAGE = (
    "dicemy/dataclaweval@"
    "sha256:be7ba5325da78d7f33c09730c052c5b7a8a0069877077ad740eb78fa12944d5f"
)
WORKDIR = "/tmp_workspace"


@cache
def load_helper(path):
    """Load an upstream helper without changing the runner's import path."""
    spec = importlib.util.spec_from_file_location(f"elt_eval_dataclaw_{path.stem}", require(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def helpers(relative):
    return load_helper(REPO / "src" / relative)


def task_files():
    result = {}
    for task in sorted(require(REPO / "tasks").glob("*/*/*/task.md")):
        task_id = task.parent.name
        if task_id in result:
            raise ValueError(f"Duplicate DataClawEval task directory: {task_id}")
        result[task_id] = task
    return result


def tasks(db):
    return sorted(task_files()) if db == DEFAULT_DB else []


@contextmanager
def prepared(task, workspace, output, phase):
    """Start the released image and prepare the engine named by the task."""
    runtime = helpers("utils/docker_utils.py")
    image = os.environ.get("DATACLAWEVAL_IMAGE", IMAGE)
    platform = os.environ.get("DATACLAWEVAL_PLATFORM", "linux/amd64")
    name = f"elt-eval-dataclaw-{uuid4().hex[:12]}"
    init = require(workspace / "init")
    try:
        command(
            "docker", "run", "-d", "--name", name, "--pull", "never",
            "--platform", platform, "--network", "none",
            "--hostname", "localhost", "--env", "SPARK_LOCAL_IP=127.0.0.1",
            image, "/bin/bash", "-c", "touch /tmp/elt-eval-ready && exec sleep infinity",
            log=output / f"{phase}-container.log", timeout=120,
        )
        for _ in range(120):
            ready = command("docker", "exec", name, "test", "-f", "/tmp/elt-eval-ready",
                            check=False, timeout=10)
            if ready.returncode == 0:
                break
            state = command("docker", "inspect", "--format", "{{.State.Status}}", name,
                            check=False, timeout=10)
            if state.stdout.strip() in {"exited", "dead"}:
                break
            time.sleep(1)
        if ready.returncode:
            command("docker", "logs", name, check=False, log=output / f"{phase}-startup.log",
                    timeout=30)
            raise RuntimeError(f"DataClawEval {phase} startup failed; see {phase}-startup.log")
        # Native setup copies these files into the workspace, then removes
        # them. Avoid retaining a second readable copy under /app.
        command("docker", "exec", name, "mkdir", "-p", WORKDIR, timeout=30)
        command("docker", "cp", f"{init}/.", f"{name}:{WORKDIR}", timeout=60)
        command("docker", "exec", name, "chmod", "-R", "u+w", WORKDIR, timeout=30)
        environment = task["environment"]
        if environment.get("metastore", True):
            runtime.start_metastore(name)
        init_cmd = environment.get("init_cmd", "spark-submit {init_script}")
        if init_cmd:
            runtime.init_database(name, init_cmd, environment.get("init_script_name", "init_db.py"))
        if environment.get("gateway_cmd"):
            runtime.start_gateway(name, environment["gateway_cmd"], environment.get("gateway_port", 10000))
        runtime.run_warmup(name, task["warmup"])
        command("docker", "exec", name, "find", WORKDIR, "-mindepth", "1", "-maxdepth", "1",
                "!", "-name", "prompt.txt", "-exec", "rm", "-rf", "{}", "+", timeout=30)
        yield name
    finally:
        command("docker", "rm", "-f", name, check=False, timeout=60)


def decoded(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def shell_operation(command_text, state):
    if state is not None and command_text.split():
        verb = command_text.split(maxsplit=1)[0]
        if verb in {"edit", "insert"} and state.get("open_file") not in (None, "", "n/a"):
            return "Write", {"file_path": state["open_file"], "change_type": verb}
        if verb in {"open", "create"}:
            try:
                _, path, *_ = shlex.split(command_text)
            except ValueError:
                pass
            else:
                if verb == "open":
                    return "Read", {"file_path": path}
                return "Write", {"file_path": path, "change_type": verb}
    return "Bash", {"command": command_text}


def transcript_operations(turn, *, swe=False):
    raw = turn.get("raw") if isinstance(turn.get("raw"), dict) else {}
    name = turn.get("name", "")
    if name == FORMAT_ERROR_TOOL:
        return []
    arguments = decoded(turn.get("arguments"))
    arguments = arguments if isinstance(arguments, dict) else {}
    if name in {"shell", "shell_call", "local_shell_call", "bash", "container_bash"}:
        shell = raw.get("action") or arguments
        commands = shell.get("commands") or shell.get("command") or shell.get("command_text") or []
        if isinstance(commands, str):
            commands = [commands]
        state = (raw.get("state") or {}) if swe else None
        return [shell_operation(command, state) for command in commands]
    if name in {"apply_patch", "apply_patch_call"}:
        operation = raw.get("operation") or arguments.get("operation") or arguments
        path = operation.get("path")
        if path:
            return [("Write", {"file_path": path, "change_type": operation.get("type")})]
    return [(name, arguments)] if name else []


def transcript_outputs(turn):
    raw = turn.get("raw") if isinstance(turn.get("raw"), dict) else {}
    value = decoded(raw.get("output", turn.get("output")))
    if isinstance(value, dict) and isinstance(value.get("output"), list):
        value = value["output"]
    chunks = value if isinstance(value, list) else [value]
    for chunk in chunks:
        if isinstance(chunk, dict) and ("stdout" in chunk or "stderr" in chunk):
            output = "\n".join(part for part in (chunk.get("stdout"), chunk.get("stderr")) if part)
            outcome = chunk.get("outcome") or {}
            if outcome.get("exit_code") is not None:
                output = f"Exit Code: {outcome['exit_code']}\n{output}"
            yield output
        elif chunk is not None:
            yield chunk if isinstance(chunk, str) else json.dumps(chunk, default=str)


def native_transcript(agent):
    """Encode the recorded operations in the upstream process grader's format."""
    ir = helpers("agents/common/transcript_ir.py")
    model = agent.get("model") or ""
    swe = agent.get("agent") == "swe"
    pending = defaultdict(list)
    lines = []
    for index, turn in enumerate(agent.get("trajectory", [])):
        if turn.get("type") not in {"tool_call", "tool_output"}:
            continue
        raw = turn.get("raw") if isinstance(turn.get("raw"), dict) else {}
        call_id = raw.get("call_id") or raw.get("id")
        if turn.get("type") == "tool_call":
            for operation_index, (name, args) in enumerate(transcript_operations(turn, swe=swe)):
                event_id = f"elt_eval_{index}_{operation_index}"
                lines.append(ir.tool_use_line(event_id, name, args, model=model))
                pending[call_id].append(event_id)
        elif turn.get("type") == "tool_output":
            ids = pending.pop(call_id, [])
            for event_id, output in zip(ids, transcript_outputs(turn)):
                lines.append(ir.tool_result_line(event_id, output, model=model))
    usage = agent.get("usage") or {}
    if usage or lines:
        lines.append(ir.result_line(
            input_tokens=usage.get("input_tokens") or 0,
            output_tokens=usage.get("output_tokens") or 0,
            cache_read=(usage.get("input_tokens_details") or {}).get("cached_tokens") or 0,
            total_cost_usd=usage.get("total_cost_usd") or 0.0,
            num_turns=agent.get("num_turns") or 0,
            result_text=agent.get("result") or "",
        ))
    return "\n".join(lines) + "\n" if lines else ""


def run(task_id, output, model, db):
    files = task_files() if db == DEFAULT_DB else {}
    if task_id not in files:
        raise ValueError(f"Unsupported DataClawEval task/backend: {task_id}/{db}")
    output = Path(output)
    task = helpers("utils/task_parser.py").parse_task_md(files[task_id])
    workspace = within(REPO, Path(task["workspace_path"]).relative_to(REPO.resolve()))
    gold = require(workspace / "gt")
    require(gold / "grade.py")
    prompt = helpers("agents/common/system_prompt.py").build_prompt_with_env(task["prompt"])
    prompt_file = output / "native_prompt.txt"
    prompt_file.write_text(task["prompt"], encoding="utf-8")

    submission = output / "submission"
    submission.mkdir()
    with prepared(task, workspace, output, "solver") as name:
        command("docker", "cp", prompt_file, f"{name}:{WORKDIR}/prompt.txt", timeout=30)
        agent = run_agent(name, prompt, WORKDIR, output, model, timeout=task["timeout_seconds"])
        command("docker", "cp", f"{name}:{WORKDIR}/.", submission, timeout=120)

    # Replay the submitted files on a separately initialized native engine.
    # Solver processes never see grading assets or the host-written transcript.
    if (submission / "gt").exists() or (submission / "gt").is_symlink():
        raise RuntimeError("The submission uses the native grader's reserved gt directory")
    transcript = output / "chat.jsonl"
    transcript.write_text(native_transcript(agent), encoding="utf-8")
    with prepared(task, workspace, output, "verifier") as name:
        runtime = helpers("utils/docker_utils.py")
        # MySQL grading queries the server directly, unlike Hive SQL grading's
        # Spark client. Its gateway stop command would shut down that server.
        if task["engine"] != "mysql":
            runtime.stop_gateway(name, task["environment"].get("gateway_stop_cmd"))
        command("docker", "cp", f"{submission}/.", f"{name}:{WORKDIR}", timeout=120)
        command("docker", "cp", gold, f"{name}:{WORKDIR}/gt", timeout=60)
        command("docker", "cp", transcript, f"{name}:/tmp/dataclaw_chat.jsonl", timeout=30)
        scores = helpers("utils/grading.py").run_grading(name, task["automated_checks"], output)

    # Transport and reference execution failures produce no valid grade.
    # Keep the native record, including candidate-side diagnostics.
    if not isinstance(scores, dict) or "overall_score" not in scores:
        raise RuntimeError("The native DataClawEval grader did not return its overall score")
    error = scores.get("error")
    infrastructure_error = set(scores) == {"overall_score", "error"} or str(error).startswith((
        "ground_truth failed", "ground_truth_failed", "ground_truth timeout",
        "ground_truth execution timeout", "read_gt_failed:", "gt_read_failed:",
        "gt_result_read_failed:",
    ))
    return {
        "status": "error" if infrastructure_error else "evaluated",
        "native_task_id": task["task_id"],
        "native_engine": task["engine"],
        "agent_finished": agent["finished"],
        "native_result": scores,
        **({"error": error} if infrastructure_error else {}),
    }
