"""An ELT agent hook for ADE's original setup and evaluation harness."""

import os
import sys
from dataclasses import replace
import tempfile
import time
from contextlib import chdir, contextmanager
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import yaml

import worker_storage
import repair_policy

from runner import EXTRA, AGENTS, SOURCE, agent_defaults, agent_options, command, current_options, require, run_agent, within

REPO = SOURCE / "ade-bench"


class ExternalAgent(Enum):
    # ADE uses .value for logging and plugin compatibility.
    SWE = "swe"
    OPENHANDS = "openhands"
    SPIDER = "spider"
    PI = "pi"
    MINI_SWE = "mini-swe"
    OPENCODE = "opencode"
    CODEX_CLI = "codex-cli"
    DEEP_AGENTS = "deep-agents"
    MINIMAX_CODE = "minimax-code"


def supported(task, db):
    return (task.get("status") == "ready"
            and any(v["db_type"] == db and v["project_type"] == "dbt"
                    for v in task.get("variants", []))
            and any(p["key"] == "base" for p in task.get("prompts", [])))


def _supported(path, db):
    task = yaml.load(path.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    return task if supported(task, db) else None


def tasks(db):
    return sorted(path.parent.name for path in require(REPO / "tasks").glob("*/task.yaml")
                  if _supported(path, db) is not None)


def submission_copy_timeout(cleanup, db):
    # A complete /app copy can include a large DuckDB database.
    seconds = max(1, cleanup - 1)
    return max(300, seconds) if db == "duckdb" and repair_policy.enabled() else seconds


def effective_limits(resolved, db):
    if os.getenv("ELT_EVAL_PROFILE") != "pilot1":
        return resolved
    seconds = resolved.test_execution
    if db == "duckdb" and repair_policy.enabled():
        seconds = max(seconds, repair_policy.ADE_MIN_TEST_SECONDS)
        # ADE wraps setup, agent execution and artifact collection in one timer.
        resolved = replace(
            resolved,
            setup=max(resolved.setup, repair_policy.ADE_MIN_SETUP_SECONDS),
            cleanup=submission_copy_timeout(resolved.cleanup, db) + 1,
        )
    return replace(resolved, agent_execution=7200, test_execution=seconds)


def failure_mode(result, modes):
    if result["finished"]:
        return modes.NONE
    detail = f"{result.get('exit_status')} {result.get('error')}".lower()
    if "timeout" in detail or "timed out" in detail:
        return modes.AGENT_TIMEOUT
    if any(token in detail for token in ("context_length", "context window", "context length")):
        return modes.CONTEXT_LENGTH_EXCEEDED
    if any(token in detail for token in ("ratelimit", "rate_limit", "quota", "rate limit")):
        return modes.QUOTA_EXCEEDED
    return modes.UNKNOWN_AGENT_ERROR


def wait_for_recorded_shell(session, timeout=60):
    """Before setup, require a response from the shell inside the recorder."""
    from uuid import uuid4
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # A shell initialising under asciinema can lose the first tmux keystrokes.
        # Only the readiness marker may repeat. Never send a setup script twice.
        if session.container.exec_run(["test", "-f", str(session._recording_path)]).exit_code:
            time.sleep(0.25)
            continue
        channel = "ready-" + uuid4().hex
        session.send_keys(["tmux wait -S " + channel, "Enter"])
        reply = session.container.exec_run(["timeout", "3s", "tmux", "wait", channel])
        if reply.exit_code == 0:
            worker_storage.lifecycle("ade_shell_ready")
            return
    raise TimeoutError("ADE recorded shell did not signal readiness")


@contextmanager
def recorded_shell_guard(enabled):
    if not enabled:
        yield
        return
    from ade_bench.terminal.tmux_session import TmuxSession
    original = TmuxSession.start

    def start(session):
        original(session)
        if session._recording_path:
            wait_for_recorded_shell(session)

    with patch.object(TmuxSession, "start", start):
        yield


@contextmanager
def worker_terminal(harness, db):
    """Augment ADE's per-trial Compose file without modifying its source checkout."""
    if db != "duckdb" or not worker_storage.enabled():
        yield
        return

    start = harness.spin_up_terminal

    @contextmanager
    def with_storage(**kwargs):
        if repair_policy.enabled():
            # tmux writes this bind-mounted file as root. Keep it writable by ADE.
            session_logs = kwargs["sessions_path"]
            session_logs.mkdir(exist_ok=True, parents=True)
            (session_logs / "agent.log").touch(mode=0o600, exist_ok=False)
        config = yaml.safe_load(kwargs["docker_compose_path"].read_text())
        client = config["services"]["client"]
        # Only the exact, shared DuckDB Dockerfile is eligible for reuse.
        image = os.getenv("ELT_EVAL_ADE_IMAGE")
        if image and kwargs["docker_compose_path"].resolve() == (
            REPO / "shared/defaults/docker-compose-duckdb-dbt.yaml"
        ).resolve():
            if client["build"] != {"context": "${T_BENCH_REPO_ROOT}",
                                   "dockerfile": "docker/base/Dockerfile.duckdb-dbt"}:
                raise RuntimeError("ADE base recipe changed")
            del client["build"]
            client.update(image=image, pull_policy="never")
            kwargs["no_rebuild"] = True
        if parent := worker_storage.worker_slice():
            client["cgroup_parent"] = parent
        with worker_storage.worker_volumes(("/app", "/tmp", "/seeds")) as volumes:
            for target, name in volumes.items():
                key = "worker_" + target[1:]
                config.setdefault("volumes", {})[key] = {"external": True, "name": name}
                client.setdefault("volumes", []).append(f"{key}:{target}")
            with tempfile.TemporaryDirectory(prefix="ade-compose-") as tmp:
                path = Path(tmp) / "compose.yaml"
                path.write_text(yaml.safe_dump(config))
                kwargs["docker_compose_path"] = path
                with start(**kwargs) as terminal:
                    yield terminal

    # ADE runs each trial in a worker thread. The adapter process handles only this run.
    with patch.object(harness, "spin_up_terminal", with_storage), recorded_shell_guard(repair_policy.enabled()):
        yield


def _selected_task(task_id, db):
    # Listing already inspected the roster. Revalidate just this task before
    # starting the native harness, including when called outside run.py.
    if task_id and Path(task_id).name == task_id and task_id != "..":
        path = within(REPO / "tasks", Path(task_id) / "task.yaml")
        if path.is_file():
            task = _supported(path, db)
            if task is not None:
                return task
    raise ValueError(f"Unsupported ADE task/backend: {task_id}/{db}")


def run(task_id, output, model, db):
    task = _selected_task(task_id, db)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from ade_bench.agents.agent_factory import AgentFactory
    from ade_bench.agents.agent_name import AgentName
    from ade_bench.agents.base_agent import AgentResult, BaseAgent
    from ade_bench import harness
    from ade_bench.harness_models import FailureMode
    from ade_bench.utils.timeout_manager import TimeoutManager

    options = current_options()
    identity = {
        **{h: ExternalAgent(h) for h in EXTRA},
        "codex": AgentName.OPENAI_CODEX, "claude": AgentName.CLAUDE_CODE,
        "swe": ExternalAgent.SWE, "openhands": ExternalAgent.OPENHANDS,
    }[options.agent]
    filename = {"codex": "AGENTS.md", "claude": "CLAUDE.md"}.get(options.agent)
    defaults = agent_defaults()
    model = model or defaults.model
    timeouts = TimeoutManager.get_default_timeouts()
    agent_timeout = task.get("max_agent_timeout_sec") or timeouts.agent_execution

    class ELTAgent(BaseAgent):
        NAME = identity

        def perform_task(self, task_prompt, session, logging_dir=None, task_name=None):
            started = time.monotonic()
            # Native logging_dir is unique even if one task has multiple variants.
            logs = logging_dir or output
            instructions = ""
            if filename:
                config = command("docker", "exec", session.container.name, "cat",
                                 f"/app/{filename}", timeout=30).stdout
                instructions = f"Project instructions (/app/{filename}):\n{config}"
            # ADE invokes this hook in a worker thread, where context variables start fresh.
            with agent_options(options):
                result = run_agent(session.container.name, task_prompt, "/app", logs,
                                   model, timeout=agent_timeout,
                                   extra_instructions=instructions)
            command("docker", "cp", f"{session.container.name}:/app", logs / "submission",
                    timeout=submission_copy_timeout(timeouts.cleanup, db))
            usage = result["usage"] or {}
            return AgentResult(
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                num_turns=result["num_turns"], model_name=result["model"],
                runtime_ms=int((time.monotonic() - started) * 1000),
                failure_mode=failure_mode(result, FailureMode),
            )

    class ELTFactory(AgentFactory):
        @property
        def agent_name(self):
            return identity

        def get_agent(self, **kwargs):
            return ELTAgent(**kwargs)

    # Match the agent time limit in both the adapter and ADE's outer timer.
    # Keep longer task-specific deadlines. Change only the repair cohort.
    native_limits = TimeoutManager.get_timeouts_for_task

    def adjusted_limits(task):
        return effective_limits(native_limits(task), db)

    with chdir(REPO), worker_terminal(harness, db), patch.object(
        TimeoutManager, "get_timeouts_for_task", staticmethod(adjusted_limits)
    ):
        native = harness.Harness(
            dataset_path=REPO / "tasks", output_path=output, run_id="native",
            agent_factory=ELTFactory(), model_name=model,
            task_ids=[f"{task_id}.base"], db_type=db, project_type="dbt",
            plugin_set_names=["none"], n_concurrent_trials=1, n_attempts=1,
            max_episodes=defaults.max_turns, upload_results=False,
        ).run()
    if not native.results:
        raise RuntimeError("ADE did not evaluate the selected task")
    errors = [r.failure_mode.value for r in native.results if r.failure_mode.is_error()]
    return {"status": "error" if errors else "evaluated",
            "agent": options.agent, "agent_implementation": AGENTS[options.agent], "harness_errors": errors,
            "native_result": native.model_dump(mode="json")}
