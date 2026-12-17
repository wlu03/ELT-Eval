"""An ELT agent hook for ADE's original setup and evaluation harness."""

import sys
import time
from enum import Enum

import yaml

from runner import AGENTS, SOURCE, agent_defaults, agent_options, command, current_options, require, run_agent

REPO = SOURCE / "ade-bench"


class ExternalAgent(Enum):
    # ADE uses .value for logging and plugin compatibility.
    SWE = "swe"
    OPENHANDS = "openhands"


def supported(task, db):
    return (task.get("status") == "ready"
            and any(v["db_type"] == db and v["project_type"] == "dbt"
                    for v in task.get("variants", []))
            and any(p["key"] == "base" for p in task.get("prompts", [])))


def tasks(db):
    return sorted(path.parent.name for path in require(REPO / "tasks").glob("*/task.yaml")
                  if supported(yaml.safe_load(path.read_text()), db))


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


def run(task_id, output, model, db):
    from contextlib import chdir

    path = REPO / "tasks" / task_id / "task.yaml"
    if path.parent.name != task_id or not path.is_file():
        raise ValueError(f"Unknown ADE task: {task_id}")
    task = yaml.safe_load(path.read_text())
    if not supported(task, db):
        raise ValueError(f"Unsupported ADE task/backend: {task_id}/{db}")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from ade_bench.agents.agent_factory import AgentFactory
    from ade_bench.agents.agent_name import AgentName
    from ade_bench.agents.base_agent import AgentResult, BaseAgent
    from ade_bench.harness import Harness
    from ade_bench.harness_models import FailureMode
    from ade_bench.utils.timeout_manager import TimeoutManager

    options = current_options()
    identity = {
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
                    timeout=max(1, timeouts.cleanup - 1))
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

    with chdir(REPO):
        native = Harness(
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
