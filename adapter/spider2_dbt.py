"""Spider's supplied dbt project -> native results_metadata.jsonl evaluation."""

import json
import os
import re
import runpy
import shutil

import yaml

import repair_policy
from runner import (
    SOURCE, RUNTIME_IMAGE, agent_defaults, command, container, current_agent, require, run_project, within,
)
from workspaces import copy_workspace

REPO = SOURCE / "Spider2"
BENCH = REPO / "spider2-dbt"


def _sdk_tool_instructions(agent):
    if agent == "codex":
        shell, edits = "shell", "apply_patch with absolute paths"
    elif agent == "swe":
        shell, edits = "bash", "the file editing tools or bash"
    else:
        shell = "mcp__elt__container_bash" if agent == "claude" else "container_bash"
        edits = shell
    finish = ("Use the submit tool for Terminate after verifying the required DuckDB file."
              if agent == "swe" else "For Terminate, return the required DuckDB filename in your final response.")
    return (
        "The Spider prompt preserves native action names. Use actual tool calls. "
        f"Use {shell} for Bash, Python's duckdb library through {shell} for LOCAL_DB_SQL, "
        f"and {edits} for CreateFile and EditFile. {finish} "
        "All native task requirements and restrictions remain in force."
    )


def tool_instructions():
    agent = current_agent()
    if os.getenv("ELT_EVAL_PROFILE") != "pilot1" and agent in {"codex", "swe", "claude", "openhands"}:
        return _sdk_tool_instructions(agent)
    tools = {
        "spider": "Use the Spider Bash, CreateFile and EditFile actions. Use Terminate for the filename.",
        "pi": "Use bash, read, write and edit.",
        "mini-swe": "Use the bash action and its native submission marker.",
        "opencode": "Use shell, read, write and edit.",
        "codex-cli": "Use exec_command for commands. Run /tmp/elt-submit once the file is ready.",
        "deep-agents": "Use the filesystem and shell tools.",
        "minimax-code": "Use the available shell and editing tools.",
        "codex": "Use shell for commands and apply_patch with absolute paths for edits.",
        "swe": "Use bash and the SWE editing tools.",
        "claude": "Use container_bash for commands and edits.",
        "openhands": "Use container_bash for commands and edits.",
    }
    finish = ("Put only the DuckDB filename in the discussion for the submit call."
              if agent == "swe" else "Return only the DuckDB filename in your final response.")
    if repair_policy.enabled():
        if agent == "spider":
            finish = "Pass only the existing DuckDB filename as the Terminate output."
        elif agent in ("codex-cli", "mini-swe", "pi", "deep-agents", "opencode", "minimax-code"):
            finish = "Record the existing DuckDB filename in /tmp/elt-eval-answer before finishing."
        else:
            finish += " Use the exact filename, without Markdown, explanation or any other text."
    if os.getenv("ELT_COMPARE_ARM") == "pilot2" and agent in ("codex", "claude", "openhands"):
        action = "finish" if agent == "openhands" else "submit"
        finish = f"Pass only the existing DuckDB filename in the message argument to {action}."
    return (f"Use actual tool calls for the Spider actions. {tools[agent]} "
            f"Use Python's duckdb library for LOCAL_DB_SQL. {finish} "
            "All native task requirements and restrictions remain in force.")


def submission_metadata(task_id, workspace, answer):
    # Spider treats an empty or nonexistent submission as a text answer (zero).
    path = (answer or "").strip().removeprefix("/workspace/")
    metadata = {"instance_id": task_id, "answer_type": "answer", "answer_or_path": path}
    if path.endswith(".duckdb") and "\x00" not in path:
        try:
            candidate = within(workspace, path)
            if candidate.is_file() and candidate == workspace.resolve() / path:
                metadata["answer_type"] = "file"
        except (ValueError, OSError, RuntimeError):
            pass  # Invalid paths and symlink loops are invalid submissions.
    return metadata


# Native evaluate.py catches every exception from duckdb_match and awards zero.
# Preserve ordinary mismatches (including absent prediction tables), but surface
# exceptions escaping the comparator, such as corrupt gold or invalid parameters.
EVALUATE = """
import evaluate
compare = evaluate.duckdb_match
errors = []
def checked(*args, **kwargs):
    try:
        return compare(*args, **kwargs)
    except Exception as error:
        errors.append(error)
        raise
evaluate.duckdb_match = checked
evaluate.main()
if errors:
    raise errors[0]
"""


def records(path):
    return [json.loads(line) for line in require(path).read_text().splitlines() if line.strip()]


def tasks(db):
    if db != "duckdb":
        return []
    return sorted(row["instance_id"] for row in records(BENCH / "examples/spider2-dbt.jsonl"))


def native_prompt(task):
    """Render Spider's complete DBT prompt, including all execution/edit rules."""
    directory = REPO / "methods/spider-agent-dbt/spider_agent/agent"
    prompts = runpy.run_path(str(require(directory / "prompts.py")))
    actions = runpy.run_path(str(require(directory / "action.py")))
    names = ("Bash", "Terminate", "CreateFile", "EditFile", "LOCAL_DB_SQL")
    return prompts["DBT_SYSTEM"].format(
        work_dir="/workspace", max_steps=agent_defaults().max_turns,
        action_space="".join(actions[name].get_action_description() for name in names),
        task=task["instruction"],
    )


def parse_score(stdout):
    # This is the native evaluator's final aggregate, not the agent's claimed status.
    lines = stdout.strip().splitlines()
    match = re.search(r"^([0-9.]+)\s+(\d+)\s+(\d+)\s*$", lines[-1]) if lines else None
    if not match or int(match[3]) != 1 or int(match[2]) not in (0, 1):
        raise RuntimeError("Spider did not report exactly one evaluated task; see evaluation.log")
    score = float(match[1])
    if score != int(match[2]):
        raise RuntimeError("Inconsistent native Spider aggregate")
    return {"score": score, "correct": int(match[2]), "total": int(match[3])}


# Only these official project folders are eligible for an ungraded run.
DEFERRED_GOLD = {
    "airbnb002": "airbnb.duckdb",
    "biketheft001": "biketheft.duckdb",
    "gitcoin001": "gitcoin.duckdb",
    "google_ads001": "google_ads.duckdb",
}


def deferred_files(task_id):
    """Return the exact known optional assets, never a general missing-file bypass."""
    if task_id not in DEFERRED_GOLD:
        return {}
    name = DEFERRED_GOLD[task_id]
    files = {"missing_reference": BENCH / "evaluation_suite/gold" / task_id / name}
    if task_id == "gitcoin001":
        files["missing_input"] = BENCH / "examples" / task_id / name
    return files


def asset_flags(task_id):
    if (os.getenv("ELT_EVAL_PROFILE") != "pilot1"
            or os.getenv("ELT_EVAL_UNGRADED_SPIDER") != task_id):
        return {}
    return {flag: str(path.resolve()) for flag, path in deferred_files(task_id).items() if not path.is_file()}


def run(task_id, output, model, db, *, initial_flags=None):
    tasks_for_db = records(BENCH / "examples/spider2-dbt.jsonl") if db == "duckdb" else []
    task = next((row for row in tasks_for_db if row["instance_id"] == task_id), None)
    if task is None:
        raise ValueError(f"Unsupported Spider task/backend: {task_id}/{db}")
    project = BENCH / "examples" / task_id
    suite = BENCH / "evaluation_suite"
    config = yaml.safe_load(require(project / "dbt_project.yml").read_text())
    profiles = yaml.safe_load(require(project / "profiles.yml").read_text())
    profile = profiles[config["profile"]]
    target = profile["outputs"][profile["target"]]
    if target["type"] != "duckdb":
        raise ValueError("Only the native DuckDB variant is supported for Spider 2.0-DBT")
    database = target["path"]
    flags = asset_flags(task_id) if initial_flags is None else initial_flags
    start = within(project, database)
    if str(start) != flags.get("missing_input"):
        require(start)

    gold_record = next(row for row in records(suite / "gold/spider2_eval.jsonl")
                       if row["instance_id"] == task_id)
    comparisons = gold_record["evaluation"]
    if isinstance(comparisons, dict):
        comparisons = [comparisons]
    for comparison in comparisons:
        if comparison["func"] != "duckdb_match":
            raise ValueError(f"Unsupported Spider submission type: {comparison['func']}")
        files = comparison["parameters"]["gold"]
        for filename in ([files] if isinstance(files, str) else files):
            reference = within(suite / "gold" / task_id, filename)
            if str(reference) != flags.get("missing_reference"):
                require(reference)

    workspace, agent = run_project(
        project, task_id, native_prompt(task), output, model, extra_instructions=tool_instructions()
    )
    if not agent["finished"]:
        raise RuntimeError(f"Agent failed ({agent.get('exit_status') or 'unknown'}). See agent.json")
    submission = output / "submission"
    metadata = submission_metadata(task_id, workspace, agent.get("result"))
    (submission / "results_metadata.jsonl").write_text(json.dumps(metadata) + "\n")

    if flags:
        # Keep a real submission and trace. Never run the grader with absent files.
        return dict(status="ungraded", agent_finished=True, native_result=None, score=None,
                    asset_flags=flags, grading_status="unavailable" if "missing_input" in flags
                    else "deferred")

    # Expose only the selected gold files to the grader.
    gold = output / "gold"
    gold.mkdir()
    shutil.copy2(suite / "gold/spider2_eval.jsonl", gold)
    copy_workspace(suite / "gold" / task_id, gold / task_id)
    with container(RUNTIME_IMAGE, "/evaluation", [
        (suite, "/evaluation", True), (submission, "/submission", True),
        (gold, "/gold", True),
    ]) as name:
        evaluated = command(
            "docker", "exec", name, "python", "-c", EVALUATE,
            "--result_dir", "/submission", "--gold_dir", "/gold",
            log=output / "evaluation.log", timeout=3600,
        )
    return {"status": "evaluated", "agent_finished": agent["finished"],
            "native_result": parse_score(evaluated.stdout)}
