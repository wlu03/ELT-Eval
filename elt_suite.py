"""Dispatch native ELT-Bench jobs in their isolated, pinned study checkout."""

import hashlib
import os
import subprocess
from pathlib import Path

import evaluation_queue as eq

def checkout(variable, pinned, standard):
    path = eq.ROOT.parent / pinned
    return Path(os.getenv(variable, path if path.is_dir() else eq.ROOT.parent / standard)).resolve()


ENV = checkout("ELT_COMPARISON_ENV", "ELT-Environment-model-comparison", "ELT-Environment")
BENCH = ENV / ".state/study/ELT-Bench"
TASKGEN = checkout("ELT_COMPARISON_TASKGEN", "ELT-taskgen-experiment-1", "ELT-taskgen")
SUITE = "elt-bench"
MAX_ACTIVE = 6


def revisions(*, allow_probe_patch=False):
    def diff(repo):
        return hashlib.sha256(
            subprocess.check_output(
                ["git", "-C", repo, "diff", "--binary", "HEAD", "--"]
            )
        ).hexdigest()

    # Only the model comparison uses the Cookbook 0.9 rollout adapter.
    # Pin its exact diff in the manifest and reject unrelated source edits.
    exclusions = [
        ":(exclude)src/elt_environment/probe.py", ":(exclude)src/elt_environment/env.py",
        ":(exclude)pilot/model_catalog.json", ":(exclude)pilot/host.sh",
    ] if allow_probe_patch else []
    subprocess.run(
        ["git", "-C", ENV, "diff", "--quiet", "HEAD", "--", *exclusions], check=True
    )
    result = dict(
        environment=eq.revision(ENV),
        bench=eq.revision(BENCH),
        taskgen=eq.revision(TASKGEN),
        bench_patch=diff(BENCH),
        taskgen_patch=diff(TASKGEN),
    )
    if allow_probe_patch:
        result["kimi_tool_adapter"] = hashlib.sha256((eq.ROOT / "kimi_codex.py").read_bytes()).hexdigest()
        result["tinker_backend"] = hashlib.sha256((eq.ROOT / "tinker_backend.py").read_bytes()).hexdigest()
        patch = diff(ENV)
        if patch != hashlib.sha256(b"").hexdigest():
            result["probe_patch"] = patch
    return result


def bases(selection, max_turns):
    for row in selection["rows"]:
        task = row[SUITE]
        required = [
            BENCH / "elt-bench/snowflake" / task / "config.yaml",
            BENCH / "evaluation/table.json",
            ENV / "pilot/comparison.py",
            ENV / "runtime/elt_bench_evaluation.py",
            ENV / ".state/elt-bench-100/assets/data_api.zip",
            ENV / ".state/elt-bench-100/assets/data_db.zip",
        ]
        for h in eq.HARNESSES:
            yield dict(
                key=f"{SUITE}/duckdb/{h}/{task}/repeat-01",
                benchmark=SUITE,
                difficulty=row["difficulty"],
                db="duckdb",
                harness=h,
                task=task,
                repeat=1,
                required_files=list(map(str, required)),
                argv=[
                    "pilot/host.sh",
                    "python",
                    "-Bu",
                    "pilot/comparison.py",
                    "--task",
                    task,
                    "--agent",
                    h,
                    "--max-turns",
                    str(max_turns),
                    "--summarization",
                    "off",
                ],
            )


def launch(job, path):
    # The study wrapper chooses the pinned worker venv per agent. Its private
    # .env is read by the coordinator only. No inference key enters Docker.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ELT_", "SNOWFLAKE_", "TINKER_", "PYTHONPATH"))
    }
    env.update(ELT_PILOT_TASKGEN=str(TASKGEN), ELT_COMPARISON_EVAL=str(eq.ROOT))
    return [*job["argv"], "--arm", job["arm"], "--output", str(path)], env
