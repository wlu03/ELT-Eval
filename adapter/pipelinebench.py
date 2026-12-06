"""PipelineBench's original task workspace and pytest validation."""

import fnmatch
import json
import re
import shutil
import tempfile
from pathlib import Path

import yaml

from runner import SOURCE, command, container, require, run_agent, write_json

REPO = SOURCE / "pipelinebench"
DEFAULT_DB = "native"
_TASK_ID = re.compile(r"[a-z0-9][a-z0-9_]*\Z")
_ISOLATED = ("--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges")

_DOCKERFILE = """\
FROM python:3.13-slim
RUN python -m pip install --no-cache-dir uv==0.11.16
WORKDIR /opt/pipelinebench
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-cache
COPY src/pipelinebench ./src/pipelinebench
RUN printf 'export PATH=/opt/pipelinebench/.venv/bin:$PATH\\n' > /etc/profile.d/pipelinebench.sh
ENV PATH=/opt/pipelinebench/.venv/bin:$PATH PYTHONPATH=/opt/pipelinebench/src
WORKDIR /workspace
"""

_PREPARE = """\
import sys
from pathlib import Path
from pipelinebench.tasks import load_task
from pipelinebench.workspace import prepare_workspace

task = load_task(sys.argv[1], Path('/native'))
for kind in ('submission', 'verification'):
    prepare_workspace(task, Path('/stage') / kind)
"""

_EVALUATE = """\
import sys
from pathlib import Path
from pipelinebench.runner import run_validation
from pipelinebench.tasks import load_task

task = load_task(sys.argv[1], Path('/native'))
print(run_validation(task, Path('/workspace')).model_dump_json())
"""


def _tasks_dir():
    return require(REPO / "benchmark/tasks")


def tasks(db):
    if db != DEFAULT_DB:
        return []
    return sorted(path.parent.name for path in _tasks_dir().glob("*/task.yaml")
                  if _TASK_ID.fullmatch(path.parent.name))


def _runtime(revision, log):
    image = f"elt-eval-pipelinebench:{revision[:12]}"
    if command("docker", "image", "inspect", image, check=False, timeout=30).returncode:
        with tempfile.TemporaryDirectory(prefix="elt-eval-pipelinebench-build-") as temp:
            build = Path(temp)
            for filename in ("pyproject.toml", "uv.lock"):
                shutil.copy2(require(REPO / filename), build / filename)
            shutil.copytree(require(REPO / "src/pipelinebench"), build / "src/pipelinebench")
            command("docker", "build", "-t", image, "-f", "-", build, input=_DOCKERFILE,
                    timeout=900, log=log)
    return image


def _transfer_submission(submission, verification, patterns):
    """Replay candidate files and deletions only at the task's writable paths."""
    def allowed(relative):
        return relative.parts[0] not in {"tests", "task.yaml", "problem.md"} and any(
            fnmatch.fnmatchcase(relative.as_posix(), pattern) for pattern in patterns
        )

    for target in verification.rglob("*"):
        if allowed(target.relative_to(verification)) and (target.is_symlink() or target.is_file()):
            target.unlink()
    for source in submission.rglob("*"):
        relative = source.relative_to(submission)
        if allowed(relative) and (source.is_symlink() or source.is_file()):
            target = verification / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target, follow_symlinks=False)


def run(task_id, output, model, db):
    if task_id not in tasks(db):
        raise ValueError(f"Unsupported PipelineBench task/backend: {task_id}/{db}")
    output = Path(output)
    task = _tasks_dir() / task_id
    spec = yaml.safe_load(require(task / "task.yaml").read_text(encoding="utf-8"))
    submission, verification = output / "submission", output / "verification"
    if any(path.exists() or path.is_symlink() for path in (submission, verification)):
        raise FileExistsError(f"PipelineBench requires a fresh attempt directory: {output}")

    revision = command("git", "rev-parse", "HEAD", cwd=REPO, timeout=30).stdout.strip()
    image = _runtime(revision, output / "build.log")
    # Native preparation has access to task assets. The solver container is
    # launched separately with only the workspace that preparation emitted.
    with container(image, "/workspace", [(task, f"/native/{task_id}", True),
                                          (output, "/stage", False)], limits=_ISOLATED) as name:
        command("docker", "exec", name, "python", "-c", _PREPARE, task_id, timeout=60,
                log=output / "setup.log")
    prompt = (submission / "problem.md").read_text(encoding="utf-8")
    allowed = spec["allowed_files"]
    inputs = [(submission, "/workspace", False), *(
        (submission / item, f"/workspace/{item}", True)
        for item in ("tests", "task.yaml", "problem.md")
    )]
    with container(image, "/workspace", inputs, limits=_ISOLATED) as name:
        agent = run_agent(name, prompt, "/workspace", output, model,
                          timeout=60 * spec["time_budget_minutes"],
                          extra_instructions="The task allows changes to " + ", ".join(allowed) + ".")

    _transfer_submission(submission, verification, allowed)
    grader = [(verification, "/workspace", False),
              (task / "tests", "/workspace/tests", True),
              (task / "task.yaml", f"/native/{task_id}/task.yaml", True)]
    with container(image, "/workspace", grader, limits=_ISOLATED) as name:
        evaluated = command("docker", "exec", name, "python", "-c", _EVALUATE, task_id,
                            timeout=600, log=output / "evaluation.log")
    result = json.loads(evaluated.stdout)
    if result["task_id"] != task_id or result["passed"] != (result["return_code"] == 0):
        raise RuntimeError(f"Inconsistent PipelineBench native result: {output / 'evaluation.log'}")
    write_json(output / "native.json", result)
    return {"status": "evaluated", "agent_finished": bool(agent["finished"]),
            "native_result": result, "verifier_exit_code": result["return_code"],
            "upstream_revision": revision}
