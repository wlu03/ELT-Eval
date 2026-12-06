"""CoDA-Bench's released community datasets, prompts, and answer evaluator."""

import fcntl
import importlib.util
import json
import os
import sys
from functools import cache
from pathlib import Path

from runner import SOURCE, command, container, require, run_agent, within, write_json

REPO = SOURCE / "CoDA-Bench"
DEFAULT_DB = "native"
_IMAGE = "elt-eval-coda-bench:python3.12"
_TIMEOUT = 600
_DATASET_REVISION = "c4e4e6a62f937f2a324f7cb3cea28a9b017bd148"
_LIMITS = ("--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
           "--memory", "8g", "--cpus", "2")

_DOCKERFILE = """\
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential \\
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir 'pandas>=2.0' 'numpy>=1.24' scipy scikit-learn matplotlib seaborn plotly
WORKDIR /workspace
"""

_EVALUATE = """\
import json
import sys
from coda_bench.evaluation import evaluate
from coda_bench.io import load_predictions
from coda_bench.schema import Task

job = json.load(sys.stdin)
print(json.dumps(evaluate([Task.model_validate(job['task'])],
                          load_predictions(job['predictions'])).to_dict()))
"""


def _data_dir():
    return Path(os.environ.get("CODA_BENCH_DATA_DIR", REPO / "datasets")).expanduser().resolve()


def _dataset(data_dir):
    installed = data_dir / "coda_bench.json"
    return installed if installed.is_file() else require(REPO / "data/coda_bench.json")


def tasks(db):
    if db != DEFAULT_DB:
        return []
    records = json.loads(_dataset(_data_dir()).read_text(encoding="utf-8"))
    return [str(row["instance_id"]) for row in sorted(records, key=lambda row: row["instance_id"])]


@cache
def _native_runner(repo):
    path = require(repo / "scripts/run_evaluation.py")
    spec = importlib.util.spec_from_file_location("elt_eval_coda_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.EvaluationRunner


def _runtime(log):
    if command("docker", "image", "inspect", _IMAGE, check=False, timeout=30).returncode:
        command("docker", "build", "-t", _IMAGE, "-", input=_DOCKERFILE, timeout=900, log=log)
    return _IMAGE


def _community(data_dir, community):
    directory = within(data_dir, f"communities/{community}/full_community")
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Missing CoDA-Bench community data at {directory}. Run the benchmark's "
            f"scripts/setup_dataset.py --community {community} --data-dir {data_dir}."
        )
    manifest = data_dir / "archives_manifest.json"
    marker = directory.parent / ".archive.sha256"
    checksum = marker.read_text().strip() if marker.is_file() else None
    if checksum and manifest.is_file():
        entries = json.loads(manifest.read_text(encoding="utf-8"))["archives"]
        expected = next((entry["sha256"] for entry in entries if entry["community_id"] == community), None)
        if checksum != expected:
            raise ValueError(f"CoDA-Bench archive for {community} differs from the installed release. "
                             f"Run scripts/setup_dataset.py --community {community} --data-dir {data_dir}.")
    return directory, checksum


def _prepare_community(data_dir, community, output):
    directory = within(data_dir, f"communities/{community}/full_community")
    if not directory.is_dir() and data_dir == (REPO / "datasets").resolve():
        data_dir.mkdir(parents=True, exist_ok=True)
        with (data_dir / ".elt-eval-download.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not directory.is_dir():
                release = data_dir / "installed_release.json"
                revision = (json.loads(release.read_text()).get("revision") if release.is_file()
                            else _DATASET_REVISION)
                if revision and revision != "http-mirror":
                    script = require(REPO / "scripts/setup_dataset.py")
                    command(sys.executable, script, "--revision", revision, "--community", community,
                            "--data-dir", data_dir, log=output / "data-setup.log", timeout=3600)
    return _community(data_dir, community)


def _read_answer(workspace):
    try:
        path = within(workspace, "result.txt")
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
    except (ValueError, UnicodeError, OSError):
        pass
    return ""


def _evaluate(task, answer, output):
    predictions = output / "predictions.jsonl"
    payload = {"instance_id": task["instance_id"], "prediction": answer}
    predictions.write_text(json.dumps(payload) + "\n" if answer else "", encoding="utf-8")
    result = command(
        sys.executable, "-c", _EVALUATE, cwd=REPO, timeout=60,
        input=json.dumps({"task": task, "predictions": str(predictions.resolve())}),
        log=output / "evaluation.log",
    )
    score = json.loads(result.stdout)
    write_json(output / "native.json", score)
    return score


def run(task_id, output, model, db):
    if db != DEFAULT_DB or not task_id.isascii() or not task_id.isdecimal():
        raise ValueError(f"Unsupported CoDA-Bench task/backend: {task_id}/{db}")
    output = Path(output)
    data_dir = _data_dir()
    native = _native_runner(REPO)(model=model, dataset_path=_dataset(data_dir),
                                 data_root=data_dir / "communities", output_dir=output,
                                 workers=1, timeout=_TIMEOUT, start_idx=0, end_idx=None,
                                 instance_ids=[int(task_id)])
    if len(native.tasks) != 1 or str(native.tasks[0]["instance_id"]) != task_id:
        raise ValueError(f"Unknown or duplicate CoDA-Bench instance: {task_id}")
    task = native.tasks[0]
    community = task["release_community"]
    directory, checksum = _prepare_community(data_dir, community, output)
    release = data_dir / "installed_release.json"
    dataset_revision = json.loads(release.read_text(encoding="utf-8")).get("revision") if release.is_file() else None

    workspace = output / "submission"
    workspace.mkdir()
    native.prepare_task(task, workspace)
    prompt = (workspace / "task_description.txt").read_text(encoding="utf-8")
    image = _runtime(output / "build.log")
    with container(image, "/workspace", [(workspace, "/workspace", False), (directory, "/data", True)],
                   limits=_LIMITS) as name:
        agent = run_agent(name, prompt, "/workspace", output, model, timeout=_TIMEOUT)

    answer = _read_answer(workspace)
    return {"status": "evaluated", "agent_finished": bool(agent["finished"]),
            "native_result": _evaluate(task, answer, output), "discovery_accuracy": None,
            "release_community": community, "dataset_revision": dataset_revision,
            "community_archive_sha256": checksum}
