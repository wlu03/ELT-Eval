"""Astronomer de-bench workspaces and native scoring in local Docker."""

import ast
import importlib.util
import json
import os
import sys
import tempfile
from functools import cache
from pathlib import Path

from runner import SOURCE, command, container, require, run_agent, write_json

REPO = SOURCE / "astronomer-de-bench"
WORKDIR = "/work"
DOCKERFILE = Path(__file__).with_suffix(".Dockerfile")
NATIVE_ENV = {"DE_BENCH_ROOT": "/upstream", "PYTHONPATH": "/upstream/src"}
RESULT_PREFIX = "ELT_EVAL_NATIVE_SCORE="
SCORE_TIMEOUT = 1600


@cache
def _native_tasks(repo):
    path = require(repo / "src/de_bench/tasks.py")
    spec = importlib.util.spec_from_file_location("elt_eval_astronomer_tasks", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # Native dataclasses resolve their module here.
    spec.loader.exec_module(module)
    return module


@cache
def _ready_tasks(repo):
    return {task.id: task for task in _native_tasks(repo).load_tasks(root=repo)}


def tasks(db):
    return list(_ready_tasks(REPO)) if db == "duckdb" else []


@cache
def _diff_excludes(repo):
    """Keep the git submission boundary aligned with the native trial runner."""
    path = require(repo / "src/de_bench/modal_app.py")
    trial = next((node for node in ast.parse(path.read_text()).body
                  if isinstance(node, ast.FunctionDef) and node.name == "_run_trial"), None)
    if trial:
        for node in trial.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "_add_excludes" for target in node.targets
            ):
                return ast.literal_eval(node.value)
    raise RuntimeError("Astronomer trial no longer declares its expected git pathspecs")


def _runtime_spec(task):
    native = _native_tasks(REPO)
    baked = task.world.generated and task.world.generated.get("baked")
    return {
        "env": task.env,
        "workspace_data": task.workspace_data,
        "baked_sha": native._generated_base_sha(task.world.generated) if baked else None,
        "setup_sql": task.setup_sql,
        "history": task.history,
        "live_env": task.live_env,
        "start_airflow": task.start_airflow,
    }


@cache
def _build_runtime(target, baked_sha):
    if target not in ("default", "copperline"):
        raise ValueError(f"Unsupported Astronomer runtime image: {target}")
    revision = command("git", "-C", REPO, "rev-parse", "--short=12", "HEAD").stdout.strip()
    image = f"elt-eval-astronomer-{target}:{revision}"
    args = ["--build-arg", f"BAKE_SHA={baked_sha}"] if baked_sha else []
    command("docker", "build", "--target", target, "-t", image,
            "-f", DOCKERFILE, *args, REPO, timeout=3600)
    return image


def _write_inputs(task, spec, inputs):
    native = _native_tasks(REPO)
    inputs.mkdir()
    (inputs / "workspace_tar").write_bytes(native.workspace_tar(task))
    if not spec["baked_sha"] and (generated := native.generated_tar(task)):
        (inputs / "generated_tar").write_bytes(generated)
    write_json(inputs / "spec.json", spec)


PREPARE_WORKSPACE = r"""
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

from de_bench.modal_app import _prepare_workspace_extras, prepare_live_env
from de_bench.scoring import build_score_env, write_history

inputs = Path('/inputs')
spec = json.loads((inputs / 'spec.json').read_text())
generator = inputs / 'generated_tar'
if generator.is_file():
    spec['generated_tar'] = generator.read_bytes()

workdir = '/work'
os.chdir(workdir)
with tarfile.open(inputs / 'workspace_tar', mode='r:gz') as tar:
    tar.extractall(workdir, filter='data')
_prepare_workspace_extras(workdir, spec)

def git(*args):
    return subprocess.run(['git', *args], check=True, capture_output=True, text=True).stdout

git('init', '-q')
git('add', '-A', *spec['diff_excludes'])
git('-c', 'user.email=elt-eval@localhost', '-c', 'user.name=ELT-Eval', 'commit', '-qm', 'initial import')
baseline = git('rev-parse', 'HEAD').strip()
env = build_score_env(workdir, spec['env'])
env.pop('AIRFLOW_VAR_WAREHOUSE_PATH', None)
env.pop('HOME', None)
live = None
if spec['live_env']:
    live = prepare_live_env(workdir, spec['start_airflow'])
    if live['env']:
        env.update(live['env'])
if spec['history']:
    env['AIRFLOW_HOME'] = '/tmp/de-bench-af-home'
    write_history(dict(os.environ) | env, workdir, spec['history'], migrate=True)

runtime = Path('/runtime')
mounts = {}
for variable, name in [('VIRTUAL_ENV', 'live-env'), ('AIRFLOW_HOME', 'airflow')]:
    if env.get(variable) and Path(env[variable]).is_dir():
        shutil.copytree(env[variable], runtime / name, symlinks=True)
        mounts[name] = env[variable]
(runtime / 'state.json').write_text(json.dumps({
    'env': env, 'baseline': baseline, 'mounts': mounts, 'live_env': live,
}))
"""


CAPTURE_PATCH = r"""
import json
import subprocess
from pathlib import Path

state = json.loads(Path('/runtime/state.json').read_text())
excludes = json.loads(Path('/inputs/spec.json').read_text())['diff_excludes']

def git(*args, check=True):
    return subprocess.run(['git', *args], check=check, capture_output=True)

for _ in git('stash', 'list').stdout.splitlines():
    applied = git('stash', 'apply', '-q', check=False)
    if applied.returncode:
        conflicted = git('diff', '--name-only', '--diff-filter=U', '-z').stdout
        for path in filter(None, conflicted.split(b'\0')):
            git('checkout', '--ours', '--', path)
    git('stash', 'drop', '-q')

git('add', '-A', *excludes)
patch = git('diff', '--cached', '--binary', state['baseline']).stdout
Path('/tmp/changes.patch').write_bytes(patch)
"""


SCORE_WORKSPACE = r"""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from de_bench.modal_app import _score_trial

judge_env = json.load(sys.stdin)
if judge_env:
    from de_bench import judge

    judge.JUDGE_MODEL = judge_env.pop('DE_BENCH_JUDGE_MODEL', judge.JUDGE_MODEL)
    judge.CONFIRM_MODEL = judge_env.pop('DE_BENCH_JUDGE_CONFIRM_MODEL', judge.CONFIRM_MODEL)
    native_post = judge._post

    def post(body, timeout=120):
        # Supply the native judge's credentials only during its API call.
        # Scored DAG and pytest subprocesses inherit a credential-free env.
        with patch.dict(os.environ, judge_env):
            return native_post(body, timeout)

    judge._post = post

inputs = Path('/inputs')
spec = json.loads((inputs / 'spec.json').read_text())
for name in ('workspace_tar', 'generated_tar', 'verifier_tar', 'oracle_tar', 'patch'):
    path = inputs / name
    if path.is_file():
        spec[name] = path.read_bytes()
print('ELT_EVAL_NATIVE_SCORE=' + json.dumps(_score_trial(spec)))
"""


def _judge_env(task):
    if not any(check.get("judge_facts") for check in task.checks):
        return {}
    required = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY")
    if not all(os.getenv(key) for key in required):
        raise RuntimeError("Astronomer judge checks need ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY")
    overrides = ("DE_BENCH_JUDGE_MODEL", "DE_BENCH_JUDGE_CONFIRM_MODEL")
    return {key: os.environ[key] for key in (*required, *overrides) if key in os.environ}


def _container_limits(task, *, network=False):
    resources = ("--cpus", "2", "--memory", "8g" if task.image == "copperline" else "4g")
    return resources if network else (*resources, "--network", "none")


def _grade(task, image, spec, inputs, patch, output, judge_env):
    native = _native_tasks(REPO)
    spec = spec | {"config": "elt-eval", "task_id": task.id, "trial": 0, "checks": task.checks,
                   "do_not_modify": task.do_not_modify, "replay_dags": task.replay_dags}
    _write_inputs(task, spec, inputs)
    (inputs / "patch").write_bytes(patch.read_bytes())
    for key, data in (("oracle_tar", native.oracle_tar(task)),
                      ("verifier_tar", native.verifier_tar(task))):
        if data is not None:
            (inputs / key).write_bytes(data)
    limits = _container_limits(task, network=bool(judge_env) or task.live_env)
    with container(image, "/upstream", [(REPO, "/upstream", True), (inputs, "/inputs", True)],
                   NATIVE_ENV, limits=limits) as name:
        result = command("docker", "exec", "-i", name, "python", "-c", SCORE_WORKSPACE,
                         input=json.dumps(judge_env), log=output / "evaluation.log", timeout=SCORE_TIMEOUT)
    line = next((line for line in reversed(result.stdout.splitlines())
                 if line.startswith(RESULT_PREFIX)), None)
    if line is None:
        raise RuntimeError("Astronomer scorer returned no native result; see evaluation.log")
    payload = json.loads(line.removeprefix(RESULT_PREFIX))
    if payload.get("score_outcome") != "scored" or not isinstance(payload.get("pass"), bool):
        raise RuntimeError(f"Astronomer scorer did not score the patch: {payload.get('score_outcome')}")
    return payload


def _protected_paths(task):
    # Literal paths can be enforced by the shared patch tool. The final native
    # check also applies any wildcard patterns to changes made through the shell.
    paths = (path.removesuffix("/**") for path in task.do_not_modify)
    return tuple(f"{WORKDIR}/{path}" for path in paths if not any(c in path for c in "[*?"))


def run(task_id, output, model, db):
    native = _native_tasks(REPO)
    task = _ready_tasks(REPO).get(task_id)
    if db != "duckdb" or task is None:
        raise ValueError(f"Unknown Astronomer task or backend: {task_id} ({db})")
    judge_env = _judge_env(task)
    spec = _runtime_spec(task) | {"diff_excludes": _diff_excludes(REPO)}
    image = _build_runtime(task.image, spec["baked_sha"])
    native_system = native.system_prompt(task)
    if task.do_not_modify:
        native_system += "\n\nProtected paths:\n" + "\n".join(task.do_not_modify)

    with tempfile.TemporaryDirectory(prefix="elt-eval-de-bench-") as folder:
        root = Path(folder)
        inputs, workspace, runtime = (root / path for path in ("inputs", "work", "runtime"))
        workspace.mkdir()
        runtime.mkdir()
        _write_inputs(task, spec, inputs)
        public_mount = (workspace, WORKDIR, False)
        state_mount = (runtime, "/runtime", False)
        setup_limits = _container_limits(task, network=task.live_env)
        with container(image, "/upstream", [public_mount, state_mount, (REPO, "/upstream", True),
                                             (inputs, "/inputs", True)], NATIVE_ENV,
                       limits=setup_limits) as name:
            command("docker", "exec", name, "python", "-c", PREPARE_WORKSPACE,
                    log=output / "setup.log", timeout=2000)
        state = json.loads((runtime / "state.json").read_text())
        write_json(output / "environment.json", {"image": image, "live_env": state["live_env"]})
        agent_mounts = [public_mount]
        agent_mounts.extend((runtime / path, target, False) for path, target in state["mounts"].items())
        limits = _container_limits(task)
        with container(image, WORKDIR, agent_mounts, state["env"], limits=limits) as name:
            agent = run_agent(name, task.prompt, WORKDIR, output, model,
                              timeout=task.max_wall_seconds, protected=_protected_paths(task),
                              extra_instructions=native_system)

        # Stop every agent process before capturing its patch. This container
        # has the staged git tree and pathspecs, without judge inputs or keys.
        changes = output / "changes.patch"
        with container(image, WORKDIR, [public_mount, (runtime, "/runtime", True),
                                        (inputs, "/inputs", True)], limits=limits) as name:
            command("docker", "exec", name, "python", "-c", CAPTURE_PATCH,
                    log=output / "capture.log", timeout=120)
            command("docker", "cp", f"{name}:/tmp/changes.patch", changes, timeout=120)
        score = _grade(task, image, spec, root / "grading", changes, output, judge_env)
    result = {"status": "evaluated", "agent_finished": agent["finished"], "native_result": score}
    judge_errors = [name for name, check in score["checks"].items() if check.get("judge_error")]
    if judge_errors:
        result.update(status="error", error=f"Astronomer judge failed: {', '.join(judge_errors)}")
    return result
