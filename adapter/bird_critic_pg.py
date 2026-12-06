"""BIRD-CRITIC PG530 with its original PostgreSQL setup and single-task grader."""

import json
import os
import re
import runpy
import shutil
import stat
import tempfile
import time
from contextlib import contextmanager
from functools import cache
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from runner import SOURCE, command, container, native_functions, require, run_agent

REPO = SOURCE / "BIRD-CRITIC-1"
DEFAULT_DB = "postgresql"
DOCKERFILE = Path(__file__).with_suffix(".Dockerfile")
DB_HOST = "bird_critic_postgresql"
DB_PASSWORD = "123123"  # Upstream credential for the disposable local server.
WORKDIR = "/workspace"
DATABASE_INIT = "init-databases_postgresql.sh"


def _schema_path():
    return REPO / "baseline/data/post_schema.jsonl"


@cache
def _read_rows(path, _mtime_ns):
    text = path.read_text(encoding="utf-8").lstrip()
    records = (json.loads(text) if text.startswith("[")
               else [json.loads(line) for line in text.splitlines() if line.strip()])
    rows = {}
    for record in records:
        identifier = record["instance_id"]
        if identifier in rows:
            raise ValueError(f"Duplicate BIRD-CRITIC instance {identifier} in {path}")
        rows[identifier] = record
    return rows


def _rows(path):
    return _read_rows(path, path.stat().st_mtime_ns)


def tasks(db):
    if db != DEFAULT_DB:
        return []
    return list(_rows(require(_schema_path())))


def _input_path(key, default):
    path = Path(os.environ.get(key) or default).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Set {key} to the BIRD-CRITIC PG530 bundle. Missing {path}")
    return path


def _asset_dir():
    return REPO.parent / "bird-critic-pg"


def _split_field(record, field):
    split = native_functions(REPO / "evaluation/src/postgresql_utils.py", {"split_field"}, {"re": re})
    return split["split_field"](record, field)


def _public_record(task_id):
    public_path = _input_path("BIRD_CRITIC_PG_DATA", _asset_dir() / "pg530-public.jsonl")
    public = _rows(public_path).get(task_id)
    if not public:
        raise ValueError(f"BIRD-CRITIC public record {task_id} is missing from {public_path}")
    return {
        **public,
        "issue_sql": _split_field(public, "issue_sql"),
        "preprocess_schema": _rows(_schema_path())[task_id]["preprocess_schema"],
    }


def _input_record(task_id):
    gold_path = _input_path("BIRD_CRITIC_PG_GOLD", _asset_dir() / "pg530-gold.jsonl")
    gold = _rows(gold_path).get(task_id)
    tests = gold.get("test_cases") if gold else None
    if not isinstance(tests, list) or not tests or not _split_field(gold, "sol_sql"):
        raise ValueError(f"Official sol_sql and nonempty test_cases required for {task_id} in {gold_path}")
    if any(not isinstance(test, str) or not test.strip() for test in tests):
        raise ValueError(f"Invalid native test case for {task_id} in {gold_path}")
    public = _public_record(task_id)
    if gold.get("db_id", public["db_id"]) != public["db_id"]:
        raise ValueError(f"Public and private BIRD-CRITIC bundles disagree on the database for {task_id}")
    return {
        **public,
        "sol_sql": gold["sol_sql"],
        "test_cases": tests,
        "efficiency": gold.get("efficiency", public.get("efficiency", False)),
    }


def _init_script():
    return require(REPO / "evaluation/env" / DATABASE_INIT)


def _task_dumps(db_name):
    init = _init_script().read_text(encoding="utf-8")
    mappings = dict(re.findall(r'^\s*\["([^"]+_template)"\]="([^"]+)"', init, flags=re.MULTILINE))
    template = f"{db_name}_template"
    if template not in mappings:
        raise ValueError(f"BIRD-CRITIC database {db_name} is absent from the native init script")
    root = Path(os.environ.get("BIRD_CRITIC_PG_DUMPS")
                or REPO / "evaluation/postgre_table_dumps").expanduser().resolve()
    task_dir = root / template
    if db_name == "global_atlas" and all((task_dir / name).is_file() for name in (
        "global_atlas-schema.sql", "global_atlas-inputs.sql",
    )):
        return task_dir
    missing = [f"{table}.sql" for table in mappings[template].split()
               if not (task_dir / f"{table}.sql").is_file()]
    if missing:
        raise FileNotFoundError(f"Set BIRD_CRITIC_PG_DUMPS to the official dump directory. "
                                f"Missing from {task_dir}: {', '.join(missing)}")
    return task_dir


@cache
def _build_image():
    init = _init_script()
    digest = sha256(DOCKERFILE.read_bytes() + init.read_bytes()).hexdigest()[:12]
    image = f"elt-eval-bird-critic-pg:{digest}"
    if command("docker", "image", "inspect", image, check=False, timeout=30).returncode == 0:
        return image
    with tempfile.TemporaryDirectory(prefix="bird-critic-build-") as directory:
        context = Path(directory)
        shutil.copy2(DOCKERFILE, context / "Dockerfile")
        shutil.copy2(init, context / DATABASE_INIT)
        command("docker", "build", "-t", image, context, timeout=900)
    return image


@contextmanager
def _database(image, db_name, dump, log):
    suffix = uuid4().hex[:12]
    name = f"elt-eval-bird-pg-{suffix}"
    network = f"{name}-net"
    command("docker", "network", "create", "--internal", network, timeout=30)
    try:
        mount = f"type=bind,source={dump},target=/docker-entrypoint-initdb.d/postgre_table_dumps/{dump.name},readonly"
        command(
            "docker", "run", "-d", "--name", name, "--network", network, "--network-alias", DB_HOST,
            "--mount", mount, "-e", "POSTGRES_USER=root", "-e", f"POSTGRES_PASSWORD={DB_PASSWORD}",
            "-e", "TZ=Asia/Hong_Kong", image, "-c", "max_connections=300", "-c", "shared_buffers=256MB",
            timeout=120,
        )
        deadline = time.monotonic() + 900
        while True:
            ready = command("docker", "exec", name, "pg_isready", "-h", "127.0.0.1", "-U", "root",
                            "-d", db_name, "-t", "2", check=False, timeout=15)
            if ready.returncode == 0:
                break
            running = command("docker", "inspect", "-f", "{{.State.Running}}", name,
                              check=False, timeout=15)
            if running.stdout.strip() != "true" or time.monotonic() >= deadline:
                raise RuntimeError(f"BIRD-CRITIC PostgreSQL startup failed. See {log}")
            time.sleep(1)
        verified = command(
            "docker", "exec", name, "psql", "-XAt", "-U", "root", "-d", db_name,
            "-c", "select current_setting('server_version_num')", timeout=30,
        ).stdout.strip()
        if verified != "140012":
            raise RuntimeError(f"Expected benchmark PostgreSQL 14.12, found server version {verified}")
        errors = command("docker", "exec", name, "cat", "/tmp/error.log", check=False, timeout=15)
        if re.search(r"\b(?:ERROR|FATAL|PANIC):", errors.stdout):
            raise RuntimeError(f"BIRD-CRITIC upstream dump import failed. See {log}")
        yield network
    finally:
        try:
            command("docker", "logs", name, check=False, log=log, timeout=30)
        finally:
            try:
                command("docker", "rm", "-fv", name, check=False, timeout=30)
            finally:
                command("docker", "network", "rm", network, check=False, timeout=30)


def native_prompt(record):
    namespace = runpy.run_path(str(REPO / "baseline/src/baseline_prompt.py"))
    generate = native_functions(
        REPO / "baseline/src/prompt_generator.py", {"generate_prompt"}, namespace,
    )["generate_prompt"]
    return generate(record, "baseline", "preprocess_schema", DEFAULT_DB)


PREPARE_SQL = """
import json
import sys
from logger import PrintLogger
from postgresql_utils import execute_queries, get_connection_for_phase

database = sys.argv[1]
logger = PrintLogger()
conn = get_connection_for_phase(database, logger)
_, failed, timed_out = execute_queries(json.load(sys.stdin), database, conn, logger, "Preprocess SQL")
if failed or timed_out:
    raise SystemExit("BIRD-CRITIC native preparation failed")
"""


def _solve(image, network, record, workspace, output, model):
    db_name = record["db_id"]
    limits = ("--network", network)
    preprocessing = _split_field(record, "preprocess_sql")
    if preprocessing:
        src = REPO / "evaluation/src"
        with container(image, "/native", [(src, "/native", True)], limits=limits) as prep:
            command("docker", "exec", "-i", prep, "python", "-c", PREPARE_SQL, db_name,
                    input=json.dumps(preprocessing), log=output / "prepare.log", timeout=600)
    env = {"PGHOST": DB_HOST, "PGUSER": "root", "PGPASSWORD": DB_PASSWORD, "PGDATABASE": db_name}
    with container(image, WORKDIR, [(workspace, WORKDIR, False)], env=env, limits=limits) as solver:
        return run_agent(
            solver, native_prompt(record), WORKDIR, output, model, timeout=1800,
            extra_instructions=(
                "Use psql inside the container to inspect the prepared PostgreSQL task database. "
                "Save the complete corrected SQL in /workspace/solution.sql. For multiple SQL units, "
                "put [split] on its own line between them. You may also return each SQL unit "
                "in a separate fenced SQL block in your final answer."
            ),
        )


def _prediction(workspace, agent):
    solution = workspace / "solution.sql"
    if solution.is_symlink() or (solution.exists() and not stat.S_ISREG(solution.stat().st_mode)):
        raise ValueError("BIRD-CRITIC solution.sql must be a regular workspace file")
    if solution.is_file():
        statements = _split_field({"pred_sqls": solution.read_text(encoding="utf-8")}, "pred_sqls")
        if statements:
            return statements
    extract = native_functions(
        REPO / "baseline/src/util.py", {"sql_response_extract"}, {"re": re},
    )["sql_response_extract"]
    return extract(agent.get("result") or "")


def _save_prediction(path, task_id, statements):
    prediction = {"instance_id": task_id, "pred_sqls": statements}
    path.write_text(json.dumps(prediction) + "\n", encoding="utf-8")


def _grade(image, network, record, statements, output):
    src = REPO / "evaluation/src"
    artifacts = output / "evaluation"
    artifacts.mkdir()
    _save_prediction(artifacts / "prediction.jsonl", record["instance_id"], statements)
    with tempfile.TemporaryDirectory(prefix="bird-critic-grade-") as private:
        oracle = Path(private)
        (oracle / "input.jsonl").write_text(
            json.dumps({**record, "pred_sqls": statements}) + "\n", encoding="utf-8",
        )
        mounts = [(src, "/native", True), (oracle, "/inputs", True), (artifacts, "/grading", False)]
        with container(image, "/native", mounts, limits=("--network", network)) as grader:
            command(
                "docker", "exec", grader, "python", "single_instance_eval_postgresql.py",
                "--jsonl_file", "/inputs/input.jsonl", "--output_file", "/grading/native.json",
                "--mode", "pred", "--logging", "true", "--log_file", "/grading/native.log",
                log=output / "evaluation.log", timeout=300,
            )
    native = json.loads(require(artifacts / "native.json").read_text(encoding="utf-8"))
    if native.get("instance_id") != record["instance_id"] or native.get("status") not in {"success", "failed"}:
        raise RuntimeError("BIRD-CRITIC grader returned an invalid verdict")
    if native.get("error_message"):
        raise RuntimeError(f"BIRD-CRITIC grader setup failed: {native['error_message']}")
    return native


def _grade_attempt(image, dump, record, statements, output):
    with _database(image, record["db_id"], dump, output / "grade-postgres.log") as network:
        return _grade(image, network, record, statements, output)


def grade_saved(task_id, prediction_path, output, db):
    if task_id not in tasks(db):
        raise ValueError(f"Unsupported BIRD-CRITIC task/backend: {task_id}/{db}")
    prediction = json.loads(require(prediction_path).read_text(encoding="utf-8"))
    statements = prediction.get("pred_sqls") if isinstance(prediction, dict) else None
    if (not isinstance(statements, list) or any(not isinstance(sql, str) for sql in statements)
            or prediction.get("instance_id") != task_id):
        raise ValueError(f"Prediction file must contain the saved SQL for {task_id}")
    record = _input_record(task_id)
    dump = _task_dumps(record["db_id"])
    native = _grade_attempt(_build_image(), dump, record, statements, output)
    return {"status": "evaluated", "native_result": native,
            "native_reward": int(native["status"] == "success")}


def run(task_id, output, model, db, *, defer_grading=False):
    if task_id not in tasks(db):
        raise ValueError(f"Unsupported BIRD-CRITIC task/backend: {task_id}/{db}")
    record = _public_record(task_id) if defer_grading else _input_record(task_id)
    db_name = record["db_id"]
    dump = _task_dumps(db_name)
    image = _build_image()
    workspace = output / "submission"
    workspace.mkdir()
    with _database(image, db_name, dump, output / "solve-postgres.log") as network:
        agent = _solve(image, network, record, workspace, output, model)
    statements = _prediction(workspace, agent)
    if defer_grading:
        prediction = output / "prediction.jsonl"
        _save_prediction(prediction, task_id, statements)
        return {"status": "awaiting_gold", "agent_finished": agent["finished"],
                "prediction": prediction.name, "native_reward": None}
    native = _grade_attempt(image, dump, record, statements, output)
    return {"status": "evaluated", "agent_finished": agent["finished"], "native_result": native}
