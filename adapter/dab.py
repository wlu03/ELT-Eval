"""Run DAB's public queries against isolated stores and its native validator."""

import json
import re
import runpy
import secrets
import time
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from uuid import uuid4

import yaml

from runner import SOURCE, command, container, require, run_agent, within, write_json

REPO = SOURCE / "DataAgentBench"
DEFAULT_DB = "native"
IMAGE = "elt-eval-dab:python3.12"
POSTGRES_IMAGE = "postgres:17.7"
MONGO_IMAGE = "mongo:8.2.1"
WORKDIR = "/workspace"
READER = "dab_reader"
ASSET_FIELDS = {"duckdb": "db_path", "sqlite": "db_path",
                "postgres": "sql_file", "mongo": "dump_folder"}
TASK_FILES = ("query.json", "validate.py", "ground_truth.csv")

QUERY_TOOL = """
import argparse
import json
from pathlib import Path

from common_scaffold.tools.ListDBTool import ListDBTool
from common_scaffold.tools.QueryDBTool import QueryDBTool

parser = argparse.ArgumentParser(description="DAB database tools")
subparsers = parser.add_subparsers(dest="tool", required=True)
listing = subparsers.add_parser("list_db")
listing.add_argument("db_name")
query = subparsers.add_parser("query_db")
query.add_argument("db_name")
query.add_argument("query")
args = vars(parser.parse_args())
name = args.pop("tool")
tool = ListDBTool if name == "list_db" else QueryDBTool
result = tool(Path("/workspace/dab_tools.jsonl"), name,
              "/opt/dab/db_config.yaml", check_load=False).exec(args)
print(json.dumps(result))
raise SystemExit(0 if result["success"] else 1)
"""

SYSTEM_INSTRUCTIONS = """Use the native DAB database description and sanctioned data.
List tables or collections with `python /opt/dab/query.py list_db LOGICAL_NAME`.
Run read-only queries with `python /opt/dab/query.py query_db LOGICAL_NAME 'QUERY'`.
SQL databases accept SQL, with double quotes around PostgreSQL mixed-case identifiers.
MongoDB accepts JSON with a collection and optional filter, projection, and limit.
Results are JSON. You can redirect them to workspace files and use Python 3.12
with pandas and pyarrow to combine results across databases.
Save the final plain-text answer to /workspace/answer.txt and finish.
"""


def task_paths():
    found = {}
    for dataset in sorted(require(REPO).glob("query_*")):
        if not dataset.is_dir():
            continue
        name = dataset.name.removeprefix("query_")
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            continue
        if not all((dataset / filename).is_file() for filename in ("db_config.yaml", "db_description.txt")):
            continue
        for query in sorted(dataset.glob("query*")):
            if re.fullmatch(r"query[1-9]\d*", query.name) and all((query / f).is_file() for f in TASK_FILES):
                found[f"{name}@{query.name}"] = query
    return found


def tasks(db):
    return list(task_paths()) if db == DEFAULT_DB else []


def prompt_for(query):
    question = json.loads((query / "query.json").read_text(encoding="utf-8"))
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"Invalid DAB query text: {query}")
    description = (query.parent / "db_description.txt").read_text(encoding="utf-8")
    builders = runpy.run_path(str(require(REPO / "common_scaffold/prompts/prompt_builder.py")))
    return builders["init_messages"](question, description, "gpt-4o")[1]["content"]


def _missing_asset(path):
    return FileNotFoundError(
        f"DAB data is missing or incomplete: {path}. Run bash download.sh from {REPO}."
    )


def data_assets(dataset):
    """Validate the native asset paths and reject unresolved LFS pointers."""
    config = yaml.safe_load((dataset / "db_config.yaml").read_text())
    entries = (REPO / "dataset_manifest.tsv").read_text().splitlines()
    sizes = {}
    for line in entries:
        if line and not line.startswith("#"):
            filename, _, size = line.split("\t")
            sizes[filename] = int(size)

    def check_file(path):
        relative = path.relative_to(REPO.resolve()).as_posix()
        if not path.is_file() or not path.stat().st_size:
            raise _missing_asset(path)
        if relative in sizes and path.stat().st_size != sizes[relative]:
            raise _missing_asset(path)
        with path.open("rb") as stream:
            if stream.read(48).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise _missing_asset(path)

    expected = {REPO.resolve() / item for item in sizes}
    result = []
    for name, settings in config["db_clients"].items():
        kind = settings["db_type"]
        if kind not in ASSET_FIELDS:
            raise ValueError(f"Unsupported DAB database type: {kind}")
        relative = settings[ASSET_FIELDS[kind]]
        path = within(dataset, relative)
        if kind == "mongo":
            database = within(path, settings["db_name"])
            files = set(database.glob("*.bson"))
            files |= {item for item in expected if item.is_relative_to(database)}
            if not files:
                raise _missing_asset(database)
            for member in files:
                check_file(within(database, member.relative_to(database)))
        else:
            check_file(path)
        result.append((name, settings, relative, path))
    if not result:
        raise ValueError(f"No databases configured: {dataset}")
    return result


@cache
def build_image():
    dockerfile = Path(__file__).with_name("dab.Dockerfile")
    command("docker", "build", "-t", IMAGE, "-", input=dockerfile.read_text(), timeout=1200)


@contextmanager
def _network():
    name = f"elt-eval-dab-{uuid4().hex[:12]}"
    command("docker", "network", "create", "--internal", name, timeout=30)
    try:
        yield name
    finally:
        command("docker", "network", "rm", name, check=False, timeout=30)


@contextmanager
def _server(image, network, alias, env, assets):
    name = f"{network}-{alias}"
    args = ["docker", "run", "-d", "--name", name, "--network", network, "--network-alias", alias]
    for key, value in env.items():
        args += ["--env", f"{key}={value}"]
    for index, asset in enumerate(assets):
        args += ["--mount", f"type=bind,source={asset[3]},target=/input/{index},readonly"]
    try:
        command(*args, image, timeout=180)
        yield name
    finally:
        command("docker", "rm", "-fv", name, check=False, timeout=30)


def _ready(name, args):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if command("docker", "exec", name, *args, check=False, timeout=8).returncode == 0:
            return
        time.sleep(0.5)
    raise RuntimeError(f"{name} did not become ready")


def _postgres(stack, network, assets, output):
    admin = secrets.token_hex(20)
    password = secrets.token_hex(20)
    server = stack.enter_context(_server(POSTGRES_IMAGE, network, "dab-postgres",
                                         {"POSTGRES_PASSWORD": admin}, assets))
    _ready(server, ["pg_isready", "-q", "-h", "127.0.0.1"])
    psql = ("docker", "exec", server, "psql", "-X", "-U", "postgres", "-v", "ON_ERROR_STOP=1")
    for index, (_, settings, _, _) in enumerate(assets):
        database = settings["db_name"]
        command("docker", "exec", server, "createdb", "-U", "postgres",
                "--encoding=UTF8", "--locale=C", "--template=template0", "--", database, timeout=60)
        command(*psql, "-d", database, "-f", f"/input/{index}", timeout=600,
                log=output / f"postgres-load-{index}.log")
    command(*psql, "-d", "postgres", "-c",
            f"CREATE ROLE {READER} LOGIN PASSWORD '{password}';"
            f"GRANT pg_read_all_data TO {READER};"
            f"ALTER ROLE {READER} SET default_transaction_read_only TO on;", timeout=30)
    return {"PG_HOST": "dab-postgres", "PG_USER": READER, "PG_PASSWORD": password}


def _mongo(stack, network, assets, output):
    admin = secrets.token_hex(20)
    password = secrets.token_hex(20)
    server = stack.enter_context(_server(MONGO_IMAGE, network, "dab-mongo", {
        "MONGO_INITDB_ROOT_USERNAME": "dab_admin", "MONGO_INITDB_ROOT_PASSWORD": admin,
    }, assets))
    auth = ["--username", "dab_admin", "--password", admin, "--authenticationDatabase", "admin"]
    _ready(server, ["mongosh", "--quiet", "--host", "dab-mongo", *auth, "--eval", "db.runCommand({ping:1})"])
    roles = []
    for index, (_, settings, _, _) in enumerate(assets):
        database = settings["db_name"]
        command("docker", "exec", server, "mongorestore", *auth, "--stopOnError",
                f"--nsInclude={database}.*", f"/input/{index}", timeout=600,
                log=output / f"mongo-load-{index}.log")
        roles.append({"role": "read", "db": database})
    user = json.dumps({"user": READER, "pwd": password, "roles": roles})
    command("docker", "exec", server, "mongosh", "--quiet", *auth, "--eval",
            f"db.getSiblingDB('admin').createUser({user})", timeout=30)
    return {"MONGO_URI": f"mongodb://{READER}:{password}@dab-mongo:27017/?authSource=admin"}


@contextmanager
def solver(query, output, assets):
    """Expose sanctioned inputs and database utilities, then tear down all services."""
    runtime = output / "runtime"
    runtime.mkdir()
    workspace = output / "submission"
    workspace.mkdir()
    query_tool = runtime / "query.py"
    query_tool.write_text(QUERY_TOOL)
    config = {}
    mounts = [(workspace, WORKDIR, False), (runtime, "/opt/dab", True),
              (require(REPO / "common_scaffold/tools"), "/native/common_scaffold/tools", True),
              (query.parent / "db_config.yaml", "/data/db_config.yaml", True)]
    for name, settings, relative, path in assets:
        kind = settings["db_type"]
        if kind in {"sqlite", "duckdb"}:
            db_path = f"/data/{relative}"
            mounts.append((path, db_path, True))
            config[name] = {"db_type": kind, "db_path": db_path}
        else:
            config[name] = {"db_type": kind, "db_name": settings["db_name"]}
    (runtime / "db_config.yaml").write_text(yaml.safe_dump({"db_clients": config}, sort_keys=False))

    with ExitStack() as stack:
        backend = {kind: [asset for asset in assets if asset[1]["db_type"] == kind]
                   for kind in ("postgres", "mongo")}
        network = stack.enter_context(_network()) if any(backend.values()) else "none"
        env = {"PYTHONPATH": "/native"}
        if backend["postgres"]:
            env.update(_postgres(stack, network, backend["postgres"], output))
        if backend["mongo"]:
            env.update(_mongo(stack, network, backend["mongo"], output))
        name = stack.enter_context(container(IMAGE, WORKDIR, mounts, env, limits=("--network", network)))
        yield name, workspace


def grade(query, answer, output):
    """Call the upstream validator in a separate offline grading container."""
    validate = require(REPO / "common_scaffold/validate")
    mounts = [(validate, "/grade/common_scaffold/validate", True),
              (query, f"/grade/{query.name}", True)]
    script = """
import json
import sys
from pathlib import Path
from common_scaffold.validate.validate import validate

answer = json.load(sys.stdin)
print(json.dumps(validate(Path(sys.argv[1]), answer, reason='No answer submitted')))
"""
    with container(IMAGE, "/grade", mounts, limits=("--network", "none")) as name:
        result = command("docker", "exec", "-i", name, "python", "-c", script, query.name,
                         input=json.dumps(answer), timeout=120, log=output / "evaluation.log")
    native = json.loads(result.stdout)
    if not isinstance(native.get("is_valid"), bool):
        raise ValueError("DAB validator did not return an is_valid decision")
    write_json(output / "native.json", native)
    return native


def run(task_id, output, model, db):
    selected = task_paths() if db == DEFAULT_DB else {}
    if task_id not in selected:
        raise ValueError(f"Unsupported DAB task/backend: {task_id}/{db}")
    query = selected[task_id]
    output = Path(output)
    assets = data_assets(query.parent)
    prompt = prompt_for(query)
    build_image()
    with solver(query, output, assets) as (name, workspace):
        agent = run_agent(name, prompt, WORKDIR, output, model, extra_instructions=SYSTEM_INSTRUCTIONS)
    answer_file = workspace / "answer.txt"
    if answer_file.is_symlink():
        raise ValueError("DAB answer.txt must be a regular file")
    if answer_file.is_file():
        if answer_file.stat().st_size > 1_048_576:
            raise ValueError("DAB answer.txt exceeds 1 MiB")
        answer = answer_file.read_text(encoding="utf-8")
        source = "answer.txt"
    else:
        answer = agent.get("result", "") if agent.get("finished") and agent.get("agent") != "swe" else ""
        source = "final_message" if answer else "missing"
    native = grade(query, answer, output)
    return {"status": "evaluated", "agent_finished": bool(agent.get("finished")),
            "native_dataset": query.parent.name.removeprefix("query_"), "native_query": query.name,
            "hints": False, "submission_source": source, "native_result": native}
