"""Durable, opt-in dispatch of all three requested native benchmark suites."""

import argparse
import collections
import hashlib
import json
import os
import random
import sqlite3
import subprocess
import sys
import time
import uuid

import yaml

import repair_policy

from worker_storage import CLEANER, prepare_storage

from adapter import ade_bench as ade
from adapter import data_eng_bench as de
from adapter import spider2_dbt as spider
from runner import AGENTS, ROOT

PILOT1 = os.environ.get("ELT_QUEUE_PROFILE") == "pilot1"
DIR = (ROOT / "runs" / ("pilot1-duckdb" if PILOT1 else "summarization-on")).resolve()
ENV = ROOT.parent / "ELT-Environment"
HARNESSES = (
    "spider",
    "swe",
    "openhands",
    "codex",
    "claude",
    "pi",
    "mini-swe",
    "opencode",
    "codex-cli",
    "deep-agents",
    "minimax-code",
)
SUITES = {
    "ade-bench": (ade, "duckdb", 60),
    "data-eng-bench": (de, "duckdb", 103),
    "spider2-dbt": (spider, "duckdb", 68),
}
CONFIG = dict(
    model="inkling-mini",
    checkpoint="thinkingmachines/Inkling-2-Mini:peft:65536:free",
    renderer="tml_v0",
    context_length=65536,
    max_tokens=10240,
    max_turns=100,
    seed=42,
    repeats=1,
    summarization="on",
    policy="Incremental model summaries at the shared Tinker bridge before overflow. Preserve the task, tools and recent turns. Record summary usage separately.",
    grading="native",
    agent_finish="benchmark adapter defaults",
    agent_temperature=0.0,
    summary_temperature=0.0,
    summary_max_tokens=2048,
    summary_threshold=47001,
)


if PILOT1:
    CONFIG.update(
        profile="pilot1", summarization="off", agent_temperature=1.0,
        agent_timeout_s=7200, input_budget=55296,
        policy="No summaries. Preserve native pruning and shared tool-output truncation.",
        agent_finish="native (no explicit-finish intervention)", agent_feedback=False,
        summary_temperature=None, summary_threshold=None, summary_max_tokens=None,
        ade_image="ade-bench__analytics_engineering004__client@sha256:de40ff347ac243ea8029f821a50069a4f5f4b47c262b09016938e522596beee2",
        repairs=repair_policy.VERSION,
        ade_min_test_seconds=repair_policy.ADE_MIN_TEST_SECONDS,
        ade_min_setup_seconds=repair_policy.ADE_MIN_SETUP_SECONDS,
        swe_min_startup_seconds=repair_policy.SWE_MIN_STARTUP_SECONDS,
        swe_min_interrupt_seconds=repair_policy.SWE_MIN_INTERRUPT_SECONDS,
        verifier_projects={repair_policy.PRICE_TASK: repair_policy.PRICE_PROJECT},
        format_retry_help=["spider", "minimax-code"],
        spider_actions="native actions with structured arguments and text fallback",
    )


def revision(repo):
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def write(p, value):
    tmp = p.with_name(p.name + "." + uuid.uuid4().hex)
    tmp.write_text(json.dumps(value, indent=2) + "\n" if not isinstance(value, str) else value)
    tmp.replace(p)


def reqs(b, t):
    if b == "ade-bench":
        task = yaml.safe_load((ade.REPO / "tasks" / t / "task.yaml").read_text())
        name = next(
            x["db_name"]
            for x in task["variants"]
            if x["db_type"] == "duckdb" and x["project_type"] == "dbt"
        )
        return [ade.REPO / "shared" / "databases" / "duckdb" / (name + ".duckdb")]
    if b == "data-eng-bench":
        return [
            de.REPO / "tasks" / t / e
            for e in ["task.toml", "instruction.md", "environment/Dockerfile", "tests/test.sh"]
        ]
    project = spider.BENCH / "examples" / t
    cfg = yaml.safe_load((project / "dbt_project.yml").read_text())
    prof = yaml.safe_load((project / "profiles.yml").read_text())[cfg["profile"]]
    target = prof["outputs"][prof["target"]]
    assert target["type"] == "duckdb"
    paths = [project / target["path"]]
    g = spider.BENCH / "evaluation_suite" / "gold"
    rec = next(x for x in spider.records(g / "spider2_eval.jsonl") if x["instance_id"] == t)[
        "evaluation"
    ]
    for x in rec if isinstance(rec, list) else [rec]:
        assert x["func"] == "duckdb_match"
        files = x["parameters"]["gold"]
        paths.extend(g / t / f for f in ([files] if isinstance(files, str) else files))
    return paths


def allow_pending_grades(job):
    """Keep exact run keys and argv. Only known missing Spider assets become optional."""
    if not PILOT1 or job["benchmark"] != "spider2-dbt":
        return job
    optional = spider.deferred_files(job["task"])
    if not optional:
        return job
    optional = {flag: str(path.relative_to(ROOT)) for flag, path in optional.items()}
    required = list(job["required_files"])
    for path in optional.values():
        required.remove(path)
    project = spider.BENCH / "examples" / job["task"]
    required.extend(str((project / name).relative_to(ROOT)) for name in ("dbt_project.yml", "profiles.yml"))
    return dict(job, required_files=required, optional_files=optional)


def matrix(*, max_turns=None):
    if max_turns is None:
        max_turns = CONFIG["max_turns"]
    items = []
    for b, (adapter, db, expected) in SUITES.items():
        tasks = adapter.tasks(db)
        if len(set(tasks)) != len(tasks) or len(tasks) != expected:
            raise RuntimeError("Roster changed for " + b)
        for t in tasks:
            required = [str(x.relative_to(ROOT)) for x in reqs(b, t)]
            for h in HARNESSES:
                key = f"{b}/{db}/{h}/{t}/repeat-01"
                args = [
                    "run.py",
                    "--benchmark",
                    b,
                    "--db",
                    db,
                    "--task",
                    t,
                    "--agent",
                    h,
                    "--model",
                    "inkling-mini",
                    "--max-turns",
                    str(max_turns),
                    "--max-tokens",
                    "10240",
                    "--summarization",
                    CONFIG["summarization"],
                ]
                items.append(
                    dict(
                        key=key,
                        benchmark=b,
                        db=db,
                        harness=h,
                        task=t,
                        repeat=1,
                        summarization=CONFIG["summarization"],
                        argv=args,
                        required_files=required,
                    )
                )
    items = [allow_pending_grades(job) for job in items]
    random.Random(CONFIG["seed"]).shuffle(items)
    assert len({i["key"] for i in items}) == len(items) == 2541
    return items


def open_queue():
    return sqlite3.connect(f"file:{DIR}/jobs.sqlite3?mode=rw", uri=True, timeout=30)


def initialize():
    items = matrix()
    raw = "".join(json.dumps(i, sort_keys=True) + "\n" for i in items)
    if DIR.parent.name == "queue-history" or any(x["db"] != "duckdb" for x in items):
        raise ValueError("Queue must use DuckDB")
    DIR.mkdir(exist_ok=False, parents=True, mode=0o700)
    write(DIR / "jobs.jsonl", raw)
    write(
        DIR / "manifest.json",
        dict(
            settings=CONFIG,
            planned=len(items),
            harnesses=HARNESSES,
            jobs_sha256=hashlib.sha256(raw.encode()).hexdigest(),
            created_at=time.time(),
            source_revisions={b: revision(v[0].REPO) for b, v in SUITES.items()},
            elt_environment=revision(ENV),
            elt_eval=revision(ROOT),
            worker_storage=str(DIR.parent.resolve() / ".worker-storage"),
            agent_sources=revision(ROOT / "source/ELT-Bench"),
        ),
    )
    with sqlite3.connect(DIR / "jobs.sqlite3") as cx:
        cx.execute("""CREATE TABLE jobs(seq integer primary key, key text unique not null, benchmark text, db text,
        harness text, task text, repeat integer check(repeat=1), summarization text check(summarization in ('on','off')),
        state text default 'queued', job text not null, started real, ended real, output text, worker text,
        unique(benchmark,db,harness,task,repeat))""")
        cx.executemany(
            "INSERT INTO jobs(key,benchmark,db,harness,task,repeat,summarization,job) VALUES(?,?,?,?,?,?,?,?)",
            [
                (
                    i["key"],
                    i["benchmark"],
                    i["db"],
                    i["harness"],
                    i["task"],
                    1,
                    CONFIG["summarization"],
                    json.dumps(i, sort_keys=True),
                )
                for i in items
            ],
        )
    status()


def missing(job):
    if not all((ROOT / f).is_file() for f in job["required_files"]):
        return "missing_asset"
    if job["harness"] not in AGENTS:
        return "adapter"
    return "pending_preflight"


def status():
    with open_queue() as cx:
        recs = cx.execute("select job,state from jobs order by seq").fetchall()
    counts = collections.Counter()
    pre = collections.Counter()
    rows = {}
    data = []
    for raw, state in recs:
        job = json.loads(raw)
        counts[state] += 1
        check = missing(job) if state == "queued" else state
        pre[check] += 1
        b = job["benchmark"]
        rows.setdefault(b, collections.Counter())[check] += 1
        if check == "missing_asset":
            data.append(
                dict(
                    key=job["key"],
                    cause=check,
                    missing_files=[f for f in job["required_files"] if not (ROOT / f).is_file()],
                )
            )
    digest = hashlib.sha256("".join(raw + "\n" for raw, _ in recs).encode()).hexdigest()
    assert (
        digest
        == json.loads((DIR / "manifest.json").read_text())["jobs_sha256"]
        == hashlib.sha256((DIR / "jobs.jsonl").read_bytes()).hexdigest()
    )
    out = dict(
        planned=len(recs),
        states=counts,
        updated=time.time(),
        checks=pre,
        suites=rows,
        summarization=CONFIG["summarization"],
        automatic_dispatch=PILOT1,
    )
    if PILOT1:
        from pilot_flags import refresh
        with open_queue() as cx:
            out["flags"] = refresh(DIR, cx, write)
        out["flag_report"] = "flags/flags.csv"
    write(DIR / "status.json", out)
    write(DIR / "requirements.json", data)
    print(out["planned"], dict(counts), dict(pre))


def verify_sources(manifest, *, max_turns=None):
    expected = CONFIG if max_turns is None else dict(CONFIG, max_turns=max_turns)
    if (
        manifest["settings"] != expected
        or manifest["elt_eval"] != revision(ROOT)
        or manifest["elt_environment"] != revision(ENV)
        or manifest["agent_sources"] != revision(ROOT / "source/ELT-Bench")
        or manifest["source_revisions"] != {b: revision(v[0].REPO) for b, v in SUITES.items()}
    ):
        raise RuntimeError("Source revision or experiment settings changed")
    subprocess.run(["git", "-C", ROOT, "diff", "--quiet", "HEAD", "--"], check=True)
    from tinker_backend import tinker_model

    if tinker_model(CONFIG["model"]) != CONFIG["checkpoint"]:
        raise RuntimeError("Checkpoint alias changed")


def claim(cx, manifest):
    """Reserve only eligible queued jobs. Never reclaim an interrupted attempt implicitly."""
    cx.execute("BEGIN IMMEDIATE")
    rows = cx.execute(
        "SELECT seq,key,job,state,db,harness,benchmark,task,repeat,summarization FROM jobs ORDER BY seq"
    ).fetchall()
    digest = hashlib.sha256("".join(row[2] + "\n" for row in rows).encode()).hexdigest()
    if (
        len(rows) != manifest["planned"]
        or digest != manifest["jobs_sha256"]
        or digest != hashlib.sha256((DIR / "jobs.jsonl").read_bytes()).hexdigest()
    ):
        raise RuntimeError("Queue contents disagree with the frozen manifest")
    # Reserve a distinct native task workspace inside the same SQL transaction.
    busy = {(row[6], row[7]) for row in rows if row[3] == "running"}
    for seq, key, raw, state, db, h, b, t, repeat, mode in rows:
        if state != "queued" or (b, t) in busy:
            continue
        job = json.loads(raw)
        if (
            [key, db, h, b, t, repeat, mode]
            != [job[x] for x in ("key", "db", "harness", "benchmark", "task", "repeat", "summarization")]
            or db != "duckdb"
            or mode != CONFIG["summarization"]
            or h not in HARNESSES
            or b not in SUITES
            or repeat != 1
            or job["argv"]
            != [
                "run.py",
                "--benchmark",
                b,
                "--db",
                "duckdb",
                "--task",
                t,
                "--agent",
                h,
                "--model",
                CONFIG["model"],
                "--max-turns",
                str(CONFIG["max_turns"]),
                "--max-tokens",
                str(CONFIG["max_tokens"]),
                "--summarization",
                CONFIG["summarization"],
            ]
        ):
            raise RuntimeError("Invalid job dispatch parameters")
        if missing(job) != "pending_preflight":
            continue
        attempt = ("pilot1-" if PILOT1 else "summary-") + uuid.uuid4().hex
        path = (ROOT / "runs" / b / attempt).resolve()
        if path.exists():
            raise FileExistsError(path)
        cx.execute(
            "UPDATE jobs SET state='running',worker=?,started=?,output=? WHERE seq=? AND state='queued'",
            (attempt, time.time(), str(path), seq),
        )
        return seq, job, attempt, path
    return None


def launch_command(job, attempt, storage):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ELT_PILOT_", "SNOWFLAKE_", "ELT_EVAL_"))
    }
    env.update(
        ELT_ENVIRONMENT_ROOT=str(ENV),
        ELT_EVAL_TINKER_RENDERER=CONFIG["renderer"],
        ELT_EVAL_QUEUE_ATTEMPT=attempt,
        ELT_EVAL_WORKER_STORAGE=str(storage),
        TMPDIR=str(storage),
        ELT_EVAL_SWE_PYTHON=str(ENV / ".state/swe/bin/python"),
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        OPENHANDS_SUPPRESS_BANNER="1",
    )
    if PILOT1:
        env.update(ELT_EVAL_PROFILE="pilot1", ELT_EVAL_ADE_IMAGE=CONFIG["ade_image"],
                   ELT_EVAL_HARNESS=job["harness"], ELT_EVAL_REPAIRS=CONFIG["repairs"])
        if job.get("optional_files"):
            env["ELT_EVAL_UNGRADED_SPIDER"] = job["task"]
    argv = [sys.executable, "-B", *job["argv"]]
    # These SDKs are installed in dedicated environments. Load each only in its own job process.
    if job["harness"] in ("openhands", "claude"):
        name = {"openhands": "openhands-1.66.0", "claude": "workers"}[job["harness"]]
        sdk = str(
            ENV / ".state" / name / "lib" / ("python%d.%d" % sys.version_info[:2]) / "site-packages"
        )
        index = (
            "insert(1,sys.argv.pop(1))" if name.startswith("openhands") else "append(sys.argv.pop(1))"
        )
        setup = (
            "import sys,runpy;sys.path."
            + index
            + ';sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")'
        )
        argv = [sys.executable, "-B", "-c", setup, sdk, *job["argv"]]
    return argv, env


def dispatch_one():
    """Explicit CLI invocation only. Native failures count as evaluated, infrastructure errors are retained."""
    if PILOT1 and (DIR / "control/pause").exists():
        raise RuntimeError("Queue is paused")
    manifest = json.loads((DIR / "manifest.json").read_text())
    verify_sources(manifest)
    from tinker_backend import _environment

    _environment(ENV)  # Check credentials without passing them to the task containers.
    subprocess.run(
        ["docker", "info", "-f", "{{.Driver}}"], check=True, stdout=subprocess.DEVNULL, timeout=15
    )
    storage = prepare_storage(DIR.parent)
    subprocess.run(["docker", "image", "inspect", CLEANER], check=True,
                   stdout=subprocess.DEVNULL, timeout=15)
    with open_queue() as cx:
        claimed = claim(cx, manifest)
    if not claimed:
        print("No eligible unstarted jobs")
        return status()
    seq, job, attempt, path = claimed
    argv, env = launch_command(job, attempt, storage)
    outcome = "error"
    try:
        status()
        logs = DIR / "dispatch"
        logs.mkdir(exist_ok=True)
        with (logs / (attempt + ".log")).open("xb") as log:
            proc = subprocess.run(argv, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        result = json.loads((path / job["task"] / "result.json").read_text())
        if proc.returncode or result["status"] == "error":
            # Separate a terminal agent/grader error from a broken launch.
            if PILOT1 and any(f.stat().st_size for f in (path / job["task"]).rglob("model_usage.jsonl")
                              if "submission" not in f.parts and not f.is_symlink()):
                print(f"Terminal error after inference in {attempt}. See dispatch log.")
                raise SystemExit(3)
            raise RuntimeError("Attempt failed. See " + str(logs / (attempt + ".log")))
        if result["status"] == "ungraded":
            if not job.get("optional_files") or not result.get("asset_flags") or result.get("score") is not None:
                raise RuntimeError("Invalid ungraded outcome")
            outcome = "ungraded"
        else:
            outcome = "completed"
    finally:
        with open_queue() as cx:
            cx.execute(
                "UPDATE jobs SET state=?,ended=? WHERE seq=? AND worker=? AND state='running'",
                (outcome, time.time(), seq, attempt),
            )
        status()


if __name__ == "__main__":
    os.umask(0o077)
    action = argparse.ArgumentParser()
    action.add_argument("operation", choices=["create", "status", "dispatch-one"])
    args = action.parse_args()
    {"create": initialize, "status": status, "dispatch-one": dispatch_one}[args.operation]()
