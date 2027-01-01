"""Prioritize an independent, single-repeat, matched three-protocol evaluation."""

import collections
import csv
import fcntl
import hashlib
import io
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import evaluation_queue as eq
import elt_suite
import trace_storage
from comparison_policy import ADDED, ARMS, NATIVE
from worker_storage import CLEANER, memory_limited, pool_memory, prepare_storage

def study_directory(name, legacy):
    runs = eq.ROOT / "runs"
    selected = runs / name
    if not selected.exists() and (runs / legacy).exists():
        selected = runs / legacy
    return selected.resolve()


OUT = study_directory("experiment-0.2", "experiment-1")
CONTROL = OUT / "control"
FULL = (eq.ROOT / "runs/pilot1-duckdb").resolve()
PAUSE = FULL / "control/pause"
HOLD = CONTROL / "full-queue-hold"
PREVIOUS = study_directory("experiment-0.1", "experiment-0")
MAX_TURNS = 300
DISPATCH = dict(eq.CONFIG, max_turns=MAX_TURNS)
PER_ARM = 440
TOTAL = PER_ARM * len(ARMS)
SUITES = (elt_suite.SUITE, "ade-bench", "data-eng-bench", "spider2-dbt")
SUPERSTORE = ("spider2-dbt", "superstore001")
TERMINAL = {"correct", "incorrect", "error", "ungraded"}
G = 2**30


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def emit(event, **kw):
    kw.setdefault("utc", utc())
    print(json.dumps(dict(event=event, **kw)), flush=True)


def selections():
    lines = (eq.ROOT / "comparison_tasks.txt").read_text().splitlines()
    expected = ["difficulty", "elt-bench", "ade-bench", "spider2-dbt", "data-eng-bench"]
    if not lines or lines[0].split() != expected:
        raise ValueError("Unexpected roster columns")
    rows = [dict(zip(expected, line.split(), strict=True)) for line in lines[1:]]
    if collections.Counter(row["difficulty"] for row in rows) != {
        "easy": 3,
        "medium": 4,
        "hard": 3,
    }:
        raise ValueError("Expected 3 easy, 4 medium and 3 hard tasks per suite")
    annotations = {}
    for row in rows:
        name = row["data-eng-bench"]
        if name.endswith("*"):
            annotations[name] = name[:-1]
            row["data-eng-bench"] = name[:-1]
    if any(len({row[b] for row in rows}) != 10 for b in expected[1:]):
        raise ValueError("Duplicate task ID within a suite")
    return dict(
        tasks={b: [row[b] for row in rows] for b in SUITES},
        reference_only={},
        rows=rows,
        annotations=annotations,
        flags={},
        method="User-selected task IDs and difficulty labels. All four suites are evaluated from scratch.",
        amendment="Superstore is the approved hard Spider task in row 8.",
    )


def matrix():
    selection = selections()
    difficulty = {
        (b, row[b]): row["difficulty"] for row in selection["rows"] for b in SUITES
    }
    bases = [
        dict(job, difficulty=difficulty[(job["benchmark"], job["task"])])
        for job in eq.matrix(max_turns=MAX_TURNS)
        if (job["benchmark"], job["task"]) in difficulty
    ]
    bases.extend(elt_suite.bases(selection, MAX_TURNS))
    if len(bases) != PER_ARM or any(
        eq.missing(j) != "pending_preflight" for j in bases
    ):
        raise ValueError("Check selected tasks and assets")
    rng = random.Random(eq.CONFIG["seed"])
    jobs = []
    # Shuffle matched triples and randomize arm order within each. The scheduler
    # also serializes all uses of one benchmark task for Docker Compose isolation.
    rng.shuffle(bases)
    for base in bases:
        for arm in rng.sample(list(ARMS), 3):
            mode = ARMS[arm]
            jobs.append(
                dict(
                    base,
                    arm=arm,
                    key=arm + "/" + base["key"],
                    argv=base["argv"][:-1] + [mode],
                    summarization=mode,
                    explicit_finish=arm == "pilot2",
                    invalid_reference=False,
                )
            )
    expected = {(b, t, h, a) for b, t in difficulty for h in eq.HARNESSES for a in ARMS}
    actual = {(j["benchmark"], j["task"], j["harness"], j["arm"]) for j in jobs}
    if len(set(j["key"] for j in jobs)) != TOTAL or actual != expected:
        raise ValueError("Expected 1320 unique matched keys")
    return jobs


def attempt(j):
    # run.py creates a new directory for each attempt, even on the same harness.
    return j["task"] + "-repeat-01"


def destination(j):
    if "model_id" in j:
        from model_queue_config import location
        return location(j)
    return (
        OUT
        / "trajectories"
        / j["arm"]
        / j["benchmark"]
        / j["harness"]
        / attempt(j)
        / j["task"]
    )


def serialize(jobs):
    return "".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs)


def hold_matches(manifest):
    return (
        PAUSE.is_file()
        and HOLD.is_file()
        and PAUSE.samefile(HOLD)
        and sha(HOLD) == manifest["hold_sha256"]
    )


def settings():
    common = {
        k: v
        for k, v in DISPATCH.items()
        if k
        not in {
            "summarization",
            "agent_finish",
            "policy",
            "profile",
            "summary_temperature",
            "summary_max_tokens",
            "summary_threshold",
            "agent_feedback",
        }
    }
    return {
        arm: dict(
            common,
            summarization=mode,
            explicit_finish=arm == "pilot2",
            reasoning_only="continue" if arm == "pilot2" else "native",
            native_history_pruning="preserved",
            db="duckdb",
            shared_llm_summarizer=False,
        )
        for arm, mode in ARMS.items()
    }


def initialize():
    if any(
        (OUT / k).exists()
        for k in ("jobs.sqlite3", "jobs.jsonl", "manifest.json", "trajectories")
    ):
        raise RuntimeError("Comparison already exists")
    if (OUT / "requested.txt").read_bytes() != (
        eq.ROOT / "comparison_tasks.txt"
    ).read_bytes():
        raise ValueError("Selection changed")
    jobs = matrix()
    inputs = eq.reqs(*SUPERSTORE)
    if len(inputs) != 2 or sha(inputs[0]) == sha(inputs[1]):
        raise RuntimeError("Recheck Superstore reference")
    manifest = dict(
        created=utc(),
        planned=len(jobs),
        difficulty_per_suite={"easy": 3, "medium": 4, "hard": 3},
        roster_sha256=sha(eq.ROOT / "comparison_tasks.txt"),
        reference_only=[],
        output_directory=str(OUT),
        elt_bench_sources=elt_suite.revisions(),
        elt_bench_active_limit=elt_suite.MAX_ACTIVE,
        elt_bench_pilot2_added=sorted(ADDED - {"codex"}),
        elt_bench_pilot2_native=dict(NATIVE, codex="submit"),
        predecessor=str(PREVIOUS),
        trace_storage="Incremental JSONL. After exit, files >=1 MiB in pilot_trace use SHA-256 checked zstd.",
        airbyte_registration_timeout_s=420,
        repeats=1,
        workers=16,
        seed=42,
        harnesses=eq.HARNESSES,
        settings=settings(),
        base_dispatch_settings=DISPATCH,
        source_revisions={b: eq.revision(v[0].REPO) for b, v in eq.SUITES.items()},
        elt_environment=eq.revision(eq.ENV),
        elt_eval=eq.revision(eq.ROOT),
        agent_sources=eq.revision(eq.ROOT / "source/ELT-Bench"),
        pilot2_added=sorted(ADDED),
        pilot2_native=NATIVE,
        hold_sha256=sha(HOLD),
        superstore_sha256=[sha(f) for f in inputs],
        deferred_reference_runs=0,
        order="Seeded matched triples, first free distinct benchmark/task with verified client",
        previous_queue=str(FULL),
        previous_admission="active before comparison hold",
    )
    if not HOLD.is_file() or HOLD.samefile(PREVIOUS / "control/full-queue-hold"):
        raise RuntimeError("Expected an independent priority hold")
    eq.verify_sources(dict(manifest, settings=DISPATCH), max_turns=MAX_TURNS)
    eq.write(OUT / "jobs.jsonl", serialize(jobs))
    manifest["jobs_sha256"] = sha(OUT / "jobs.jsonl")
    eq.write(OUT / "manifest.json", manifest)
    eq.write(OUT / "task_selection.json", selections())
    eq.write(CONTROL / "slots", "16\n")
    (OUT / "dispatch").mkdir()
    with sqlite3.connect(OUT / "jobs.sqlite3") as db:
        db.execute("""CREATE TABLE jobs(seq INTEGER PRIMARY KEY, key TEXT UNIQUE,
            arm TEXT, benchmark TEXT, task TEXT, harness TEXT, state TEXT DEFAULT 'queued',
            started REAL, ended REAL, output TEXT UNIQUE, metrics TEXT, pid INTEGER,
            UNIQUE(arm,benchmark,task,harness))""")
        db.executemany(
            "INSERT INTO jobs(key,arm,benchmark,task,harness,output) VALUES(?,?,?,?,?,?)",
            [
                (
                    j["key"],
                    j["arm"],
                    j["benchmark"],
                    j["task"],
                    j["harness"],
                    str(destination(j)),
                )
                for j in jobs
            ],
        )
        db.commit()
        reports(db)
    initial = dict(
        utc=utc(),
        planned=len(jobs),
        states=counts(["queued"] * len(jobs)),
        terminal=0,
        by_arm={a: counts(["queued"] * PER_ARM) for a in ARMS},
        running=[],
        previous_running=len(previous()),
        validated_pairs=len(validated_clients()),
        active_client_checks=0,
        cap=16,
        admission="waiting_for_experiment_0",
    )
    for name in ("live.json", "status.json"):
        eq.write(OUT / name, initial)
    emit("created", planned=TOTAL, deferred=0)


def verify(db, manifest):
    eq.verify_sources(
        dict(manifest, settings=manifest["base_dispatch_settings"]), max_turns=MAX_TURNS
    )
    jobs = matrix()
    if (
        manifest["settings"] != settings()
        or manifest["planned"] != TOTAL
        or manifest["workers"] != 16
        or manifest["elt_bench_sources"] != elt_suite.revisions()
        or manifest["roster_sha256"] != sha(eq.ROOT / "comparison_tasks.txt")
        or manifest["roster_sha256"] != sha(OUT / "requested.txt")
        or selections() != json.loads((OUT / "task_selection.json").read_text())
        or sha(OUT / "jobs.jsonl") != manifest["jobs_sha256"]
        or serialize(jobs) != (OUT / "jobs.jsonl").read_text()
    ):
        raise RuntimeError("Manifest or job list changed")
    expected = [
        (
            i,
            j["key"],
            j["arm"],
            j["benchmark"],
            j["task"],
            j["harness"],
            str(destination(j)),
        )
        for i, j in enumerate(jobs, 1)
    ]
    if (
        db.execute(
            "SELECT seq,key,arm,benchmark,task,harness,output FROM jobs ORDER BY seq"
        ).fetchall()
        != expected
    ):
        raise RuntimeError("Queue contents disagree with manifest")
    return dict(enumerate(jobs, 1))


def grade(j, record):
    if record["status"] == "error":
        return "error"
    if record["status"] == "ungraded" and record.get("asset_flags"):
        return "ungraded"
    if record["status"] != "evaluated" or j["invalid_reference"]:
        raise ValueError("Unexpected grade")
    if j["benchmark"] == "ade-bench":
        (trial,) = record["native_result"]["results"]
        value = trial["is_resolved"]
    elif j["benchmark"] == "spider2-dbt":
        value = record["native_result"]["score"]
    else:
        value = float(record["native_reward"])
    if value not in (0, 1):
        raise ValueError("Unknown score")
    return "correct" if value else "incorrect"


def archive(folder):
    """Publish a lossless submission and verify it against the private staging tree."""
    if folder.is_symlink() or not folder.is_dir() or folder.name != "submission":
        raise ValueError("Unexpected submission path")
    target = folder.with_suffix(".tar.zst")
    staging = target.with_suffix(".zst.part")
    if target.exists() or staging.exists():
        raise FileExistsError(target)
    for operation, path in [("--create", staging), ("--compare", staging)]:
        subprocess.run(
            ["tar", "--zstd", operation, "-f", path.name, "--", "submission"],
            check=True,
            cwd=folder.parent,
            timeout=1200,
        )
    subprocess.run(["zstd", "-qt", str(staging)], check=True, timeout=600)
    staging.rename(target)
    digest = sha(target)
    eq.write(target.with_suffix(".zst.sha256"), f"{digest}  {target.name}\n")
    # Only this brand-new run's staging copy, after byte comparison and checksum.
    shutil.rmtree(folder)
    return target.stat().st_size


def finalize(j, code):
    root = destination(j)
    stats = dict(
        returncode=code,
        requests=0,
        input_tokens=0,
        output_tokens=0,
        planning_turns=0,
        summary_markers=0,
        reference_flag=j["invalid_reference"],
    )
    state = "error"
    try:
        record = json.loads((root / "result.json").read_text())
        if (record["benchmark"], record["task_id"], record["db"]) != (
            j["benchmark"],
            j["task"],
            "duckdb",
        ):
            raise ValueError("Result mismatch")
        state = grade(j, record)
        if state == "error":
            stats["cause"] = str(record.get("harness_errors") or "agent_or_grader")
    except Exception as e:
        stats["cause"] = "missing_or_invalid_result:" + type(e).__name__
    for folder, dirs, files in os.walk(root):
        folder = Path(folder)
        if "submission" in dirs:
            dirs.remove("submission")
            try:
                stats["archive_bytes"] = archive(folder / "submission")
            except Exception as e:
                stats["archive_warning"] = type(e).__name__
                emit("archive_warning", key=j["key"], detail=str(e)[:200])
        usage = (
            "token_usage.jsonl"
            if j["benchmark"] == elt_suite.SUITE
            else "model_usage.jsonl"
        )
        for filename in (
            usage,
            "trajectory.jsonl",
            "context_events.jsonl",
        ):
            if filename not in files or (
                filename != "model_usage.jsonl" and folder.name != "pilot_trace"
            ):
                continue
            with (folder / filename).open() as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        stats["partial_trace"] = True
                        continue
                    if filename == usage:
                        stats["requests"] += 1
                        for k in ("input_tokens", "output_tokens"):
                            stats[k] += row.get(k, 0)
                    elif filename == "trajectory.jsonl":
                        stats["planning_turns"] += int(
                            row.get("stage") == "planning_turn"
                        )
                        if row.get("stage") == "explicit_submission":
                            stats["finish_action"] = row["action"]
                        if row.get("status"):
                            stats["trace_status"] = row["status"]
                    else:
                        stats["summary_markers"] += int(
                            row.get("kind") == "summarization"
                        )
        if "finish_action.json" in files:
            stats["finish_action"] = json.loads(
                (folder / "finish_action.json").read_text()
            )["action"]
        if "sampler_settings.json" in files:
            cfg = json.loads((folder / "sampler_settings.json").read_text())
            stats["settings_verified"] = all(
                cfg.get(k) == v
                for k, v in dict(
                    comparison_arm=j["arm"],
                    harness=j["harness"],
                    summarization=j["summarization"],
                    explicit_finish=j["explicit_finish"],
                    max_turns=j.get("max_turns", MAX_TURNS),
                    input_budget=55296,
                    max_tokens=10240,
                    temperature=1.0,
                    renderer=j.get("renderer", "tml_v0"),
                    model=j.get("checkpoint", eq.CONFIG["checkpoint"]),
                ).items()
            )
        if folder.name == "pilot_trace" and not folder.is_symlink():
            for stream in folder.glob("*.jsonl"):
                try:
                    saved = trace_storage.seal(stream)
                    if saved:
                        stats["trace_bytes_saved"] = (
                            stats.get("trace_bytes_saved", 0) + saved
                        )
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    stats["trace_storage_warning"] = type(exc).__name__
    if stats["requests"] > j.get("max_turns", MAX_TURNS):
        stats["settings_verified"] = False
    return state, stats


def health():
    cgroup = Path("/sys/fs/cgroup") / os.environ["ELT_WORKER_SLICE"]
    if (cgroup / "memory.max").read_text().strip() != str(96 * G):
        raise RuntimeError("Changed cgroup, recheck worker limits")
    host = next(
        l.split()[1]
        for l in Path("/proc/meminfo").read_text().splitlines()
        if l.startswith("MemAvailable:")
    )
    io60 = float(
        Path("/proc/pressure/io").read_text().splitlines()[1].split()[2].split("=")[1]
    )
    return dict(
        available_gib=round(int(host) / 2**20, 2),
        io_full_60=io60,
        **pool_memory(cgroup),
        root_gib=round(shutil.disk_usage("/").free / G, 2),
        data_gib=round(shutil.disk_usage(OUT).free / G, 2),
    )


def gate(resource, active, warm, limit):
    if active >= limit:
        return "at_capacity"
    if resource["root_gib"] < 6 + (warm + 1) * 0.25 + max(0, active - warm) * 0.046875:
        return "root_disk"
    if resource["data_gib"] < max(35, 10 + active * 3):
        return "data_disk"
    if memory_limited(resource):
        return "memory"
    if resource["io_full_60"] >= 30 or (warm >= 3 and resource["io_full_60"] >= 18):
        return "io_pressure"
    return None


def previous():
    with sqlite3.connect(
        f"file:{FULL}/jobs.sqlite3?mode=ro", uri=True, timeout=20
    ) as db:
        return db.execute(
            "SELECT benchmark,task,started FROM jobs WHERE state='running'"
        ).fetchall()


def validated_clients():
    # Empty-workspace tests are outside the matrix. Each harness/arm must have
    # actually reached a successful exit against its own fixture before admission.
    accepted = set()
    for arm in ARMS:
        for log in (OUT / "validation").glob(arm + "-*.log"):
            for line in log.read_text(errors="replace").splitlines():
                match = re.fullmatch(
                    r"([a-z-]+) requests [1-9][0-9]* finished True .+", line
                )
                if match and match[1] in eq.HARNESSES:
                    accepted.add((arm, match[1]))
    return accepted


def eligible(rows, old, verified=None):
    busy = {(b, t) for b, t, _ in old}
    busy.update((b, t) for _, _, b, t, _, state, _ in rows if state == "running")
    elt_active = sum(b == elt_suite.SUITE for b, _ in busy)
    return next(
        (
            i
            for i, a, b, t, h, state, _ in rows
            if state == "queued"
            and (b, t) not in busy
            and (b != elt_suite.SUITE or elt_active < elt_suite.MAX_ACTIVE)
            and (verified is None or (a, h) in verified)
        ),
        None,
    )


def counts(states):
    count = collections.Counter(states)
    return {
        s: count[s]
        for s in ("queued", "running", "correct", "incorrect", "ungraded", "error")
    }


def csv_file(name, records):
    if not records:
        return
    buf = io.StringIO()
    fields = list(dict.fromkeys(k for r in records for k in r))
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    w.writerows(records)
    eq.write(OUT / name, buf.getvalue())


def reports(db):
    records = []
    levels = {
        (suite, r[suite]): r["difficulty"]
        for r in selections()["rows"]
        for suite in SUITES
    }
    groups = collections.defaultdict(list)
    for seq, key, arm, b, t, h, state, started, ended, path, raw in db.execute(
        "SELECT seq,key,arm,benchmark,task,harness,state,started,ended,output,metrics FROM jobs ORDER BY seq"
    ):
        metrics = json.loads(raw or "{}")
        records.append(
            dict(
                seq=seq,
                key=key,
                arm=arm,
                benchmark=b,
                task=t,
                difficulty=levels.get((b, t)),
                harness=h,
                state=state,
                seconds=round(ended - started, 1) if ended else None,
                output=path,
                **metrics,
            )
        )
        for suite, harness in (("all", "all"), (b, "all"), ("all", h), (b, h)):
            groups[(arm, suite, harness)].append(state)
    csv_file("results.csv", records)
    summary = []
    for (arm, b, h), states in sorted(groups.items()):
        c = counts(states)
        graded = c["correct"] + c["incorrect"]
        summary.append(
            dict(
                arm=arm,
                benchmark=b,
                harness=h,
                planned=len(states),
                **c,
                graded=graded,
                correct_pct_of_graded=round(100 * c["correct"] / graded, 2)
                if graded
                else None,
            )
        )
    csv_file("comparison.csv", summary)
    lines = [
        "# Matched DuckDB comparison",
        "",
        f"Updated {utc()}",
        "",
        "Each protocol has 440 runs with up to 300 model calls. Percentages cover graded tasks only. Errors and deferred scores remain separate.",
        "Each suite has 3 easy, 4 medium and 3 hard tasks. Superstore is a hard Spider2-DBT task. All four suites are evaluated from scratch.",
        "",
        "| Protocol | Suite | Correct | Incorrect | Ungraded | Errors | Running | Queued | Correct / graded (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        if row["harness"] == "all":
            lines.append(
                "| "
                + " | ".join(
                    str(row[k]) if row[k] is not None else "—"
                    for k in (
                        "arm",
                        "benchmark",
                        "correct",
                        "incorrect",
                        "ungraded",
                        "error",
                        "running",
                        "queued",
                        "correct_pct_of_graded",
                    )
                )
                + " |"
            )
    lines += [
        "",
        "[All jobs](results.csv) · [Harness breakdown](comparison.csv) · [Task selection](task_selection.json)",
        "",
        "Original permits native compaction. Its availability varies by harness. Pilot 1 blocks automatic summaries. "
        "Pilot 2 also continues planning-only turns and requires submission. Each condition preserves native pruning.",
        "The same benchmark tasks recur across harnesses. Interpret differences as exploratory paired measurements.",
    ]
    eq.write(OUT / "report.md", "\n".join(lines) + "\n")
    return records


def start(db, seq, j, storage):
    path = destination(j)
    if path.parent.exists() or eq.missing(j) != "pending_preflight":
        raise RuntimeError("Occupied output or changed assets: " + j["key"])
    out = OUT
    if "model_id" in j:
        import model_queue_config as c
        argv, env, cwd = c.launch(j, storage)
        out = c.OUT
    elif j["benchmark"] == elt_suite.SUITE:
        argv, env = elt_suite.launch(j, path)
        cwd = elt_suite.ENV
    else:
        argv, env = eq.launch_command(j, attempt(j), storage)
        env["ELT_COMPARE_ARM"] = j["arm"]
        cwd = eq.ROOT
    with (out / "dispatch" / f"{seq:04}.log").open("xb") as log:
        with db:
            cur = db.execute(
                "UPDATE jobs SET state='running',started=? WHERE seq=? AND state='queued'",
                (time.time(), seq),
            )
            if cur.rowcount != 1:
                raise RuntimeError("Duplicate claim")
        proc = subprocess.Popen(
            argv, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT
        )
    with db:
        db.execute("UPDATE jobs SET pid=? WHERE seq=?", (proc.pid, seq))
    emit("launch", seq=seq, key=j["key"], pid=proc.pid)
    return proc


def complete(db, seq, state, metrics):
    with db:
        if (
            db.execute(
                "UPDATE jobs SET state=?,ended=?,metrics=? WHERE seq=? AND state='running'",
                (state, time.time(), json.dumps(metrics), seq),
            ).rowcount
            != 1
        ):
            raise RuntimeError("Inconsistent completion")
    emit("terminal", seq=seq, state=state, **metrics)


def finish(db, manifest):
    rows = reports(db)
    if len(rows) != TOTAL or any(r["state"] not in TERMINAL for r in rows):
        raise RuntimeError("Incomplete comparison")
    issues = [
        r["seq"] for r in rows if not r["requests"] or not r.get("settings_verified")
    ]
    report = dict(
        ended=utc(),
        planned=TOTAL,
        unique=len(set(r["key"] for r in rows)),
        states=counts(r["state"] for r in rows),
        missing_or_unverified_inference=issues,
        deferred_reference=[r["seq"] for r in rows if r["reference_flag"]],
        archive_warnings=[r["seq"] for r in rows if r.get("archive_warning")],
        trace_storage_warnings=[
            r["seq"] for r in rows if r.get("trace_storage_warning")
        ],
        hold_released=False,
    )
    eq.write(OUT / "completeness_report.json", report)
    if hold_matches(manifest) and not (CONTROL / "pause").exists():
        PAUSE.unlink()
        report["hold_released"] = True
        eq.write(OUT / "completeness_report.json", report)
    emit("finished", **report)


def run():
    from tinker_backend import _environment

    manifest = json.loads((OUT / "manifest.json").read_text())
    db = sqlite3.connect(f"file:{OUT}/jobs.sqlite3?mode=rw", uri=True, timeout=30)
    jobs = verify(db, manifest)
    _environment(eq.ENV)
    storage = prepare_storage(OUT.parent)
    if storage != Path(os.environ["TMPDIR"]):
        raise RuntimeError("Storage mismatch")
    subprocess.run(
        ["docker", "image", "inspect", CLEANER, eq.CONFIG["ade_image"]],
        check=True,
        stdout=subprocess.DEVNULL,
        timeout=30,
    )
    live = {}
    archiving = {}
    pool = ThreadPoolExecutor(max_workers=2)
    # No blind retries after an interrupted controller. Recover produced results if present.
    for seq, pid in db.execute(
        "SELECT seq,pid FROM jobs WHERE state='running'"
    ).fetchall():
        if pid and Path(f"/proc/{pid}").exists():
            raise RuntimeError("Previous dispatch may still be running")
        archiving[seq] = pool.submit(finalize, jobs[seq], None)
    last_log = next_start = failures = 0
    changed = True
    while True:
        for seq, proc in list(live.items()):
            if (code := proc.poll()) is not None:
                archiving[seq] = pool.submit(finalize, jobs[seq], code)
                del live[seq]
        for seq, future in list(archiving.items()):
            if not future.done():
                continue
            state, metrics = future.result()
            complete(db, seq, state, metrics)
            del archiving[seq]
            changed = True
            failures = failures + 1 if not metrics["requests"] else 0
            if failures >= 4 or metrics.get("settings_verified") is False:
                eq.write(
                    CONTROL / "pause",
                    "Review startup or configuration failures before proceeding.\n",
                )
        now = time.time()
        old = previous()
        rows = db.execute(
            "SELECT seq,arm,benchmark,task,harness,state,started FROM jobs ORDER BY seq"
        ).fetchall()
        c = counts(row[5] for row in rows)
        active = [
            dict(
                seq=i,
                arm=a,
                benchmark=b,
                task=t,
                difficulty=jobs[i].get("difficulty"),
                harness=h,
                started=s,
                archiving=i in archiving,
            )
            for i, a, b, t, h, st, s in rows
            if st == "running"
        ]
        warm = sum(now - r["started"] < 60 for r in active) + sum(
            now - s < 60 for _, _, s in old
        )
        resource = health()
        limit = min(16, max(0, int((CONTROL / "slots").read_text())))
        checked = validated_clients()
        nxt = eligible(rows, old, checked)
        slice_dir = Path("/sys/fs/cgroup") / os.environ["ELT_WORKER_SLICE"]
        fixtures = len(list(slice_dir.glob("elt-eval-comparison-1320-check-*.service")))
        reason = gate(resource, len(active) + len(old) + fixtures, warm, limit)
        if (CONTROL / "pause").exists() or not hold_matches(manifest):
            reason = "paused"
        elif not c["queued"]:
            reason = "draining" if active else "done"
        elif nxt is None:
            reason = (
                "workspace_busy"
                if len(checked) == 33
                else "waiting_for_client_validation"
            )
        elif now < next_start and not reason:
            reason = "spacing"
        if not reason:
            live[nxt] = start(db, nxt, jobs[nxt], storage)
            next_start = time.time() + 4
            changed = True
            continue
        status = dict(
            utc=utc(),
            planned=TOTAL,
            states=c,
            terminal=sum(c[k] for k in TERMINAL),
            by_arm={arm: counts(r[5] for r in rows if r[1] == arm) for arm in ARMS},
            running=active,
            previous_running=len(old),
            validated_pairs=len(checked),
            active_client_checks=fixtures,
            cap=limit,
            admission=reason,
            **resource,
        )
        eq.write(OUT / "live.json", status)
        eq.write(OUT / "status.json", status)
        if changed:
            reports(db)
            changed = False
        if now - last_log > 60:
            emit("status", **status)
            last_log = now
        if reason == "done":
            finish(db, manifest)
            return
        time.sleep(2)


if __name__ == "__main__":
    os.umask(0o077)
    if not eq.PILOT1:
        raise SystemExit("Use the pinned pilot1 adapter profile")
    with (CONTROL / "manager-v2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1] == "wait":
            # Use this same module instance for the singleton and live queue.
            sys.modules["comparison_queue"] = sys.modules[__name__]
            from handoff import wait

            wait()
        elif sys.argv[1] == "run":
            from handoff import progress

            if progress() != (990, 990) or len(validated_clients()) != 33:
                raise SystemExit("Use wait for orderly handoff and validation")
            run()
        elif sys.argv[1] == "create":
            initialize()
        else:
            raise SystemExit("Expected create, wait or run")
