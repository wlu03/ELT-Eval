"""Stage a matched six-model queue. Only the explicit run command can dispatch."""

import argparse
import csv
import fcntl
import io
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import comparison_queue as q
import elt_suite
import evaluation_queue as eq
import model_queue_config as c

OUT, CTRL, DB = c.OUT, c.CTRL, c.DB
PAUSED = CTRL / "pause"
STORAGE = c.RUNS / ".worker-storage"
PLAN = OUT / "jobs.jsonl"
MANIFEST = OUT / "manifest.json"
KEYS = ["arm", "benchmark", "task", "harness"]


def read(path):
    return json.loads(path.read_text())


def connect(path=DB, mode="rw"):
    con = sqlite3.connect(f"file:{path}?mode={mode}", uri=True, timeout=60)
    con.row_factory = sqlite3.Row
    return con


def versions():
    return {
        "elt_eval": eq.revision(eq.ROOT),
        "gateway": eq.revision(eq.ENV),
        "elt_bench": elt_suite.revisions(allow_probe_patch=True),
    }


def settings():
    config = q.settings()[c.ARM]
    return {c.ARM: {k: v for k, v in config.items() if k not in {"model", "checkpoint", "renderer"}}}


def sources():
    info = {}
    for name, root in c.SOURCES.items():
        manifest = root / "manifest.json"
        spec = read(manifest)
        for arm, config in settings().items():
            expected = dict(config, max_turns=int(name.split("-")[0]))
            if any(spec["settings"][arm].get(k) != v for k, v in expected.items()):
                raise ValueError(f"Source settings mismatch {name} {arm}")
        info[name] = {
            "path": str(root),
            "manifest_sha256": q.sha(manifest),
            "elt_eval": spec["elt_eval"],
        }
    return info


def snapshots():
    result = {}
    for name, root in c.SOURCES.items():
        with closing(connect(root / "jobs.sqlite3", "ro")) as con:
            result[name] = {
                row["key"]: row
                for row in con.execute(
                    "SELECT seq,key,arm,benchmark,task,harness,output,started,ended,state,metrics FROM jobs"
                )
            }
    return result


def match(row, snapshots):
    name = row["source"]
    original = snapshots[name][row["source_key"]]
    if any(row[k] != original[k] for k in KEYS) or row["model_id"] != c.MINI:
        raise ValueError(row["key"])
    target = Path(original["output"]).resolve()
    if (
        not target.is_relative_to(c.SOURCES[name] / "trajectories")
        or target.name != row["task"]
    ):
        raise ValueError(f"Unexpected source output {target}")
    return original, target


def create():
    if DB.exists() or PLAN.exists() or MANIFEST.exists():
        raise FileExistsError("Use sync instead of recreating this queue")
    jobs = c.matrix()
    c.validate_plan(jobs)
    if read(OUT / "validation/checkpoints.json")["available"] != c.model_catalog():
        raise ValueError("Catalog differs from server capability check")
    snap = snapshots()
    for j in jobs:
        if j["source"]:
            match(j, snap)
        if c.location(j).parent.exists():
            raise FileExistsError(j["key"])
    versions_now, src = versions(), sources()
    for d in (CTRL, OUT / "dispatch", OUT / "trajectories"):
        d.mkdir(exist_ok=True)
    eq.write(
        PAUSED,
        "Queue only. New inference has not been released. Mini imports continue.\n",
    )
    eq.write(CTRL / "slots", "16\n")
    eq.write(PLAN, q.serialize(jobs))
    eq.write(
        OUT / "task_selection.json",
        dict(
            q.selections(),
            method="Same 40 user-selected tasks. Reuse Mini. Run five other models once per cell.",
        ),
    )
    eq.write(OUT / "README.md", (eq.ROOT / "model_comparison.md").read_text())
    imports = sum(j["source"] is not None for j in jobs)
    eq.write(
        MANIFEST,
        {
            "experiment": c.EXPERIMENT,
            "created": q.utc(),
            "planned": len(jobs),
            "new_jobs": len(jobs) - imports,
            "source_jobs": imports,
            "seed": c.SEED,
            "limits": c.LIMITS,
            "harnesses": c.HARNESSES,
            "models": c.model_catalog(),
            "settings": settings(),
            "workers": 16,
            "elt_bench_active_limit": elt_suite.MAX_ACTIVE,
            "sources": src,
            "revisions": versions_now,
            "sdk_overlay": {"tinker-cookbook": "0.9.0", "tml-renderers": "0.5.3"},
            "jobs_sha256": q.sha(PLAN),
            "roster_sha256": q.sha(OUT / "task_selection.json"),
        },
    )
    with closing(connect(DB, "rwc")) as db, db:
        db.execute("""CREATE TABLE jobs(
          seq INTEGER PRIMARY KEY, key TEXT UNIQUE, model_id TEXT, max_turns INTEGER,
          arm TEXT, benchmark TEXT, task TEXT, harness TEXT, difficulty TEXT,
          source TEXT, source_key TEXT, source_seq INTEGER, source_output TEXT, source_state TEXT,
          output TEXT UNIQUE, state TEXT, started REAL, ended REAL, metrics TEXT, pid INTEGER, warning TEXT,
          UNIQUE(model_id,max_turns,arm,benchmark,task,harness), UNIQUE(source,source_key),
          CHECK ((model_id='inkling-2-mini')=(source IS NOT NULL)),
          CHECK (source IS NULL OR state NOT IN ('running','queued')))""")
        db.executemany(
            """INSERT INTO jobs(seq,key,model_id,max_turns,arm,benchmark,task,harness,difficulty,source,source_key,output,state)
         VALUES(:seq,:key,:model_id,:max_turns,:arm,:benchmark,:task,:harness,:difficulty,:source,:source_key,:output,:state)""",
            (
                dict(
                    j,
                    seq=i,
                    output=str(c.location(j)),
                    state="awaiting_source" if j["source"] else "queued",
                )
                for i, j in enumerate(jobs, 1)
            ),
        )


def check_import(path, target, *, full=False):
    """Accept legacy links or independent copies of the source attempt."""
    if path.is_symlink():
        if path.resolve() != target:
            raise ValueError(f"Unexpected import link {path}")
        return "link"
    if not path.is_dir() or path.resolve() != path:
        raise ValueError(f"Missing or redirected import {path}")
    for src in target.parent.rglob("*"):
        dst = path.parent / src.relative_to(target.parent)
        if src.is_symlink() or dst.is_symlink():
            raise ValueError(f"Unexpected link in imported attempt {dst}")
        if src.is_dir():
            if not dst.is_dir():
                raise ValueError(f"Missing import directory {dst}")
            continue
        if (
            not src.is_file()
            or not dst.is_file()
            or src.samefile(dst)
            or src.stat().st_size != dst.stat().st_size
        ):
            raise ValueError(f"Invalid imported file {dst}")
        # Hash all files at import. Keep live queue startup checks lightweight.
        verify_content = full or src.name in {"result.json", "manifest.json", "summary.json"}
        if verify_content and q.sha(src) != q.sha(dst):
            raise ValueError(f"Imported data differs from source {dst}")
    return "copy"


def copy_import(path, target):
    """Publish the complete repeat directory, including sibling grading metadata."""
    if path.parent.exists():
        return check_import(path, target, full=True)
    if target.parent.name != path.parent.name or target.name != path.name:
        raise ValueError(f"Unexpected import layout {target}")
    path.parent.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent.parent) as temp:
        staged = Path(temp) / path.parent.name
        shutil.copytree(target.parent, staged, symlinks=True)
        check_import(staged / path.name, target, full=True)
        staged.rename(path.parent)
    return "copy"


def sync(db):
    if sources() != read(MANIFEST)["sources"]:
        raise ValueError("Source manifest changed")
    snap = snapshots()
    with db:
        for row in db.execute(
            "SELECT * FROM jobs WHERE state='awaiting_source'"
        ).fetchall():
            old, target = match(row, snap)
            state = old["state"]
            done = state in q.TERMINAL
            if not done and state not in {"queued", "running"}:
                raise ValueError(state)
            if not done and state == row["source_state"]:
                continue
            issues = []
            if done:
                path = Path(row["output"])
                if target.is_dir():
                    copy_import(path, target)
                else:
                    issues.append("missing_directory")
                metrics = json.loads(old["metrics"] or "{}")
                if metrics.get("settings_verified") is not True:
                    issues.append("settings_unverified")
                if not metrics.get("requests"):
                    issues.append("no_recorded_requests")
                if not (target / "result.json").is_file():
                    issues.append("missing_result")
            db.execute(
                """UPDATE jobs SET state=?,source_seq=?,source_output=?,source_state=?,started=?,ended=?,metrics=?,warning=?
                WHERE seq=? AND state='awaiting_source'""",
                (
                    state if done else "awaiting_source",
                    old["seq"],
                    str(target),
                    state,
                    old["started"],
                    old["ended"],
                    old["metrics"] if done else None,
                    ",".join(issues) or None,
                    row["seq"],
                ),
            )


def write_csv(name, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    eq.write(OUT / name, stream.getvalue())


def reports(db, admission=None):
    with (CTRL / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = db.execute("SELECT * FROM jobs ORDER BY seq").fetchall()
        summary = []
        columns = [
            "seq",
            "key",
            "model_id",
            "max_turns",
            *KEYS,
            "difficulty",
            "state",
            "source",
            "source_seq",
            "source_state",
            "source_output",
            "output",
            "started",
            "ended",
            "warning",
        ]
        details = []
        for row in rows:
            metrics = json.loads(row["metrics"] or "{}")
            details.append(
                {k: row[k] for k in columns}
                | {
                    k: metrics.get(k)
                    for k in (
                        "requests",
                        "input_tokens",
                        "output_tokens",
                        "settings_verified",
                        "cause",
                    )
                }
            )
        for model in c.model_catalog():
            for limit in c.LIMITS:
                counts = Counter(
                    r["state"]
                    for r in rows
                    if r["model_id"] == model and r["max_turns"] == limit
                )
                summary.append(
                    dict(
                        model=model,
                        limit=limit,
                        total=counts.total(),
                        **{
                            s: counts[s]
                            for s in [
                                "queued",
                                "running",
                                "awaiting_source",
                                *sorted(q.TERMINAL),
                            ]
                        },
                    )
                )
        status = {
            "experiment": c.EXPERIMENT,
            "utc": q.utc(),
            "arm": c.ARM,
            "limits": c.LIMITS,
            "planned": len(rows),
            "paused": PAUSED.exists(),
            "cap": int((CTRL / "slots").read_text()),
            "admission": "paused"
            if PAUSED.exists()
            else admission or "see dispatch log",
            "new": Counter(r["state"] for r in rows if not r["source"]),
            "mini": Counter(r["state"] for r in rows if r["source"]),
            "reused": sum(
                r["source"] is not None and r["state"] in q.TERMINAL for r in rows
            ),
            "pending_source": Counter(
                r["source_state"] for r in rows if r["state"] == "awaiting_source"
            ),
            "flagged": sum(bool(r["warning"]) for r in rows),
            "by_model_and_limit": summary,
        }
        write_csv("comparison.csv", summary)
        write_csv("results.csv", details)
        for name in ("live.json", "status.json"):
            eq.write(OUT / name, status)
        return status


def verify(db):
    manifest = read(MANIFEST)
    if manifest["jobs_sha256"] != q.sha(PLAN) or manifest["roster_sha256"] != q.sha(
        OUT / "task_selection.json"
    ):
        raise ValueError("Changed queue or roster")
    jobs = c.matrix()
    c.validate_plan(jobs)
    imports = sum(j["source"] is not None for j in jobs)
    if (
        manifest["settings"] != settings()
        or manifest["limits"] != list(c.LIMITS)
        or manifest["models"] != c.model_catalog()
        or manifest["harnesses"] != list(c.HARNESSES)
        or manifest["planned"] != len(jobs)
        or manifest["source_jobs"] != imports
        or manifest["new_jobs"] != len(jobs) - imports
    ):
        raise ValueError("Experiment 0.3 scope mismatch")
    if (
        q.serialize(jobs) != PLAN.read_text()
        or versions() != manifest["revisions"]
        or sources() != manifest["sources"]
    ):
        raise ValueError("Changed matrix or revisions")
    all_rows = db.execute("SELECT * FROM jobs ORDER BY seq").fetchall()
    snap = snapshots()
    imported = Counter()
    for i, (j, row) in enumerate(zip(jobs, all_rows, strict=True), 1):
        if (
            any(
                j[k] != row[k]
                for k in [
                    "key",
                    "model_id",
                    "max_turns",
                    "source",
                    "source_key",
                    "difficulty",
                    *KEYS,
                ]
            )
            or row["seq"] != i
            or str(c.location(j)) != row["output"]
        ):
            raise ValueError(j["key"])
        if j["source"]:
            old, target = match(row, snap)
            if row["state"] in q.TERMINAL:
                if (old["state"], old["metrics"]) != (row["state"], row["metrics"]):
                    raise ValueError(j["key"])
                if target.is_dir():
                    path = c.location(j)
                    imported[check_import(path, target)] += 1
        elif row["state"] == "queued" and (
            c.location(j).parent.exists() or (OUT / "dispatch" / f"{i:04}.log").exists()
        ):
            raise FileExistsError(j["key"])
    if db.execute("pragma integrity_check").fetchone()[0] != "ok":
        raise ValueError("Queue integrity check failed")
    q.emit(
        "verified",
        combinations=len(jobs),
        source_links=imported["link"],
        source_copies=imported["copy"],
    )
    return dict(enumerate(jobs, 1))


def other_running():
    active = q.previous()
    for path in c.SOURCES.values():
        with closing(connect(path / "jobs.sqlite3", "ro")) as other:
            active.extend(
                other.execute(
                    "SELECT benchmark,task,started FROM jobs WHERE state='running'"
                ).fetchall()
            )
    return active


def setup_log(job):
    # The pinned native worker flushes startup progress to this file before
    # starting the agent. Only read its prefix, even for long trajectories.
    try:
        with (c.location(job) / "stdout.log").open("rb") as stream:
            return stream.read(16384).splitlines()
    except FileNotFoundError:
        return []


def next_job(rows, old, jobs):
    """Allow one Airbyte registration at a time, keeping active solvers parallel."""
    for seq, _, benchmark, _, _, state, _ in rows:
        if state != "running" or benchmark != elt_suite.SUITE:
            continue
        # This native marker follows source AND destination registration.
        # Missing progress limits overlap until the process exits.
        if b"Starting isolated Docker sources" not in setup_log(jobs[seq]):
            rows = [
                row for row in rows
                if row[5] != "queued" or row[2] != elt_suite.SUITE
            ]
            break
    return q.eligible(rows, old)


def registration_failed(job, metrics):
    if job["benchmark"] != elt_suite.SUITE or metrics.get("requests") != 0:
        return False
    return any(
        line.endswith(
            b"AirbyteError: Airbyte POST /api/v1/source_definitions/create_custom failed with HTTP 502"
        )
        for line in setup_log(job)
    )


def retry_phase(db, batch, rows):
    """Hold other claims until the specified attempts have real grades."""
    pending = [r for r in rows if r["seq"] in batch]
    if pending:
        return pending, "retrying"
    for seq in batch:
        row = db.execute("SELECT state,metrics FROM jobs WHERE seq=?", (seq,)).fetchone()
        stats = json.loads(row["metrics"] or "{}")
        if (row["state"] not in ("correct", "incorrect")
                or not stats.get("requests") or stats.get("settings_verified") is not True):
            return [], "review"
    return rows, "release"


def run(db, *, handoff=None):
    from tinker_backend import _environment

    if PAUSED.exists():
        raise RuntimeError("Staged only. No provider usage released.")
    jobs = verify(db)
    priority = CTRL / "retry-first.json"
    batch = read(priority) if priority.exists() else {}
    if priority.exists():
        if not isinstance(batch, dict) or not batch:
            raise ValueError("Expected a nonempty map of sequence numbers to task keys")
        batch = {int(seq): key for seq, key in batch.items()}
        for seq, key in batch.items():
            if jobs[seq]["key"] != key or jobs[seq]["source"] is not None:
                raise ValueError("Invalid retry selection")
        q.emit("retry_first", sequences=list(batch))
    if handoff is not None:
        handoff.check(db)
    elif db.execute("SELECT count(*) FROM jobs WHERE state='running'").fetchone()[0]:
        raise RuntimeError(
            "Inspect previous active claims before resuming. No automatic retry."
        )
    _environment(eq.ENV)
    if (
        q.prepare_storage(c.RUNS) != STORAGE
        or Path(os.environ["TMPDIR"]) != STORAGE
    ):
        raise RuntimeError("Unexpected worker storage")
    subprocess.run(
        ["docker", "image", "inspect", q.CLEANER, eq.CONFIG["ade_image"]],
        check=True,
        stdout=subprocess.DEVNULL,
        timeout=30,
    )
    live = {}
    updated = 0
    failures = 0
    while True:
        for seq, p in list(live.items()):
            if (code := p.poll()) is None:
                continue
            state, metrics = q.finalize(jobs[seq], code)
            if state == "error" and registration_failed(jobs[seq], metrics):
                metrics["cause"] = "airbyte_source_registration_http_502"
            q.complete(db, seq, state, metrics)
            del live[seq]
            failures = 0 if metrics.get("requests") else failures + 1
            if failures >= 3 or metrics.get("settings_verified") is False:
                eq.write(PAUSED, "Review startup or sampler verification failures.\n")
            updated = 0
        if handoff is not None and handoff.sync(db):
            updated = 0
        rows = db.execute("""SELECT seq,arm,benchmark,task,harness,state,started FROM jobs
                WHERE source IS NULL AND state IN ('running','queued') ORDER BY seq""").fetchall()
        if batch:
            rows, phase = retry_phase(db, batch, rows)
            if phase == "review":
                if not PAUSED.exists():
                    eq.write(PAUSED, "Review retry results before resuming.\n")
            elif phase == "release":
                priority.rename(CTRL / f"retry-complete-{time.time_ns()}.json")
                q.emit("retries_graded", sequences=list(batch), remaining=len(rows))
                batch = {}
        active = sum(row["state"] == "running" for row in rows)
        if not live and not active and (not rows or PAUSED.exists()):
            reports(db, "done")
            return
        old = other_running()
        now = time.time()
        warm = sum(
            now - row["started"] < 60 for row in rows if row["state"] == "running"
        ) + sum(now - s < 60 for _, _, s in old)
        limit = min(16, max(0, int((CTRL / "slots").read_text())))
        reason = q.gate(q.health(), len(old) + active, warm, limit)
        seq = next_job(rows, old, jobs)
        if PAUSED.exists():
            reason = "paused"
        elif not seq:
            reason = "draining" if len(rows) == active else "busy"
        if not reason:
            live[seq] = q.start(db, seq, jobs[seq], STORAGE)
            updated = 0
        if now - updated >= 60:
            reports(db, reason or "launching")
            updated = now
        time.sleep(2 if reason else 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("create", "watch", "sync", "verify", "run"))
    mode = parser.parse_args().mode
    if not eq.PILOT1 or not __debug__:
        raise RuntimeError(
            "Use model_service.sh with the original Pilot 1 infrastructure and assertions enabled"
        )
    CTRL.mkdir(parents=True, exist_ok=True)
    with (CTRL / (mode + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == "create":
            create()
        with closing(connect()) as db:
            if mode == "run":
                return run(db)
            if mode == "verify":
                verify(db)
                return
            last = None
            while True:
                with (CTRL / "source.lock").open("a") as source_lock:
                    fcntl.flock(source_lock, fcntl.LOCK_EX)
                    sync(db)
                    if mode == "create":
                        verify(db)
                    info = reports(db)
                if last != info["mini"]:
                    q.emit(
                        "imports",
                        **{
                            k: info[k]
                            for k in (
                                "new",
                                "mini",
                                "reused",
                                "pending_source",
                                "flagged",
                            )
                        },
                    )
                    last = info["mini"]
                if mode != "watch" or not info["pending_source"]:
                    break
                time.sleep(90)


if __name__ == "__main__":
    main()
