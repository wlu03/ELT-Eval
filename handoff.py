"""Reserve the existing 16 slots after Experiment 0 without stopping its workers."""

import json
import os
import sqlite3
import subprocess
import sys
import time
import uuid

import comparison_queue as q
import elt_suite

SLOTS = q.FULL / "control/slots"
GUARD = q.CONTROL / "handoff-slots"
SAVED = q.CONTROL / "prior-slots"
OLD_HOLD = q.PREVIOUS / "control/full-queue-hold"


def same(a, b):
    try:
        return a.samefile(b)
    except FileNotFoundError:
        return False


def install(source):
    # A hard link identifies settings we own. A manual change takes precedence.
    new = SLOTS.with_name(f".experiment-1-{os.getpid()}-{time.time_ns()}")
    new.hardlink_to(source)
    new.replace(SLOTS)


def reserve():
    if not same(q.PAUSE, OLD_HOLD):
        raise RuntimeError("Predecessor hold changed")
    if same(SLOTS, GUARD) and SLOTS.read_text().strip() == "0":
        return
    if not SAVED.exists():
        SAVED.hardlink_to(SLOTS)
    if not same(SAVED, SLOTS) or SLOTS.read_text().strip() != "16":
        raise RuntimeError("Other queue capacity changed")
    if not GUARD.exists():
        with GUARD.open("x") as f:
            f.write("0\n")
    if GUARD.read_text().strip() != "0":
        raise RuntimeError("Temporary capacity changed")
    install(GUARD)
    q.emit("reserved_next_admission", previous_slots=16)


def progress():
    with sqlite3.connect(
        f"file:{q.PREVIOUS}/jobs.sqlite3?mode=ro", uri=True, timeout=30
    ) as db:
        counts = dict(db.execute("SELECT state,count(*) FROM jobs GROUP BY state"))
    total = sum(counts.values())
    if total != 990:
        raise RuntimeError("Unexpected predecessor size")
    return sum(counts.get(s, 0) for s in q.TERMINAL), total


def publish(reason, done, total):
    snapshot = json.loads((q.OUT / "live.json").read_text())
    snapshot.update(
        utc=q.utc(),
        admission=reason,
        predecessor_completed=done,
        predecessor_planned=total,
        validated_pairs=len(q.validated_clients()),
    )
    for name in ("live.json", "status.json"):
        q.eq.write(q.OUT / name, snapshot)


def acquire(manifest):
    done, total = progress()
    if done < total:
        reserve()
    while done < total:
        if not same(SLOTS, GUARD) or SLOTS.read_text().strip() != "0":
            raise RuntimeError("Reservation changed")
        publish("waiting_for_experiment_0", done, total)
        time.sleep(20)
        done, total = progress()
    # Experiment 0 writes this receipt after it has finished all archiving.
    report = q.PREVIOUS / "completeness_report.json"
    while not report.is_file() or not json.loads(report.read_text())["hold_released"]:
        publish("waiting_for_experiment_0_receipt", done, total)
        time.sleep(5)
    if not q.hold_matches(manifest):
        if not same(SLOTS, GUARD) or SLOTS.read_text().strip() != "0":
            raise RuntimeError("No reserved capacity")
        q.PAUSE.hardlink_to(q.HOLD)
    if same(SLOTS, GUARD) and SLOTS.read_text().strip() == "0":
        install(SAVED)
    if q.previous() or not q.hold_matches(manifest):
        raise RuntimeError("Another queue is active")
    q.emit("handoff", predecessor_completed=done)


def runtime_fixture(manifest):
    """Recheck the full Airbyte and Terraform path on the drained host."""
    if not q.hold_matches(manifest):
        raise RuntimeError("Priority hold changed")
    publish("validating_elt_runtime", 990, 990)
    ns = "e1check" + uuid.uuid4().hex[:10]
    dest = q.OUT / "validation" / ns
    command = [
        "pilot/host.sh",
        "python",
        "-Bu",
        "runtime/elt_bench_evaluation.py",
        "--smoke",
        "--bench",
        str(elt_suite.BENCH),
        "--model",
        "inkling-mini",
        "--max-turns",
        str(q.MAX_TURNS),
        "--task-id",
        "restaurant",
        "--runtime-namespace",
        ns,
        "--parallel-with-generated",
        "--output",
        str(dest),
    ]
    log = dest.with_suffix(".log")
    with log.open("x") as stream:
        subprocess.run(
            command,
            cwd=elt_suite.ENV,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    if "restaurant: smoke passed" not in log.read_text():
        raise RuntimeError("Missing ELT-Bench smoke receipt")
    q.emit("runtime_fixture_passed", log=str(log))


def fixtures(manifest):
    for arm, mode in q.ARMS.items():
        if not q.hold_matches(manifest):
            raise RuntimeError("Priority hold changed")
        pending = [h for h in q.eq.HARNESSES if (arm, h) not in q.validated_clients()]
        if not pending:
            continue
        publish("validating_clients", 990, 990)
        path = q.OUT / "validation" / f"{arm}-{time.time_ns()}.log"
        env = dict(
            os.environ,
            ELT_COMPARE_ARM=arm,
            ELT_EVAL_PROFILE="pilot1",
            ELT_EVAL_REPAIRS=q.eq.CONFIG["repairs"],
            ELT_EVAL_SUMMARY=mode,
            ELT_ENVIRONMENT_ROOT=str(q.eq.ENV),
            ELT_EVAL_PYTHON=sys.executable,
            ELT_EVAL_TINKER_RENDERER="tml_v0",
        )
        with path.open("x") as log:
            subprocess.run(
                [
                    q.eq.ENV / ".venv/bin/python",
                    "-Bu",
                    q.eq.ROOT / "verify_queue_clients.py",
                    *pending,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                check=True,
            )
    if len(q.validated_clients()) != 33:
        raise RuntimeError("Some client fixtures failed")


def wait():
    manifest = json.loads((q.OUT / "manifest.json").read_text())
    with sqlite3.connect(f"file:{q.OUT}/jobs.sqlite3?mode=ro", uri=True) as db:
        q.verify(db, manifest)
    if (q.OUT / "completeness_report.json").exists():
        return
    acquire(manifest)
    try:
        runtime_fixture(manifest)
    except Exception:
        publish("elt_runtime_validation_failed", 990, 990)
        raise
    try:
        fixtures(manifest)
    except Exception:
        publish("client_validation_failed", 990, 990)
        raise
    q.run()
