"""Persistent Pilot 1 incident records. Only structured evidence is exported."""

import collections
import csv
import fcntl
import io
import json
from pathlib import Path
import time


def classify_error(harness, benchmark, folder):
    result_file = folder / "result.json"
    if not result_file.is_file():
        return "missing_result", str(result_file)
    result = json.loads(result_file.read_text())
    if benchmark == "ade-bench" and "test_timeout" in result.get("harness_errors", []):
        return "ade_grader_timeout", str(result_file)
    for trace in folder.rglob("pilot_trace/trajectory.jsonl"):
        if "submission" in trace.parts or trace.is_symlink():
            continue
        with trace.open() as f:
            for raw in f:
                if not raw.endswith("\n"):
                    continue
                status = json.loads(raw).get("status")
                if status == "format_error" and harness == "spider":
                    return "spider_format_error", str(trace)
                if status in {
                    "format_error",
                    "output_truncated",
                    "unexpected_summarization",
                    "context_length_exceeded",
                    "max_turns_exceeded",
                }:
                    return status, str(trace)
    error = result.get("error") or ""
    if "reached maximum number of turns" in error.lower():
        return "max_turns_exceeded", str(result_file)
    if "docker" in error.lower() and ("timed out" in error.lower() or "docker exited with" in error):
        return "docker_review", str(result_file)
    if harness == "swe" and (folder / "swe.log").is_file():
        text = " ".join((folder / "swe.log").read_text(errors="replace").split())
        if (
            "subprocess.TimeoutExpired: Command '['docker', 'exec'" in text
            and "'bash', '-n']' timed out" in text
        ):
            return "docker_syntax_timeout", str(folder / "swe.log")
    return "other_error", str(result_file)


def refresh(root, cx, write):
    """Record each flag once, then join the original attempts to the current state."""
    target = root / "flags"
    target.mkdir(exist_ok=True, mode=0o700)
    with (target / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        events = target / "events.jsonl"
        records = {}
        if events.is_file():
            with events.open() as f:
                for line in f:
                    event = json.loads(line)
                    records[event["id"]] = event
        initial = set(records)
        jobs = {
            seq: (json.loads(job), state, worker, output)
            for seq, job, state, worker, output in cx.execute(
                "select seq,job,state,worker,output from jobs order by seq"
            )
        }

        def add(seq, kind, worker, evidence):
            job = jobs[seq][0]
            key = f"{seq}/{worker or 'project'}/{kind}"
            if key not in records:
                records[key] = dict(
                    id=key,
                    seq=seq,
                    key=job["key"],
                    harness=job["harness"],
                    task=job["task"],
                    benchmark=job["benchmark"],
                    flag=kind,
                    flagged_attempt=worker or "",
                    evidence=evidence,
                    recorded=time.time(),
                )

        tables = {s for (s,) in cx.execute("select name from sqlite_master where type='table'")}
        for table, kind in (
            ("staging_retries", "docker_staging_timeout"),
            ("transport_retries", "docker_syntax_timeout"),
        ):
            if table in tables:
                for seq, worker, archive in cx.execute(
                    f"select seq,original_worker,archive from {table}"
                ):
                    add(seq, kind, worker, archive)
        cached = {r["flagged_attempt"] for r in records.values() if r["flagged_attempt"]}
        for seq, (job, state, worker, output) in jobs.items():
            optional = job.get("optional_files", {})
            if optional:
                kind = (
                    "missing_input_and_reference" if "missing_input" in optional else "missing_reference"
                )
                add(seq, kind, None, " | ".join(optional.values()))
            if state == "error" and worker and worker not in cached:
                try:
                    kind, evidence = classify_error(
                        job["harness"], job["benchmark"], Path(output) / job["task"]
                    )
                except (ValueError, OSError, TypeError):
                    kind, evidence = "error_record_unreadable", str(output)
                add(seq, kind, worker, evidence)
        with events.open("a") as f:
            for k, record in records.items():
                if k not in initial:
                    f.write(json.dumps(record) + "\n")
                    f.flush()
        rows = []
        for event in sorted(records.values(), key=lambda r: (r["seq"], r["id"])):
            _, state, worker, output = jobs[event["seq"]]
            old = event["flagged_attempt"]
            rows.append(
                dict(
                    **event,
                    current_state=state,
                    current_attempt=worker or "",
                    requeued=bool(old and old != worker),
                    current_output=output or "",
                )
            )
        counts = collections.Counter(row["flag"] for row in rows)
        write(target / "flags.json", dict(updated=time.time(), counts=counts, records=rows))
        data = io.StringIO()
        if rows:
            writer = csv.DictWriter(data, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write(target / "flags.csv", data.getvalue())
        return counts
