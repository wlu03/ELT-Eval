"""Run independent, pinned queue dispatches on this host. The SQLite queue owns all claims."""

import fcntl, json, os, shutil, sqlite3, subprocess, sys, time
from pathlib import Path
import evaluation_queue as queue
from worker_storage import prepare_storage, pool_memory, memory_limited

os.umask(0o077)
if not queue.PILOT1:
    raise RuntimeError("This controller requires the pilot1 profile")
ctl = queue.DIR / "control"
lock = (ctl / "manager.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
assert queue.DIR == ctl.parent
G = 2**30
cg = Path("/sys/fs/cgroup") / os.environ["ELT_WORKER_SLICE"]
assert (cg / "memory.max").read_text().strip() == str(96 * G)
assert os.environ["DOCKER_CONFIG"] == str(ctl / "docker-client")
assert prepare_storage(ctl.parent.parent) == Path(os.environ["TMPDIR"])
queue.verify_sources(json.loads((queue.DIR / "manifest.json").read_text()))
subprocess.run(["docker", "info", "--format", "{{.Driver}}"], check=True, timeout=20)


def emit(event, **fields):
    print(
        json.dumps(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), event=event, **fields)),
        flush=True,
    )


def snapshot():
    with sqlite3.connect(
        "file:" + str(queue.DIR / "jobs.sqlite3") + "?mode=ro", uri=True, timeout=20
    ) as db:
        counts = dict(db.execute("select state,count(*) from jobs group by state"))
        active = db.execute(
            "select seq,harness,benchmark,task,output from jobs where state='running' order by seq"
        ).fetchall()
        busy = {(b, t) for _, _, b, t, _ in active}
        nxt = next(
            (
                seq
                for seq, b, t, j in db.execute(
                    "select seq,benchmark,task,job from jobs where state='queued' order by seq"
                )
                if (b, t) not in busy and queue.missing(json.loads(j)) == "pending_preflight"
            ),
            None,
        )
        warm = db.execute(
            "select count(*) from jobs where state='running' and started>=?", (time.time() - 60,)
        ).fetchone()[0]
    return counts, active, nxt, warm


def health():
    disk = [round(shutil.disk_usage(p).free / G, 3) for p in ["/", ctl]]
    free = (
        int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemAvailable:"))) / 2**20
    )
    io = float(Path("/proc/pressure/io").read_text().splitlines()[1].split()[2].split("=")[1])
    return dict(
        root_gib=disk[0],
        data_gib=disk[1],
        available_gib=round(free, 2),
        **pool_memory(cg),
        io_full_60=io,
    )


def active_rows(active):
    out = []
    for seq, h, b, t, o in active:
        turns = 0
        p = Path(o) / t
        if p.is_dir():
            for f in p.glob("**/model_usage.jsonl"):
                if f.is_symlink() or "submission" in f.parts:
                    continue
                try:
                    with f.open("rb") as fp:
                        turns += sum(1 for _ in fp)
                except OSError:
                    pass
        out.append(dict(seq=seq, harness=h, benchmark=b, task=t, calls=turns))
    return out


procs = {}
next_start = 0
last_note = 0
failures = 0
emit("start", limit=16)
while True:
    now = time.time()
    for pid, proc in list(procs.items()):
        rc = proc.poll()
        if rc is not None:
            failures = (failures + 1) if rc not in (0, 3) else 0
            emit("exit", pid=pid, rc=rc)
            del procs[pid]
            if failures:
                next_start = max(next_start, now + min(180, 15 * failures))
            if failures >= 4:
                emit("launch_failure_guard", consecutive=failures)
                (ctl / "pause").write_text("Review consecutive launch failures before resuming.\n")
    counts, active, nxt, warm = snapshot()
    live = active_rows(active)
    resource = health()
    limit = min(16, int((ctl / "slots").read_text().strip()) if (ctl / "slots").exists() else 16)
    cap = limit
    # Images have been built once for each suite. Job workspaces are on /mydata.
    # Keep 6 GiB free plus 256 MiB per starting worker and 48 MiB for each
    # established worker, in addition to the space already in use.
    resource["root_guard_gib"] = round(6 + (warm + 1) * 0.25 + max(0, len(active) - warm) * 0.046875, 3)
    reason = None
    if (ctl / "pause").exists():
        reason = "paused"
    elif resource["root_gib"] < resource["root_guard_gib"]:
        reason = "system_disk"
    elif resource["data_gib"] < max(35, 10 + len(active) * 3):
        reason = "data_disk"
    elif memory_limited(resource):
        reason = "memory"
    elif resource["io_full_60"] >= 30:
        reason = "io_pressure"
    elif warm >= 3 and resource["io_full_60"] >= 18:
        reason = "startup_io"
    elif nxt is None:
        reason = "no_eligible_jobs"
    elif max(len(procs), len(active)) >= cap:
        reason = "at_capacity"
    elif now < next_start:
        reason = "spacing"
    info = dict(
        time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        state=counts,
        running=live,
        next_eligible=nxt,
        admission=reason or "launching",
        cap=cap,
        target=limit,
        **resource,
    )
    queue.write(ctl / "live.json", info)
    if now - last_note > 60:
        emit("status", **info)
        last_note = now
    if not reason:
        p = subprocess.Popen([sys.executable, "-Bu", "evaluation_queue.py", "dispatch-one"])
        procs[p.pid] = p
        emit("dispatch", next_eligible=nxt, pid=p.pid, cap=cap)
        next_start = time.time() + 4
    elif reason == "no_eligible_jobs" and not procs and not active:
        if counts.get("queued", 0):
            if now - last_note <= 2:
                queue.status()
            time.sleep(30)
        else:
            queue.status()
            emit("drained", counts=counts)
            break
    time.sleep(2)
