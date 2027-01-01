"""Finish the existing model workers while dispatching solely from the 720-job ledger."""
import fcntl
from contextlib import closing
from pathlib import Path

import model_queue as m
from model_queue import c, q, eq

# This one-time recovery command reads state from an existing handoff.
# Keep all executable helpers here, outside the experiment output directory.
root = m.OUT
stage = root / "reruns/kimi-128k"
log = root / "validation/kimi-128k/handoff"
archive = root / "attempts/kimi-32k"
tag = "kimi-k2.6"
marker = "Transfer admissions to the main Experiment 0.3 ledger. Active jobs continue.\n"


def archive_row(row):
    seq = row["seq"]
    workspace = Path(row["output"]).parent
    dest = archive / workspace.relative_to(root)
    original = root / f"dispatch/{seq:04}.log"
    assert row["state"] in q.TERMINAL | {"superseded"}
    if workspace.exists():
        assert not dest.exists()
        dest.parent.mkdir(parents=True, exist_ok=True)
        workspace.rename(dest)
    if original.exists():
        target = archive / original.relative_to(root)
        assert not target.exists()
        original.rename(target)
    eq.write(archive / f"rows/{seq:04}.json", {
        **dict(row), "original_output": row["output"], "output": str(dest / row["task"])
    })


def replace_row(db, row):
    values = tuple(row[k] for k in ("state", "started", "ended", "metrics", "pid", "warning"))
    cur = db.execute(
        "UPDATE jobs SET state=?,started=?,ended=?,metrics=?,pid=?,warning=? "
        "WHERE seq=? AND key=? AND model_id=?",
        (*values, row["seq"], row["key"], tag),
    )
    assert cur.rowcount == 1


class Transfer:
    def __init__(self):
        self.info = m.read(log / "transfer.json")
        self.pending = set(self.info["new_workers"])
        self.old = set(self.info["old_kimi"])
        self.main_lock = (m.CTRL / "run.lock").open("a")
        self.main_owned = False
        self.stage_closed = (log / "retired-control").is_dir()
        self.pause = m.CTRL / "pause"
        self.alternate = m.CTRL / "transfer.pause"
        if self.pause.exists() and self.pause.read_text() == marker:
            m.PAUSED = self.alternate
        self.claims = {j["seq"]:j["pid"] for j in self.info["prior_workers"]}

    def check(self, db):
        # Imported claims stay with their original supervisors, including grading.
        for row in db.execute("SELECT seq,pid FROM jobs WHERE state='running'"):
            assert self.claims[row["seq"]] == row["pid"]
        assert self.pause.read_text() == marker
        assert (stage/"control/pause").read_text() == marker
        q.emit("transfer_checked", workers=len(self.claims))

    @staticmethod
    def try_lock(fd):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def sync(self, db):
        changed = False
        if not self.main_owned:
            if self.try_lock(self.main_lock):
                self.main_owned = True
                if self.pause.exists() and self.pause.read_text() == marker:
                    self.pause.rename(log/"previous-admission-hold")
                if self.alternate.exists() and not self.pause.exists():
                    self.alternate.rename(self.pause)
                m.PAUSED = self.pause
                q.emit("original_supervisor_drained")
                changed = True
            elif not self.pause.exists() or self.pause.read_text() != marker:
                eq.write(self.alternate, "Original supervisor hold changed. Review before dispatch.\n")
            elif not self.alternate.exists() and m.read(root/"status.json")["paused"]:
                # The retiring supervisor still writes its own paused flag.
                changed = True
        if not self.stage_closed:
            with closing(m.connect(stage/"jobs.sqlite3","ro")) as sub:
                for n in list(self.pending):
                    r = sub.execute("SELECT * FROM jobs WHERE seq=?", (n,)).fetchone()
                    if r["state"] not in q.TERMINAL:
                        continue
                    with db:
                        owner = db.execute("SELECT * FROM jobs WHERE seq=?", (n,)).fetchone()
                        assert owner["key"] == r["key"] and owner["pid"] == r["pid"] == self.claims[n]
                        assert owner["state"] == "running"
                        assert Path(owner["output"]).samefile(r["output"])
                        replace_row(db, dict(r, warning=owner["warning"]))
                    self.pending.remove(n)
                    changed = True
                    q.emit("transferred_outcome", seq=n, state=r["state"])
                for n in list(self.old):
                    owner = db.execute("SELECT * FROM jobs WHERE seq=?", (n,)).fetchone()
                    if owner["state"] not in q.TERMINAL:
                        continue
                    assert owner["pid"]==self.claims[n] and owner["model_id"]==tag
                    replacement = sub.execute("SELECT * FROM jobs WHERE seq=?",(n,)).fetchone()
                    assert replacement["key"] == owner["key"] and replacement["state"]=="queued"
                    archive_row(owner)
                    with db:
                        replace_row(db,replacement)
                    self.old.remove(n)
                    changed = True
                    q.emit("old_checkpoint_archived",seq=n)
            if not self.pending and not self.old:
                with (stage/"control/run.lock").open("a") as lock:
                    if self.try_lock(lock):
                        self.retire(db)
                        changed = True
        return changed

    def retire(self,db):
        assert list(stage.parent.iterdir()) == [stage]
        for seq in self.info["new_workers"]:
            row = db.execute("SELECT output,state FROM jobs WHERE seq=?", (seq,)).fetchone()
            dest=Path(row['output']).parent
            alias=stage/dest.relative_to(root)
            assert row["state"] in q.TERMINAL and alias.is_symlink() and alias.samefile(dest)
        for seq in self.info["new_workers"]:
            dest=Path(db.execute("SELECT output FROM jobs WHERE seq=?",(seq,)).fetchone()[0]).parent
            (stage/dest.relative_to(root)).unlink()  # Only the temporary symlink created during transfer.
        stage.parent.rename(log/"retired-control")
        self.stage_closed = True
        records=[m.read(f) for f in sorted((archive/"rows").glob("*.json"))]
        assert len(records)==120
        eq.write(archive/"kimi-jobs.json",records)
        eq.write(log/"completed.json",dict(utc=q.utc(),published=len(records),location=str(root)))
        q.emit("temporary_paths_retired",cohort=len(records))


if __name__=="__main__":
    assert c.OUT == c.RUNS/"experiment-0.3" and eq.PILOT1 and __debug__
    with (m.CTRL/"transfer.lock").open("a") as lock, closing(m.connect()) as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        transfer=Transfer()
        m.run(db,handoff=transfer)
