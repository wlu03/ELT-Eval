import json
from collections import Counter
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import comparison_queue as q
from comparison_policy import ADDED, ARMS, NATIVE, require_receipt, validate


class ComparisonTests(unittest.TestCase):
    def test_selection(self):
        tasks = q.selections()["tasks"]
        self.assertEqual(list(tasks), list(q.SUITES))
        for t in tasks.values():
            self.assertEqual(len(set(t)), 10)
        self.assertEqual(
            tasks["data-eng-bench"][:3],
            ["dbt-fix-daily-revenue", "dbt-fix-customer-ltv", "dbt-fix-customer-churn"],
        )
        self.assertEqual(tasks["ade-bench"][0], "airbnb003")
        self.assertEqual(tasks["spider2-dbt"][0], "workday002")
        self.assertEqual(tasks["elt-bench"][7], "retails")
        self.assertIn("elt-bench", tasks)
        self.assertEqual(len(q.selections()["annotations"]), 2)
        self.assertIn("superstore001", tasks["spider2-dbt"])
        self.assertNotIn("chinook001", tasks["spider2-dbt"])
        self.assertEqual(set(q.eq.HARNESSES), ADDED | NATIVE.keys())
        self.assertFalse(ADDED & NATIVE.keys())

    def test_policies(self):
        for arm, mode in ARMS.items():
            validate(arm, mode)
            with self.assertRaises(ValueError):
                validate(arm, "on")
        with self.assertRaises(ValueError):
            validate("pilot1", "native")

    def test_three_protocols_per_key(self):
        selected = q.selections()["tasks"]
        mock_base = [
            dict(
                key="/".join([b, h, t]),
                task=t,
                benchmark=b,
                harness=h,
                argv=["--summarization", "off"],
                required_files=[],
            )
            for b, tasks in selected.items() if b != "elt-bench"
            for t in tasks
            for h in q.eq.HARNESSES
        ]
        mock_base.extend(
            [
                dict(job, task="chinook001")
                for job in mock_base
                if job["task"] == "superstore001"
            ]
        )
        # This checks job construction, including all native task keys. It
        # does not need to read the multi-gigabyte ELT-Bench asset bundle.
        with (
            patch.object(q.eq, "matrix", return_value=mock_base),
            patch.object(q.eq, "missing", return_value="pending_preflight"),
        ):
            jobs = q.matrix()
            self.assertEqual(jobs, q.matrix())
        self.assertEqual(len({q.destination(j) for j in jobs}), 1320)
        self.assertEqual(sum(j["invalid_reference"] for j in jobs), 0)
        self.assertEqual(sum(j["task"] == "superstore001" for j in jobs), 33)
        for suite in q.SUITES:
            self.assertEqual(
                Counter(j["difficulty"] for j in jobs if j["benchmark"] == suite),
                {"easy": 99, "medium": 132, "hard": 99},
            )
        self.assertTrue(
            all(j["difficulty"] == "hard" for j in jobs if j["task"] == "superstore001")
        )
        self.assertTrue(all("*" not in j["task"] for j in jobs))
        for i in range(0, len(jobs), 3):
            triple = jobs[i : i + 3]
            self.assertEqual({j["arm"] for j in triple}, set(ARMS))
            self.assertEqual(
                len({(j["benchmark"], j["task"], j["harness"]) for j in triple}), 1
            )
            for j in triple:
                self.assertEqual(j["argv"][-1], ARMS[j["arm"]])
                self.assertEqual(j["explicit_finish"], j["arm"] == "pilot2")

    def test_isolation(self):
        rows = [
            (1, "pilot2", "a", "t", "x", "running", 0),
            (2, "pilot1", "a", "t", "z", "queued", None),
            (3, "original", "b", "u", "z", "queued", None),
            (4, "pilot2", "b", "v", "x", "queued", None),
        ]
        self.assertEqual(q.eligible(rows, []), 3)
        self.assertEqual(q.eligible(rows, [], {("pilot2", "x")}), 4)
        self.assertIsNone(q.eligible(rows, [], set()))
        self.assertEqual(q.eligible(rows, [("b", "u", 0)]), 4)
        health = dict(
            root_gib=50,
            data_gib=85,
            available_gib=96,
            admission_gib=72,
            io_full_60=5,
            memory_full_10=0,
        )
        self.assertIsNone(q.gate(health, 15, 0, 16))
        self.assertEqual(q.gate(health, 16, 0, 16), "at_capacity")
        self.assertEqual(q.gate(dict(health, admission_gib=81), 15, 0, 16), "memory")
        self.assertEqual(q.gate(dict(health, data_gib=38), 15, 0, 16), "data_disk")

    def test_hold_identity_and_operator_override(self):
        with tempfile.TemporaryDirectory() as d:
            hold = Path(d) / "hold"
            pause = Path(d) / "pause"
            hold.write_text("original")
            pause.hardlink_to(hold)
            manifest = dict(hold_sha256=q.sha(hold))
            with patch.multiple(q, HOLD=hold, PAUSE=pause):
                self.assertTrue(q.hold_matches(manifest))
                pause.write_text("operator")
                self.assertFalse(q.hold_matches(manifest))
                pause.unlink()
                pause.write_text("original")
                self.assertFalse(q.hold_matches(manifest))

    def test_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "finish_action.json"
            for h in q.eq.HARNESSES:
                record = dict(finished=True, exit_status="submitted")
                self.assertFalse(require_receipt(h, d, record.copy())["finished"])
                f.write_text(json.dumps(dict(agent=h, action=NATIVE.get(h, "submit"))))
                self.assertTrue(require_receipt(h, d, record.copy())["finished"])
                self.assertFalse(
                    require_receipt(h, d, dict(record, finished=False))["finished"]
                )
                f.unlink()

    def test_grades(self):
        j = dict(invalid_reference=False)
        for score in (0, 1):
            for b, record in [
                (
                    "ade-bench",
                    dict(native_result=dict(results=[dict(is_resolved=bool(score))])),
                ),
                ("spider2-dbt", dict(native_result=dict(score=float(score)))),
                ("data-eng-bench", dict(native_reward=score)),
            ]:
                self.assertEqual(
                    q.grade(dict(j, benchmark=b), dict(record, status="evaluated")),
                    "correct" if score else "incorrect",
                )
        self.assertEqual(q.grade(j, dict(status="error")), "error")
        self.assertEqual(
            q.grade(
                j, dict(status="ungraded", asset_flags={"invalid_reference": "gold"})
            ),
            "ungraded",
        )
        with self.assertRaises(ValueError):
            q.grade(dict(invalid_reference=True), dict(status="evaluated"))

    @unittest.skipUnless(
        shutil.which("zstd") and shutil.which("tar"), "requires GNU tar and zstd"
    )
    def test_lossless_submission(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "submission"
            folder.mkdir()
            data = os.urandom(10240)
            (folder / "db.duckdb").write_bytes(data)
            (folder / "relative").symlink_to("db.duckdb")
            self.assertGreater(q.archive(folder), 0)
            path = folder.with_suffix(".tar.zst")
            self.assertTrue(
                path.with_suffix(".zst.sha256").read_text().startswith(q.sha(path))
            )
            self.assertEqual(
                subprocess.check_output(
                    ["tar", "--zstd", "-xOf", str(path), "submission/db.duckdb"]
                ),
                data,
            )

    def test_lifecycle_and_live_status(self):
        import contextlib
        import io
        import sqlite3
        from unittest.mock import Mock

        with (
            tempfile.TemporaryDirectory() as d,
            contextlib.redirect_stdout(io.StringIO()) as events,
        ):
            out = Path(d)
            ctl = out / "control"
            ctl.mkdir()
            (ctl / "slots").write_text("16")
            (out / "manifest.json").write_text("{}")
            (out / "dispatch").mkdir()
            (out / "validation").mkdir()
            (out / "validation" / "pilot2-fixture.log").write_text(
                "pi requests 1 finished True stop\n"
            )
            db = sqlite3.connect(out / "jobs.sqlite3")
            db.execute("""CREATE TABLE jobs(seq INTEGER PRIMARY KEY, key TEXT UNIQUE,
               arm TEXT, benchmark TEXT, task TEXT, harness TEXT, state TEXT DEFAULT 'queued',
               started REAL, ended REAL, output TEXT UNIQUE, metrics TEXT, pid INTEGER)""")
            job = dict(
                arm="pilot2",
                harness="pi",
                benchmark="data-eng-bench",
                key="example",
                task="example",
                invalid_reference=False,
                summarization="off",
                explicit_finish=True,
            )
            with (
                patch.dict(os.environ, TMPDIR=d, ELT_WORKER_SLICE="test.slice"),
                patch.multiple(
                    q,
                    OUT=out,
                    CONTROL=ctl,
                    previous=Mock(return_value=[]),
                    verify=Mock(return_value={1: job}),
                    prepare_storage=Mock(return_value=out),
                    hold_matches=Mock(return_value=True),
                    health=Mock(
                        return_value=dict(
                            root_gib=50,
                            data_gib=85,
                            available_gib=96,
                            admission_gib=72,
                            io_full_60=5,
                            memory_full_10=0,
                        )
                    ),
                    finish=Mock(),
                ),
                patch("tinker_backend._environment"),
                patch("subprocess.run"),
                patch("evaluation_queue.missing", return_value="pending_preflight"),
                patch("evaluation_queue.launch_command", return_value=([], {})),
                patch("time.sleep"),
            ):

                def worker(*args, **kwargs):
                    root = q.destination(job)
                    root.mkdir(parents=True)
                    (root / "result.json").write_text(
                        json.dumps(
                            dict(
                                status="evaluated",
                                benchmark=job["benchmark"],
                                task_id="example",
                                db="duckdb",
                                native_reward=1,
                            )
                        )
                    )
                    (root / "model_usage.jsonl").write_text(
                        '{"input_tokens":30,"output_tokens":7}\n'
                    )
                    return Mock(pid=1, poll=Mock(return_value=0))

                db.execute(
                    "INSERT INTO jobs(key,arm,benchmark,task,harness,output) VALUES(?,?,?,?,?,?)",
                    (
                        "example",
                        "pilot2",
                        "data-eng-bench",
                        "example",
                        "pi",
                        str(q.destination(job)),
                    ),
                )
                db.commit()
                with (
                    patch.dict(q.eq.CONFIG, ade_image="fixture"),
                    patch("subprocess.Popen", side_effect=worker),
                ):
                    q.run()
                self.assertEqual(
                    json.loads((out / "status.json").read_text())["states"]["correct"],
                    1,
                )
                self.assertEqual(
                    db.execute("SELECT state FROM jobs").fetchone()[0], "correct"
                )
                self.assertIn(
                    "status",
                    [
                        json.loads(line)["event"]
                        for line in events.getvalue().splitlines()
                    ],
                )
                self.assertIn("example", (out / "results.csv").read_text())
                q.finish.assert_called_once()
