"""Local tests with an isolated queue, no API or real benchmark execution."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import evaluation_queue as q
from summary_history import History, Ledger, visible
from tinker_backend import model_usage


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.enterContext(patch.object(q, "DIR", self.path))
        self.cx = sqlite3.connect(":memory:")
        self.addCleanup(self.cx.close)
        self.cx.execute("""CREATE TABLE jobs(seq integer primary key,key,job,state,db,harness,benchmark,task,repeat,summarization,
                         worker,started,output,ended)""")
        rows = []
        for i in range(2):
            job = dict(
                key="key" + str(i),
                benchmark="ade-bench",
                db="duckdb",
                harness="pi",
                task="trial" + str(i),
                repeat=1,
                summarization="on",
                required_files=[] if i else [str(self.path / "absent")],
            )
            job["argv"] = [
                "run.py",
                "--benchmark",
                "ade-bench",
                "--db",
                "duckdb",
                "--task",
                job["task"],
                "--agent",
                "pi",
                "--model",
                "inkling-mini",
                "--max-turns",
                "100",
                "--max-tokens",
                "10240",
                "--summarization",
                "on",
            ]
            row = json.dumps(job, sort_keys=True)
            rows.append(row + "\n")
            self.cx.execute(
                "INSERT INTO jobs VALUES(?,?,?,'queued','duckdb','pi','ade-bench',?,1,'on',NULL,NULL,NULL,NULL)",
                (i, job["key"], row, job["task"]),
            )
        self.cx.commit()
        raw = "".join(rows).encode()
        (self.path / "jobs.jsonl").write_bytes(raw)
        self.manifest = dict(planned=2, jobs_sha256=hashlib.sha256(raw).hexdigest())

    def test_skip_missing_and_no_duplicate(self):
        with self.cx:
            first = q.claim(self.cx, self.manifest)
        self.assertEqual(first[0], 1)
        with self.cx:
            self.assertIsNone(q.claim(self.cx, self.manifest))
        self.assertEqual(
            self.cx.execute("select state from jobs order by seq").fetchall(),
            [("queued",), ("running",)],
        )

    def test_wrong_database_rejected(self):
        self.cx.execute("UPDATE jobs SET db='snowflake'")
        self.cx.commit()
        with self.assertRaises(RuntimeError):
            q.claim(self.cx, self.manifest)

    def test_changed_jobs_rejected(self):
        (self.path / "jobs.jsonl").write_text("fake")
        with self.assertRaises(RuntimeError):
            q.claim(self.cx, self.manifest)

    def test_redaction_and_visible_fields(self):
        p = self.path / "events"
        l = Ledger(p, "TEMPORARY")
        l.record("incoming", message="TEMPORARY Bearer api-test-123")
        text = p.read_text()
        json.loads(text)
        self.assertNotIn("TEMPORARY", text)
        self.assertNotIn("api-test-123", text)
        self.assertEqual(
            visible(
                dict(
                    role="assistant",
                    reasoning_content="private",
                    content=[dict(type="thinking"), dict(type="text", text="keep")],
                )
            ),
            dict(role="assistant", content=[dict(type="text", text="keep")]),
        )

    def test_accounting(self):
        p = self.path / "usage"
        p.write_text(
            "".join(
                json.dumps(dict(kind=k, input_tokens=50, output_tokens=8)) + "\n"
                for k in ["summary", "agent"]
            )
        )
        record = model_usage({"usage_log": p})
        self.assertEqual(
            (
                record["requests"],
                record["agent_requests"],
                record["summary_requests"],
                record["input_tokens"],
                record["summary_output_tokens"],
            ),
            (2, 1, 1, 100, 8),
        )


@dataclass
class Request:
    messages: list
    tools: tuple = ()
    protocol: str = "chat"
    body: str = ""

    def render(self, renderer):
        return SimpleNamespace(length=sum(len(m["content"]) for m in self.messages))


class HistoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_retention_and_cache(self):
        calls = []

        async def respond(prompt, turn):
            calls.append(prompt)
            return "summary"

        renderer = SimpleNamespace(
            build_generation_prompt=lambda msgs: SimpleNamespace(length=150, messages=msgs)
        )
        h = History(renderer, 1000, respond, SimpleNamespace(record=lambda *args, **kwargs: None))
        req = Request(
            [
                dict(role="system", content="preserve"),
                dict(role="user", content="task"),
                dict(role="assistant", content="call", reasoning_content="excluded"),
                dict(role="tool", content="a" * 2000),
                dict(role="user", content="recent"),
            ]
        )
        before = req.render(renderer)
        active = await h.prepare(req, before, 1)
        self.assertLess(active.length, 1000)
        self.assertEqual(before.length, req.render(renderer).length)
        self.assertNotIn("excluded", repr(calls))
        self.assertNotIn("recent", repr(calls))
        self.assertEqual(len(calls), 1)
        await h.prepare(req, before, 2)
        self.assertEqual(len(calls), 1)
        req.messages[2]["content"] = "changed"
        await h.prepare(req, before, 3)
        self.assertEqual(len(calls), 2)
        self.assertIn("changed", repr(calls))

    async def test_protected_only(self):
        req = Request([dict(role="user", content="keep" * 1000)])
        h = History(None, 1000, None, SimpleNamespace(record=lambda *args, **kwargs: None))
        with self.assertRaisesRegex(RuntimeError, "context_length_exceeded"):
            await h.prepare(req, req.render(None), 1)
