"""Runner-owned usage files and reconstruction of native pre-action requests."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from benchmarks import eval_usage, inkling


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.manifest = dict(benchmark="suite", requested_model="inkling-mini", agent="swe")
        self.log = self.sample("suite/run/task")
        self.cutoff = eval_usage.cutoff("2026-12-05T00:00:00Z")
        self.args = SimpleNamespace(root=self.root, through=self.cutoff, limit=None)

    def sample(self, directory):
        task = self.root / directory
        task.mkdir(parents=True)
        run = self.root.joinpath(*Path(directory).parts[:2])
        (run / "manifest.json").write_text(json.dumps(self.manifest))
        log = task / "model_usage.jsonl"
        log.write_text('{"input_tokens":2,"output_tokens":4,"stop_reason":"length"}\n')
        os.utime(log, (1, 1))
        return log

    def test_exclude_unrelated_late_and_linked_files(self):
        self.sample("suite/run/task/submission")
        late = self.sample("suite/run/late")
        os.utime(late, (self.cutoff.timestamp() + 1,) * 2)
        linked = self.sample("suite/run/linked")
        linked.unlink()
        linked.symlink_to(self.log)
        (self.log.parents[1] / "summary.json").write_text("{}")
        self.sample("ade-bench/run/native/native__none/seed/trial/agent-logs")
        data = eval_usage.summarize(self.root, self.cutoff)
        self.assertEqual((data["logs"], data["completed_logs"], data["requests"]), (2, 1, 2))
        self.assertEqual(
            (data["input_tokens"], data["output_tokens"], data["length_stops"]), (4, 8, 2)
        )
        trace = self.log.parent / "swe/attempt/attempt.traj"
        trace.parent.mkdir(parents=True)
        trace.symlink_to(self.log)
        self.assertIsNone(eval_usage.mini_trajectory(self.log, self.manifest))

    def test_invalid_counter_or_ambiguous_time_fails(self):
        with self.assertRaises(ValueError):
            eval_usage.cutoff("2026-12-05")
        for value in (True, -1, 3.5):
            self.log.write_text(json.dumps(dict(input_tokens=value, output_tokens=1)))
            with self.assertRaises(ValueError):
                list(eval_usage.sample_log(self.log))

    def test_replay_uses_previous_state_and_retains_only_model_fields(self):
        tools = [{"name": "sample"}]
        initial = {"role": "user", "content": "go"}
        answer = {"role": "assistant", "tool_calls": [{"id": "x"}], "content": ""}
        result = {"role": "tool", "content": "ok", "tool_call_ids": ["x"], "internal": "omit"}
        steps = [{"messages": [initial, answer, result]}, {"messages": []}]
        usage = [{"input_tokens": n} for n in (12, 18, 21)]
        first, second = inkling.requests(steps, usage, tools)
        self.assertEqual(json.loads(first[0]), dict(messages=[initial], tools=tools))
        self.assertEqual(
            json.loads(second[0])["messages"],
            [initial, answer, dict(role="tool", content="ok", tool_call_id="x")],
        )
        self.assertEqual((first[1], second[1]), (12, 18))
        self.assertEqual(list(inkling.requests(steps, usage[:1], tools)), [first])
        trace = self.log.parent / "swe/attempt/attempt.traj"
        trace.parent.mkdir(parents=True)
        trace.write_text(json.dumps(dict(trajectory=steps)))
        expected = [(2, 1), (first[0], 2)]
        self.assertEqual(list(inkling.records(self.args, tools)), expected)
        self.assertEqual(list(inkling.isolated_records(self.args, tools)), expected)

    def test_token_identity_includes_chunk_boundaries(self):
        def digest(*chunks):
            proof = hashlib.sha256()
            prompt = SimpleNamespace(chunks=[SimpleNamespace(tokens=x) for x in chunks])
            inkling.record_tokens(proof, prompt)
            return proof.digest()

        self.assertNotEqual(digest([1, 2]), digest([1], [2]))
        self.assertNotEqual(digest([1, 2]), digest([2, 1]))
