import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import comparison_queue as q
import handoff
import elt_suite


class ExperimentOne(TestCase):
    def test_call_limit_is_scoped(self):
        self.assertEqual(q.eq.CONFIG["max_turns"], 100)
        self.assertEqual({c["max_turns"] for c in q.settings().values()}, {300})
        for j in elt_suite.bases(q.selections(), q.MAX_TURNS):
            cmd = j["argv"]
            self.assertEqual(cmd[cmd.index("--max-turns") + 1], "300")

    def test_elt_limit_does_not_prevent_other_work(self):
        rows = [
            (i, "pilot1", "elt-bench", str(i), "pi", "running", 0) for i in range(6)
        ]
        rows.extend(
            [
                (7, "original", "elt-bench", "7", "pi", "queued", None),
                (8, "original", "ade-bench", "8", "pi", "queued", None),
            ]
        )
        self.assertEqual(q.eligible(rows, []), 8)
        self.assertEqual(q.eligible(rows[1:], []), 7)

    def test_elt_score_and_trace(self):
        j = dict(
            arm="original",
            harness="pi",
            task="world",
            benchmark="elt-bench",
            invalid_reference=False,
            summarization="native",
            explicit_finish=False,
        )
        with tempfile.TemporaryDirectory() as temp, patch.object(q, "OUT", Path(temp)):
            root = q.destination(j)
            trace = root / "pilot_trace"
            trace.mkdir(parents=True)
            (root / "result.json").write_text(
                json.dumps(
                    dict(
                        benchmark="elt-bench",
                        db="duckdb",
                        task_id="world",
                        status="evaluated",
                        native_reward=1,
                    )
                )
            )
            (trace / "token_usage.jsonl").write_text(
                '{"input_tokens":12,"output_tokens":11}\n' * 300
            )
            (trace / "sampler_settings.json").write_text(
                json.dumps(
                    dict(
                        comparison_arm="original",
                        harness="pi",
                        summarization="native",
                        explicit_finish=False,
                        max_turns=300,
                        input_budget=55296,
                        max_tokens=10240,
                        temperature=1.0,
                        renderer="tml_v0",
                        model=q.eq.CONFIG["checkpoint"],
                    )
                )
            )
            state, stats = q.finalize(j, 0)
            self.assertEqual(
                (state, stats["requests"], stats["input_tokens"]),
                ("correct", 300, 3600),
            )
            self.assertTrue(stats["settings_verified"])
            with (trace / "token_usage.jsonl").open("a") as f:
                f.write("{}\n")
            self.assertFalse(q.finalize(j, 0)[1]["settings_verified"])

    def test_slot_handoff(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            old = p / "old"
            old.mkdir()
            hold = p / "own-hold"
            hold.write_text("our hold")
            pause = p / "pause"
            origin = p / "previous-hold"
            origin.write_text("initial hold")
            pause.hardlink_to(origin)
            slots = p / "slots"
            slots.write_text("16\n")
            index = slots.stat().st_ino
            with (
                patch.multiple(q, HOLD=hold, PAUSE=pause, PREVIOUS=old),
                patch.multiple(
                    handoff,
                    SLOTS=slots,
                    OLD_HOLD=origin,
                    SAVED=p / "saved",
                    GUARD=p / "guard",
                ),
                patch.object(q, "previous", return_value=[]),
                patch.object(handoff, "progress", return_value=(990, 990)),
            ):
                handoff.reserve()
                self.assertTrue(pause.samefile(origin))
                self.assertEqual(slots.read_text(), "0\n")
                handoff.reserve()
                pause.unlink()
                (old / "completeness_report.json").write_text('{"hold_released": true}')
                manifest = dict(hold_sha256=q.sha(hold))
                handoff.acquire(manifest)
                self.assertEqual(index, slots.stat().st_ino)
                self.assertEqual(slots.read_text(), "16\n")
                self.assertTrue(q.hold_matches(manifest))

    def test_trace_roundtrip(self):
        import subprocess
        import trace_storage

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model_requests.jsonl"
            fixture = b'{"input":"representative observation"}\n' * 32000
            path.write_bytes(fixture)
            self.assertGreater(trace_storage.seal(path), 0)
            self.assertEqual(
                subprocess.check_output(["zstd", "-qdc", str(path) + ".zst"]), fixture
            )
            path.write_bytes(fixture)
            with self.assertRaises(FileExistsError):
                trace_storage.seal(path)
            self.assertEqual(path.read_bytes(), fixture)
