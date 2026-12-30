"""Data Eng snapshots must never copy a live writer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from adapter import data_eng_bench as data


FREEZE_TIMEOUT = "OCI runtime pause failed: timeout of 10s reached waiting for the cgroup to freeze"


class PauseForCopy(TestCase):
    def setUp(self):
        self.events = self.enterContext(patch.object(data.worker_storage, "lifecycle"))
        self.retain = self.enterContext(patch.object(data.worker_storage, "retain_workspace"))
        self.sleep = self.enterContext(patch.object(data.time, "sleep"))
        self.command = self.enterContext(patch.object(data, "command"))
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def operations(self):
        return [c.args[1] for c in self.command.call_args_list]

    def test_freeze_timeout_retries_only_after_inspecting_running(self):
        def execute(*args, **kwargs):
            if self.command.call_count == 1:
                raise RuntimeError(FREEZE_TIMEOUT)
            if args[1] == "inspect":
                return SimpleNamespace(stdout="running\n")
            if args[1] == "cp":
                args[3].mkdir()
        self.command.side_effect = execute
        data.save_workspace("owned", self.root)
        self.assertEqual(self.operations(), ["pause", "inspect", "pause", "cp", "unpause"])
        self.assertTrue((self.root / "submission").is_dir())
        self.events.assert_any_call("pause_retry", container="owned", attempt=1, state="running")
        self.retain.assert_not_called()

    def test_late_pause_and_exit_do_not_trigger_another_pause(self):
        for state in ("paused", "exited"):
            with self.subTest(state=state):
                self.command.reset_mock()
                self.command.side_effect = [RuntimeError(FREEZE_TIMEOUT), SimpleNamespace(stdout=state)]
                self.assertEqual(data.pause_for_copy("owned"), state == "paused")
                self.assertEqual(self.operations(), ["pause", "inspect"])
        self.sleep.assert_not_called()

    def test_exhaustion_retains_scratch_without_copying(self):
        self.command.side_effect = [RuntimeError(FREEZE_TIMEOUT), SimpleNamespace(stdout="running")] * 3
        with self.assertRaisesRegex(RuntimeError, "cgroup"):
            data.save_workspace("owned", self.root)
        self.assertEqual(self.operations(), ["pause", "inspect"] * 3)
        self.assertEqual(self.sleep.call_count, 2)
        self.retain.assert_called_once()
        self.assertFalse((self.root / "submission").exists())

    def test_unrelated_failure_or_unexpected_state_stops_immediately(self):
        for message, state in (("permission denied", "running"), (FREEZE_TIMEOUT, "restarting")):
            with self.subTest(state=state):
                self.command.reset_mock()
                self.command.side_effect = [RuntimeError(message), SimpleNamespace(stdout=state)]
                with self.assertRaises(RuntimeError):
                    data.pause_for_copy("owned")
                self.assertEqual(self.operations(), ["pause", "inspect"])
        self.sleep.assert_not_called()
