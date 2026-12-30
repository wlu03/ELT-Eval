"""ADE may start recording before its interactive shell accepts commands."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from adapter import ade_bench as ade


class RecorderReadiness(TestCase):
    def test_waits_for_cast_and_retries_only_the_probe(self):
        session = Mock(_recording_path="/logs/session.cast")
        session.container.exec_run.side_effect = [
            SimpleNamespace(exit_code=code) for code in (1, 0, 124, 0, 0)
        ]
        with patch.object(ade.time, "sleep"), patch.object(ade.worker_storage, "lifecycle") as log:
            ade.wait_for_recorded_shell(session)
        log.assert_called_once_with("ade_shell_ready")
        calls = [c.args[0] for c in session.container.exec_run.call_args_list]
        self.assertEqual(calls[:2], [["test", "-f", "/logs/session.cast"]] * 2)
        probes = [c.args[0] for c in session.send_keys.call_args_list]
        self.assertEqual(len(probes), 2)
        self.assertNotEqual(probes[0], probes[1])
        for keys, wait in zip(probes, (calls[2], calls[4]), strict=True):
            self.assertEqual(keys, ["tmux wait -S " + wait[-1], "Enter"])
            self.assertEqual(wait[:4], ["timeout", "3s", "tmux", "wait"])

    def test_timeout_before_setup(self):
        session = Mock()
        session.container.exec_run.return_value.exit_code = 1
        with patch.object(ade.time, "monotonic", side_effect=[0, 0, 61]), \
                patch.object(ade.time, "sleep"), self.assertRaises(TimeoutError):
            ade.wait_for_recorded_shell(session)
        session.send_keys.assert_not_called()

    def test_guard_is_scoped_to_recorded_sessions(self):
        class Session:
            def start(self):
                self.started = True

        original = Session.start
        module = SimpleNamespace(TmuxSession=Session)
        with patch.dict("sys.modules", {"ade_bench.terminal.tmux_session": module}), \
                patch.object(ade, "wait_for_recorded_shell") as wait:
            with ade.recorded_shell_guard(False):
                self.assertIs(Session.start, original)
            with ade.recorded_shell_guard(True):
                recorded = Session()
                recorded._recording_path = "/logs/session.cast"
                recorded.start()
                unrecorded = Session()
                unrecorded._recording_path = None
                unrecorded.start()
                self.assertTrue(recorded.started and unrecorded.started)
                wait.assert_called_once_with(recorded)
            self.assertIs(Session.start, original)
