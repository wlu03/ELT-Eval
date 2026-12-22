"""The optional accelerated SWE writer is scoped to one known agent."""

import hashlib
import inspect
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
import swe_backend  # noqa: E402


class Agent:
    def save_trajectory(self):
        return "native"


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(swe_backend, "environment_root", return_value=root))
        self.path = root / "agents/SWE-agent/sweagent/agent/checkpoint.py"
        self.path.parent.mkdir(parents=True)
        self.agent = Agent()
        self.digest = hashlib.sha256(inspect.getsource(Agent.save_trajectory).encode()).hexdigest()

    def test_unknown_upstream_does_not_load_optional_writer(self):
        self.path.write_text("raise AssertionError('should never load')")
        with swe_backend._checkpoint_writer(self.agent):
            self.assertEqual(self.agent.save_trajectory(), "native")

    def test_missing_or_unavailable_optional_writer(self):
        with patch.object(swe_backend, "NATIVE_SAVE_SHA256", self.digest):
            for code in (None, "raise ImportError", "pass"):
                if code:
                    self.path.write_text(code)
                with swe_backend._checkpoint_writer(self.agent):
                    self.assertEqual(self.agent.save_trajectory(), "native")

    def test_writer_is_bound_to_one_instance_and_restored_on_failure(self):
        self.path.write_text("def save_agent(agent): return agent")
        with patch.object(swe_backend, "NATIVE_SAVE_SHA256", self.digest):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                with swe_backend._checkpoint_writer(self.agent):
                    self.assertIs(self.agent.save_trajectory(), self.agent)
                    self.assertEqual(Agent().save_trajectory(), "native")
                    raise RuntimeError("injected")
        self.assertEqual(self.agent.save_trajectory(), "native")
