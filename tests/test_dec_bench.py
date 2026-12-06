import hashlib
import json
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from adapter import dec_bench


class DecBenchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / "dec-bench"
        self.out = self.root / "attempt"
        self.out.mkdir()

    def _write(self, relative, text):
        path = self.repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def fixture(self):
        self._write("scenarios/ingest/scenario.json", json.dumps({
            "id": "ingest", "harnesses": ["base-rt", "hosted"],
        }))
        for harness in ("base-rt", "hosted"):
            self._write(f"scenarios/ingest/harnesses/{harness}/prompts/baseline.md", "Native task\n")
        self._write("scenarios/ingest/harnesses/base-rt/prompts/informed.md", "Native hints\n")
        self._write("apps/web/data/harnesses/base-rt.json", "{}")
        self._write("apps/web/data/harnesses/hosted.json", json.dumps({
            "runtime": {"binds": [{"from": "/var/run/docker.sock", "to": "/var/run/docker.sock"}]},
        }))
        self._write("scenarios/ingest/assertions/functional.ts", "// hidden")
        self._write("packages/eval-core/src/cli.ts", "// native verifier")

    def test_task_ids_pin_harness_and_prompt(self):
        self.fixture()
        with patch.object(dec_bench, "REPO", self.repo):
            self.assertEqual(dec_bench.tasks("native"), [
                "ingest@base-rt@baseline", "ingest@base-rt@informed",
            ])
            self.assertEqual(dec_bench.tasks("duckdb"), [])
            with self.assertRaisesRegex(ValueError, "Unsupported DEC Bench task"):
                dec_bench.run("../ingest@base-rt@baseline", self.out, None, "native")

    def test_native_setup_prompt_and_hidden_grader_boundary(self):
        self.fixture()
        calls = []
        grade = {"scenario": "ingest", "harness": "base-rt", "highest_gate": 1,
                 "normalized_score": 0.2,
                 "gates": {gate: {"passed": gate == "functional"} for gate in dec_bench.GATES}}

        @contextmanager
        def fake_container(image, workdir, mounts, env):
            self.assertEqual(image, "native-image")
            self.assertEqual(workdir, "/")
            self.assertEqual(env["PERSONA"], "baseline")
            self.assertEqual(env["EVAL_HARNESS"], "base-rt")
            self.assertEqual(len(mounts), 1)
            source, target, readonly = mounts[0]
            self.assertEqual(source.read_text(), "#!/bin/sh\nexit 0\n")
            self.assertEqual(target, "/opt/dec-bench/agent/run.sh")
            self.assertTrue(readonly)
            yield "native-container"

        def execute(*args, **kwargs):
            calls.append(args)
            if args[:2] == ("git", "rev-parse"):
                return CompletedProcess(args, 0, "123456789abcabc\n", "")
            if args[:3] == ("docker", "cp", "native-container:/output/result.json"):
                args[-1].write_text(json.dumps(grade))
            if args[:2] == ("docker", "cp") and args[-1] == "native-container:/output/":
                metrics = json.loads((Path(args[2]) / "agent-metrics.json").read_text())
                self.assertEqual(metrics["tokensUsed"], 22)
            return CompletedProcess(args, 0, "", "")

        def solve(name, prompt, cwd, output, model, **kwargs):
            self.assertEqual((name, prompt, cwd, output, model), (
                "native-container", "Native task\n", "/workspace", self.out, "requested-model",
            ))
            self.assertIn("background", kwargs["extra_instructions"])
            self.assertIn(("docker", "exec", name, "/opt/dec-bench/run-agent.sh"), calls)
            self.assertFalse(any(args[:2] == ("docker", "cp") and str(args[-1]).endswith("assertions/")
                                 for args in calls))
            calls.append(("agent",))
            return {"finished": True, "usage": {"total_tokens": 22}, "model": "resolved-model"}

        with patch.object(dec_bench, "REPO", self.repo), \
                patch.object(dec_bench, "_frozen_sources", return_value=nullcontext(self.repo)), \
                patch.object(dec_bench, "_native_image", return_value="native-image"), \
                patch.object(dec_bench, "container", fake_container), \
                patch.object(dec_bench, "run_agent", solve), \
                patch.object(dec_bench, "command", execute):
            result = dec_bench.run("ingest@base-rt@baseline", self.out, "requested-model", "native")
        self.assertEqual(result["status"], "evaluated")
        self.assertEqual(result["native_result"], grade)
        self.assertEqual(result["prompt_sha256"], hashlib.sha256(b"Native task\n").hexdigest())
        hidden_transfer = calls.index(("docker", "cp", f"{self.repo}/scenarios/ingest/assertions/.",
                                       "native-container:/scenario/assertions/"))
        verifier = calls.index(("docker", "exec", "-e", "MODEL=resolved-model", "native-container",
                                "/opt/dec-bench/run-evaluator.sh"))
        self.assertLess(calls.index(("agent",)), hidden_transfer)
        self.assertLess(hidden_transfer, verifier)

    def test_missing_grade_is_infrastructure_error(self):
        self.fixture()
        with patch.object(dec_bench, "command", return_value=CompletedProcess([], 1, "", "")):
            with self.assertRaisesRegex(RuntimeError, "produced no native grade"):
                dec_bench._evaluate("container", self.repo, "ingest", "base-rt", "model",
                                    self.out, self.out)

    def test_retired_redpanda_endpoint_is_updated_only_in_build_checkout(self):
        old = "https://dl.redpanda.com/repo-token/redpanda/cfg/setup/bash.deb.sh"
        template = f"RUN curl -1sLf '{old}' | bash\n"
        self._write("docker/base/Dockerfile", template)
        snapshot = self.root / "snapshot"
        dockerfile = snapshot / "docker/base/Dockerfile"
        dockerfile.parent.mkdir(parents=True)
        dockerfile.write_text(template)

        def execute(*args, **kwargs):
            if args[0] == "git":
                return CompletedProcess(args, 0, str(self.root), "")
            if args[:3] == ("docker", "image", "inspect"):
                return CompletedProcess(args, 1, "", "")
            self.assertEqual(args[:2], ("bash", "docker/build.sh"))
            self.assertEqual(kwargs["cwd"], snapshot)
            self.assertEqual(dockerfile.read_text(),
                             template.replace(old, dec_bench._REDPANDA_INSTALLER))
            return CompletedProcess(args, 0, "", "")

        with patch.object(dec_bench, "REPO", self.repo), patch.object(dec_bench, "command", execute):
            dec_bench._native_image(snapshot, "ingest", "base-rt", "git-test", self.out)
        self.assertEqual((self.repo / "docker/base/Dockerfile").read_text(), template)
