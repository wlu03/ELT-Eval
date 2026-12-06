"""Astronomer adapter contracts and an opt-in native Docker replay."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from adapter import astronomer_de_bench as de_bench
from runner import command, native_functions

TRD_318 = "task-copperline-05d907"
HAS_REPO = (de_bench.REPO / "src/de_bench/tasks.py").is_file()


@unittest.skipUnless(HAS_REPO, "Run setup.sh to clone Astronomer de-bench")
class AstronomerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.native = de_bench._native_tasks(de_bench.REPO)
        self.task = next(t for t in self.native.load_tasks(root=de_bench.REPO) if t.id == TRD_318)

    def test_discovery_matches_upstream_ready_ids(self):
        expected = [task.id for task in self.native.load_tasks(root=de_bench.REPO)]
        self.assertEqual(de_bench.tasks("duckdb"), expected)
        self.assertIn(TRD_318, expected)
        self.assertTrue(any(task_id.startswith("task-upgrade-v2-") for task_id in expected))
        self.assertEqual(de_bench.tasks("snowflake"), [])

    def test_solver_never_mounts_oracle_and_score_is_native(self):
        mounts_by_name = {}
        native_score = {"score_outcome": "scored", "pass": False, "checks": {"example": {"passed": False}}}

        @contextmanager
        def container(image, workdir, mounts, env=None, limits=()):
            name = str(len(mounts_by_name))
            mounts_by_name[name] = {target: source for source, target, _ in mounts}
            yield name

        def docker(*args, **kwargs):
            if args[1] == "cp":
                Path(args[-1]).write_bytes(b"diff --git a/a b/a\n")
            elif args[-1] == de_bench.PREPARE_WORKSPACE:
                mounts = mounts_by_name[args[2]]
                state = {"env": {}, "mounts": {}, "baseline": "sha", "live_env": None}
                (mounts["/runtime"] / "state.json").write_text(json.dumps(state))
                self.assertFalse((mounts["/inputs"] / "oracle_tar").exists())
            elif args[-1] == de_bench.SCORE_WORKSPACE:
                inputs = mounts_by_name[args[3]]["/inputs"]
                self.assertEqual(kwargs["input"], "{}")
                self.assertTrue((inputs / "oracle_tar").is_file())
                self.assertTrue((inputs / "verifier_tar").is_file())
                return subprocess.CompletedProcess(
                    args, 0, de_bench.RESULT_PREFIX + json.dumps(native_score), ""
                )
            return subprocess.CompletedProcess(args, 0, "", "")

        def solve(name, prompt, workdir, output, model, **kwargs):
            self.assertEqual(set(mounts_by_name[name]), {"/work"})
            self.assertEqual(prompt, self.task.prompt)
            self.assertEqual(workdir, "/work")
            self.assertEqual(model, "fixture-model")
            self.assertEqual(kwargs["timeout"], self.task.max_wall_seconds)
            self.assertIn("/work/dbt", kwargs["protected"])
            self.assertTrue(kwargs["extra_instructions"].startswith(self.native.system_prompt(self.task)))
            return {"finished": True}

        with patch.object(de_bench, "_build_runtime", return_value="image"), \
                patch.object(de_bench, "container", container), \
                patch.object(de_bench, "command", docker), \
                patch.object(de_bench, "run_agent", solve):
            result = de_bench.run(TRD_318, self.root, "fixture-model", "duckdb")
        self.assertEqual(result, {"status": "evaluated", "agent_finished": True,
                                  "native_result": native_score})

    @unittest.skipUnless(os.getenv("ELT_EVAL_DOCKER_TESTS") == "1", "Opt in to native Docker tests")
    def test_native_copperline_baseline_fails_and_reference_passes(self):
        self.assert_native_replay(self.task, "pytest_verifier")

    @unittest.skipUnless(os.getenv("ELT_EVAL_DOCKER_TESTS") == "1", "Opt in to native Docker tests")
    def test_native_upgrade_baseline_fails_and_reference_passes(self):
        task = de_bench._ready_tasks(de_bench.REPO)["task-upgrade-v2-5d1a92"]
        self.assert_native_replay(task, "scoring_primitive")

    def assert_native_replay(self, task, check_kind):
        native_patch = native_functions(
            de_bench.REPO / "src/de_bench/cli.py", {"_solution_patch"},
            {"workspace_tar": self.native.workspace_tar, "Path": Path, "subprocess": subprocess, "shutil": shutil},
        )["_solution_patch"]
        baseline = (b"diff --git a/NOTES.txt b/NOTES.txt\nnew file mode 100644\n"
                    b"--- /dev/null\n+++ b/NOTES.txt\n@@ -0,0 +1 @@\n+reviewed\n")
        for label, diff, passed in (("baseline", baseline, False),
                                    ("reference", native_patch(task), True)):
            with self.subTest(label=label):
                output = self.root / label
                output.mkdir()
                file = output / "test.patch"
                file.write_bytes(diff)

                def apply_fixture(name, *args, **kwargs):
                    command("docker", "cp", file, f"{name}:/tmp/test.patch", timeout=60)
                    command("docker", "exec", name, "git", "apply", "--binary", "/tmp/test.patch",
                            timeout=60)
                    return {"finished": True}

                with patch.object(de_bench, "run_agent", apply_fixture):
                    try:
                        result = de_bench.run(task.id, output, "fixture-model", "duckdb")
                    except RuntimeError as exc:
                        logs = "\n".join(p.read_text()[-2000:] for p in output.glob("*.log"))
                        self.fail(f"{exc}\n{logs}")
                score = result["native_result"]
                self.assertEqual(score["pass"], passed, score)
                matching = [check for name, check in score["checks"].items() if name.startswith(check_kind)]
                self.assertTrue(matching, score)
                self.assertEqual(matching[0]["passed"], passed, score)
