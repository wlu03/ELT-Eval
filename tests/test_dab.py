"""Unit contracts and opt-in DAB fixture/validator parity."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adapter import dab
from runner import command


class DABContracts(unittest.TestCase):
    def test_native_roster_and_unhinted_prompt(self):
        if not dab.REPO.is_dir():
            self.skipTest("DAB clone required")
        selected = dab.task_paths()
        self.assertIn("bookreview@query1", selected)
        self.assertIn("imdb@query10", selected)
        self.assertEqual(set(dab.tasks("native")), set(selected))
        self.assertEqual(dab.tasks("duckdb"), [])
        query = selected["bookreview@query1"]
        question = json.loads((query / "query.json").read_text())
        description = (query.parent / "db_description.txt").read_text()
        prompt = dab.prompt_for(query)
        self.assertEqual(prompt, f"QUERY:\n{question.strip()}\n\nDATABASE DESCRIPTION:\n{description.strip()}")

    def test_unresolved_lfs_file_stops_before_model_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            dataset = repo / "query_unavailable"
            dataset.mkdir()
            (dataset / "db_config.yaml").write_text(
                "db_clients:\n  data:\n    db_type: sqlite\n    db_path: missing.db\n"
            )
            (dataset / "db_description.txt").write_text("One table.")
            query = dataset / "query1"
            query.mkdir()
            for name in dab.TASK_FILES:
                (query / name).touch()
            (repo / "dataset_manifest.tsv").write_text(
                "query_unavailable/missing.db\tcheck\t2000\n"
            )
            (dataset / "missing.db").write_text(
                "version https://git-lfs.github.com/spec/v1\noid sha256:fixture\nsize 2000\n"
            )
            with patch.object(dab, "REPO", repo), patch.object(dab, "run_agent") as agent:
                self.assertEqual(dab.tasks("native"), ["unavailable@query1"])
                with self.assertRaisesRegex(FileNotFoundError, "download.sh"):
                    dab.run("unavailable@query1", repo / "run", "unused", "native")
                agent.assert_not_called()


@unittest.skipUnless(os.environ.get("ELT_EVAL_DAB_TESTS") == "1",
                     "Set ELT_EVAL_DAB_TESTS=1 with installed bookreview fixtures and Docker")
class DABNativeParity(unittest.TestCase):
    def test_bookreview_stores_and_native_validator(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            store_checks = []

            def submit(answer):
                def run_agent(name, prompt, workdir, output, model, **kwargs):
                    self.assertEqual(workdir, "/workspace")
                    self.assertIn("QUERY:", prompt)
                    self.assertIn("DATABASE DESCRIPTION:", prompt)
                    tool = ("docker", "exec", name, "python", "/opt/dab/query.py")
                    pg = json.loads(command(*tool, "list_db", "books_database", timeout=30).stdout)
                    sqlite = json.loads(command(*tool, "list_db", "review_database", timeout=30).stdout)
                    self.assertEqual(pg["result"], ["books_info"])
                    self.assertEqual(sqlite["result"], ["review"])
                    self.assertTrue(json.loads(command(
                        *tool, "query_db", "books_database", "SELECT count(*) FROM books_info",
                        timeout=30,
                    ).stdout)["success"])
                    mutation = command(*tool, "query_db", "books_database",
                                       "CREATE TABLE public.probe (n integer)", check=False, timeout=30)
                    self.assertFalse(json.loads(mutation.stdout)["success"])
                    command("docker", "exec", name, "sh", "-c",
                            "test ! -e /grade && test ! -e /data/query_dataset/books_info.sql",
                            timeout=30)
                    store_checks.append((pg, sqlite))
                    (output / "submission/answer.txt").write_text(answer)
                    return {"finished": True}

                return run_agent

            for label, text, valid in (("reference", "2020s", True), ("incorrect", "1980s", False)):
                attempt = root / label
                attempt.mkdir()
                with patch.object(dab, "run_agent", submit(text)):
                    result = dab.run("bookreview@query1", attempt, "fixture", "native")
                self.assertEqual(result["status"], "evaluated")
                self.assertEqual(result["native_dataset"], "bookreview")
                self.assertEqual(result["native_query"], "query1")
                native = result["native_result"]
                self.assertEqual(native["llm_answer"], text)
                self.assertIs(native["is_valid"], valid)
                self.assertEqual(json.loads((attempt / "native.json").read_text()), native)
            self.assertEqual(len(store_checks), 2)
