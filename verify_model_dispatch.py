"""Check CLI manifests and unique paths in a temp directory. No containers or inference."""

import importlib
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import model_queue_config as c
import run


def main():
    jobs = c.matrix()
    c.validate_plan(jobs)
    assert len(jobs) == 720
    assert {j["harness"] for j in jobs} == {"deep-agents", "pi", "codex-cli"}
    assert {(j["arm"], j["max_turns"], j["summarization"], j["explicit_finish"]) for j in jobs} == {
        ("original", 300, "native", False)
    }
    assert sum(j["source"] is not None for j in jobs) == 120
    sample = next(j for j in jobs if not j["source"])
    for change in (dict(arm="pilot1"), dict(arm="pilot2"), dict(max_turns=100),
                   dict(summarization="on"), dict(summarization="off"),
                   dict(explicit_finish=True), dict(harness="mini-swe")):
        try:
            c.launch({**sample, **change}, c.RUNS / ".worker-storage")
        except ValueError:
            continue
        raise AssertionError(f"Out-of-scope dispatch allowed: {change}")
    seen = set()
    with (
        TemporaryDirectory() as folder,
        patch.object(c, "OUT", Path(folder)),
        open(os.devnull, "w") as sink,
    ):
        for j in jobs:
            if j["source"]:
                try:
                    c.launch(j, Path(folder))
                except ValueError:
                    continue
                raise AssertionError("New Mini dispatch allowed")
            if j["benchmark"] == "elt-bench":
                continue
            key = tuple(
                j[k] for k in ("model_id", "max_turns", "benchmark", "harness", "arm")
            )
            if key in seen:
                continue
            seen.add(key)
            argv, env, _ = c.launch(j, Path(folder))
            adapter = importlib.import_module(run.ADAPTERS[j["benchmark"]])
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(
                    adapter, "run", return_value={"status": "evaluated"}
                ) as mock_run,
                patch.object(run, "command") as command,
                redirect_stdout(sink),
            ):
                command.return_value.stdout = "fixture"
                assert run.main(argv[argv.index("run.py") + 1 :]) == 0
                mock_run.assert_called_once()
            out = c.location(j)
            settings = json.loads((out.parent / "manifest.json").read_text())
            assert (out / "result.json").is_file()
            assert settings["tinker_model"] == j["checkpoint"]
            assert settings["tinker_renderer"] == j["renderer"]
            assert (
                settings["agent"] == j["harness"]
                and settings["max_turns"] == j["max_turns"]
            )
            assert (
                settings["agent_temperature"] == 1 and settings["max_tokens"] == 10240
            )
            assert settings["explicit_finish"] == j["explicit_finish"]
            assert settings["summarization"] == j["summarization"]
            assert settings["grading_mode"] == "native"
    assert len(seen) == 45
    print(
        "Verified",
        len(seen),
        "external CLI configurations with mock adapter and 120 Mini dispatch refusals",
    )


if __name__ == "__main__":
    main()
