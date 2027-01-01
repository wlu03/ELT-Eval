"""Fixed identity, file layout and command construction for the six-model comparison."""

import json
from functools import cache
import random

import elt_suite
import evaluation_queue as eq

RUNS = (eq.ROOT / "runs").resolve()
EXPERIMENT = "experiment-0.3"
OUT = RUNS / EXPERIMENT
CTRL = OUT / "control"
DB = OUT / "jobs.sqlite3"
SOURCES = {"300-main": RUNS / "experiment-0.2"}
MINI = "inkling-2-mini"
HARNESSES = ("deep-agents", "pi", "codex-cli")
ARM = "original"
LIMITS = (300,)
SEED = 42


@cache
def model_catalog():
    """Load the companion catalog when planning or verifying an actual queue."""
    return json.loads((elt_suite.ENV / "pilot/model_catalog.json").read_text())


def location(j):
    return (
        OUT
        / "trajectories"
        / j["model_id"]
        / str(j["max_turns"])
        / j["arm"]
        / j["benchmark"]
        / j["harness"]
        / (j["task"] + "-repeat-01")
        / j["task"]
    )


def matrix():
    from comparison_queue import matrix as parent

    # Keep the scheduled positions of Pi and Codex CLI. Look up fresh
    # Deep Agents commands for the former mini-SWE positions.
    roster = parent()
    replacements = {
        (b["arm"], b["benchmark"], b["task"]): b
        for b in roster if b["harness"] == "deep-agents"
    }
    bases = [
        replacements[b["arm"], b["benchmark"], b["task"]]
        if b["harness"] == "mini-swe" else b
        for b in roster if b["harness"] in ("mini-swe", "pi", "codex-cli")
    ]
    jobs = []
    rng = random.Random(SEED)
    # Draw in the original 0.3 order before selecting the requested subset.
    # This keeps the order of the pending jobs identical to the archived plan.
    models = model_catalog()
    historical_pairs = [(tag, n) for tag in models for n in (100, 300)]
    rng.shuffle(bases)
    for b in bases:
        for tag, limit in rng.sample(historical_pairs, len(historical_pairs)):
            if b["arm"] != ARM or limit not in LIMITS:
                continue
            checkpoint, renderer = models[tag]
            native = b["benchmark"] == "elt-bench"
            src = "300-main" if tag == MINI else None
            args = list(b["argv"])
            args[args.index("--max-turns") + 1] = str(limit)
            if native:
                args.extend(["--model", tag])
            else:
                args[args.index("--model") + 1] = "tinker:" + checkpoint
            j = dict(
                b,
                model_id=tag,
                checkpoint=checkpoint,
                renderer=renderer,
                max_turns=limit,
                key=f"{tag}/{limit}/" + b["key"],
                source=src,
                source_key=b["key"] if src else None,
                argv=None if src else args,
            )
            jobs.append(j)
    if (
        len(jobs) != 720
        or len({j["key"] for j in jobs}) != len(jobs)
        or len({location(j) for j in jobs}) != len(jobs)
    ):
        raise ValueError("Duplicate or missing combination")
    return jobs


def launch(j, storage):
    if (
        j["arm"] != ARM
        or j["max_turns"] not in LIMITS
        or j["summarization"] != "native"
        or j["explicit_finish"]
        or j["harness"] not in HARNESSES
    ):
        raise ValueError("Experiment 0.3 requires Original at 300 calls")
    if j["source"] or j["model_id"] == MINI:
        raise ValueError("The Mini cohort is read-only")
    if j["benchmark"] == "elt-bench":
        cmd, env = elt_suite.launch(j, location(j))
        return cmd, env, elt_suite.ENV
    cmd, env = eq.launch_command(j, j["task"] + "-repeat-01", storage)
    env.update(
        ELT_MODEL_TAG=j["model_id"],
        ELT_COMPARE_ARM=j["arm"],
        ELT_EVAL_TINKER_RENDERER=j["renderer"],
        ELT_EVAL_TINKER_DEPS=str(eq.ROOT / ".state/qwen"),
        HF_HOME=str(eq.ROOT / ".state/hf"),
        HF_HUB_OFFLINE="1",
    )
    return cmd, env, eq.ROOT


def validate_plan(jobs):
    from itertools import product

    from comparison_policy import ARMS
    from comparison_queue import selections
    from tinker_backend import tinker_model

    tasks = {(suite, t) for suite, ts in selections()["tasks"].items() for t in ts}
    expected = set(product(model_catalog(), LIMITS, [ARM], HARNESSES, tasks))
    for j in jobs:
        ident = (
            j["model_id"],
            j["max_turns"],
            j["arm"],
            j["harness"],
            (j["benchmark"], j["task"]),
        )
        expected.remove(ident)
        if (
            j["db"] != "duckdb"
            or j["explicit_finish"] != (j["arm"] == "pilot2")
            or j["summarization"] != ARMS[j["arm"]]
            or j["repeat"] != 1
        ):
            raise ValueError(ident)
        if j["source"]:
            assert j["argv"] is None and j["model_id"] == MINI and j["source"] == "300-main"
            continue
        cmd, env, cwd = launch(j, RUNS / ".worker-storage")

        def opt(flag, cmd=cmd):
            assert cmd.count(flag) == 1
            return cmd[cmd.index(flag) + 1]

        assert opt("--agent") == j["harness"] and opt("--task") == j["task"]
        assert (
            int(opt("--max-turns")) == j["max_turns"]
            and opt("--summarization") == ARMS[j["arm"]]
        )
        if j["benchmark"] == "elt-bench":
            assert opt("--arm") == j["arm"] and opt("--output") == str(location(j))
            assert opt("--model") == j["model_id"] and cwd == elt_suite.ENV
        else:
            assert tinker_model(opt("--model")) == j["checkpoint"]
            assert (
                env["ELT_MODEL_TAG"] == j["model_id"]
                and env["ELT_EVAL_TINKER_RENDERER"] == j["renderer"]
            )
            assert (
                env["ELT_COMPARE_ARM"] == j["arm"] and int(opt("--max-tokens")) == 10240
            )
    if expected:
        raise ValueError("Missing combinations")
