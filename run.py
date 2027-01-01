"""Run an ELT-Bench agent against an external benchmark's native grader."""

import argparse
import json
import importlib
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import repair_policy
from worker_storage import STORAGE_ENV, lifecycle_warnings
from runner import AGENTS, ROOT, SOURCE, AgentOptions, agent_options, command, within, write_json
from tinker_backend import tinker_model, tinker_tokenizer_model

ADAPTERS = {
    "spider2-dbt": "adapter.spider2_dbt",
    "dacomp-de": "adapter.dacomp_de",
    "data-eng-bench": "adapter.data_eng_bench",
    "ade-bench": "adapter.ade_bench",
    "astronomer-de-bench": "adapter.astronomer_de_bench",
    "dec-bench": "adapter.dec_bench",
    "dataclaw-eval": "adapter.dataclaw_eval",
    "bird-critic": "adapter.bird_critic_pg",
    "pipelinebench": "adapter.pipelinebench",
    "dab": "adapter.dab",
    "coda-bench": "adapter.coda_bench",
    "spider2-v": "adapter.spider2_v",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=ADAPTERS, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--task", help="Original task ID, or taskall.")
    selection.add_argument("--list-tasks", action="store_true", help="Print task IDs without running an agent.")
    parser.add_argument("--summarization", choices=("native","on","off"), default="native")
    parser.add_argument("--agent", choices=AGENTS, default="codex")
    parser.add_argument("--model", help="Provider model, tinker:BASE_MODEL, inkling-mini, or smoke-qwen.")
    parser.add_argument("--db", choices=["duckdb", "snowflake", "postgresql", "native"],
                        help="Use the adapter's default backend when omitted.")
    parser.add_argument("--max-turns", type=int, help="Override the agent's default turn budget.")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Maximum tokens per Tinker sample.")
    grading = parser.add_mutually_exclusive_group()
    grading.add_argument("--defer-grading", action="store_true",
                         help="Save BIRD-CRITIC SQL using public inputs and wait for gold.")
    grading.add_argument("--grade-prediction", type=Path,
                         help="Grade a saved BIRD-CRITIC prediction without sampling.")
    args = parser.parse_args(argv)
    # Pilot 1 already injects its pinned SDK in the queue worker process.
    if (args.agent == "openhands" and argv is None and os.getenv("ELT_EVAL_PROFILE") != "pilot1"
            and not (args.list_tasks or args.grade_prediction)):
        python = ROOT / ".venv-openhands/bin/python"
        if python.is_file() and Path(sys.prefix).resolve() != python.parents[1].resolve():
            os.execv(python, [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    if (args.defer_grading or args.grade_prediction) and (args.benchmark != "bird-critic" or args.list_tasks):
        parser.error("Deferred grading and saved predictions require a BIRD-CRITIC task run.")
    if args.grade_prediction and args.task == "taskall":
        parser.error("A saved prediction grades one selected task.")
    if (args.max_turns is not None and args.max_turns < 1) or not 0 < args.max_tokens < 65536:
        parser.error("Expected positive turn and token budgets, with max-tokens below 65536.")
    try:
        adapter = importlib.import_module(ADAPTERS[args.benchmark])
        args.db = args.db or getattr(adapter, "DEFAULT_DB", "duckdb")
        available = adapter.tasks(args.db)
        backend_model = tinker_model(args.model)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    if not available:
        parser.error("No supported tasks found. Check the backend and benchmark setup.")
    from runner import EXTRA
    if args.agent in EXTRA and (args.db!="duckdb" or args.benchmark not in {"ade-bench","data-eng-bench","spider2-dbt"}):
        parser.error("Additional adapters are limited to the three DuckDB suites")
    arm = os.getenv("ELT_COMPARE_ARM")
    modes = ("on", "off")
    if arm:
        from comparison_policy import validate
        validate(arm, args.summarization)
        modes = (args.summarization,)
        if not os.getenv("ELT_EVAL_QUEUE_ATTEMPT") or not backend_model:
            parser.error("Comparison requires a queued Tinker run")
    if args.agent in EXTRA and not args.list_tasks and (not backend_model or args.summarization not in modes):
        parser.error("These adapters require explicit context settings and a Tinker checkpoint")
    if args.summarization in ("on","off") and not backend_model:
        parser.error("Shared summarization requires the Tinker model bridge")
    os.environ["ELT_EVAL_SUMMARY"]=args.summarization
    if args.list_tasks:
        print("\n".join(available))
        return 0
    if args.task == "taskall":
        selected = available
    elif args.task in available:
        selected = [args.task]
    else:
        parser.error(f"Unknown task or unsupported backend: {args.task} ({args.db})")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    queue_id = os.environ.get("ELT_EVAL_QUEUE_ATTEMPT")
    if queue_id is not None:
        if args.summarization not in modes or args.db != "duckdb" or len(selected) != 1:
            parser.error("Queue attempts require a single DuckDB task with explicit context settings")
        run_id = within(ROOT / "runs" / args.benchmark, queue_id).name
    output = ROOT / "runs" / args.benchmark / run_id
    tag = os.environ.get("ELT_MODEL_TAG")
    if arm and tag is None:
        from comparison_queue import OUT
        output = OUT / "trajectories" / arm / args.benchmark / args.agent / run_id
    elif arm:
        from model_queue_config import OUT, MINI, model_catalog
        models = model_catalog()
        if tag not in models or tag == MINI or args.max_turns not in (100, 300):
            parser.error("Expected an approved model and call budget")
        if (backend_model, os.environ.get("ELT_EVAL_TINKER_RENDERER")) != tuple(models[tag]):
            parser.error("Checkpoint/renderer mismatch")
        output = OUT / "trajectories" / tag / str(args.max_turns) / arm / args.benchmark / args.agent / run_id
    output.mkdir(parents=True)
    revisions = {}
    for repo in (SOURCE / "ELT-Bench", adapter.REPO):
        revisions[repo.name] = command("git", "-C", repo, "rev-parse", "HEAD").stdout.strip()
    flags = (adapter.asset_flags(selected[0]) if queue_id and args.benchmark == "spider2-dbt"
             and args.db == "duckdb" else {})
    if arm and args.benchmark == "spider2-dbt" and selected == ["chinook001"]:
        flags["invalid_reference"] = "Gold equals starter and lacks dim_customer, fct_invoice and obt_invoice"
    write_json(output / "manifest.json", {
        **({"comparison_arm": arm, "explicit_finish": arm == "pilot2"} if arm else {}),
        "benchmark": args.benchmark, "tasks": selected, "db": args.db,
        "worker_storage": os.environ.get(STORAGE_ENV),
        "profile": os.environ.get("ELT_EVAL_PROFILE"),
        "repairs": repair_policy.VERSION if repair_policy.enabled() else None,
        "ade_min_test_seconds": repair_policy.ADE_MIN_TEST_SECONDS if (
            repair_policy.enabled() and args.benchmark == "ade-bench") else None,
        "verifier_env": (adapter.verifier_env(selected[0], args.db)
                         if args.benchmark == "data-eng-bench" and len(selected) == 1 else {}),
        "agent_temperature": 1.0 if os.getenv("ELT_EVAL_PROFILE") == "pilot1" else 0.0,
        "agent_timeout_s": 7200 if os.getenv("ELT_EVAL_PROFILE") == "pilot1" else None,
        "summarization": args.summarization, "requested_model": args.model, "source_revisions": revisions,
        "agent": args.agent, "agent_implementation": AGENTS[args.agent],
        "tinker_model": backend_model, "max_turns": args.max_turns, "max_tokens": args.max_tokens,
        "tinker_renderer": os.environ.get("ELT_EVAL_TINKER_RENDERER") if backend_model else None,
        "tinker_tokenizer_model": tinker_tokenizer_model(backend_model) if backend_model else None,
        "asset_flags": flags,
        "grading_mode": "unavailable" if "missing_input" in flags else "deferred" if flags else "saved_prediction" if args.grade_prediction else "deferred" if args.defer_grading else "native",
    })

    summary = []
    settings = AgentOptions(args.agent, args.max_turns, args.max_tokens)
    for task_id in selected:
        attempt = within(output, task_id)
        if attempt == output:
            raise ValueError("Invalid task ID")
        attempt.mkdir(parents=True)
        if repair_policy.enabled():
            os.environ["ELT_EVAL_LIFECYCLE"] = str(attempt / "lifecycle.jsonl")
        if flags:
            write_json(attempt / "asset_flags.json", flags)
        print(f"Running {args.benchmark}/{task_id}", flush=True)
        try:
            with agent_options(settings):
                if args.grade_prediction:
                    result = adapter.grade_saved(task_id, args.grade_prediction.expanduser(), attempt, args.db)
                elif flags:
                    result = adapter.run(task_id, attempt, args.model, args.db, initial_flags=flags)
                elif args.defer_grading:
                    result = adapter.run(task_id, attempt, args.model, args.db, defer_grading=True)
                else:
                    result = adapter.run(task_id, attempt, args.model, args.db)
        except Exception:
            result = {"status": "error", "error": traceback.format_exc()}
        if flags:
            result.update(asset_flags=flags, score=None, native_result=None,
                          grading_status="unavailable" if "missing_input" in flags else "deferred")
        if repair_policy.enabled():
            result["repairs"] = repair_policy.VERSION
            warnings = lifecycle_warnings(attempt / "lifecycle.jsonl")
            if warnings:
                result["lifecycle_warnings"] = warnings
        result.update(benchmark=args.benchmark, task_id=task_id, db=args.db)
        write_json(attempt / "result.json", result)
        summary.append(result)
        write_json(output / "summary.json", summary)
        print(f"{task_id}: {result['status']}", flush=True)
        if result["status"] == "error":
            print(result.get("error", "Native harness error; see result.json."), flush=True)
    print(f"Results: {output}")
    # Native task failures are valid evaluations; infrastructure failures are not.
    return int(any(result["status"] == "error" for result in summary))


if __name__ == "__main__":
    raise SystemExit(main())
