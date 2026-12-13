"""Run an ELT-Bench agent against an external benchmark's native grader."""

import argparse
import importlib
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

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
    if args.agent == "openhands" and argv is None and not (args.list_tasks or args.grade_prediction):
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
    output = ROOT / "runs" / args.benchmark / run_id
    output.mkdir(parents=True)
    revisions = {}
    for repo in (SOURCE / "ELT-Bench", adapter.REPO):
        revisions[repo.name] = command("git", "-C", repo, "rev-parse", "HEAD").stdout.strip()
    write_json(output / "manifest.json", {
        "benchmark": args.benchmark, "tasks": selected, "db": args.db,
        "requested_model": args.model, "source_revisions": revisions,
        "agent": args.agent, "agent_implementation": AGENTS[args.agent],
        "tinker_model": backend_model, "max_turns": args.max_turns, "max_tokens": args.max_tokens,
        "tinker_renderer": os.environ.get("ELT_EVAL_TINKER_RENDERER") if backend_model else None,
        "tinker_tokenizer_model": tinker_tokenizer_model(backend_model) if backend_model else None,
        "grading_mode": "saved_prediction" if args.grade_prediction else "deferred" if args.defer_grading else "native",
    })

    summary = []
    settings = AgentOptions(args.agent, args.max_turns, args.max_tokens)
    for task_id in selected:
        attempt = within(output, task_id)
        if attempt == output:
            raise ValueError("Invalid task ID")
        attempt.mkdir(parents=True)
        print(f"Running {args.benchmark}/{task_id}", flush=True)
        try:
            with agent_options(settings):
                if args.grade_prediction:
                    result = adapter.grade_saved(task_id, args.grade_prediction.expanduser(), attempt, args.db)
                elif args.defer_grading:
                    result = adapter.run(task_id, attempt, args.model, args.db, defer_grading=True)
                else:
                    result = adapter.run(task_id, attempt, args.model, args.db)
        except Exception:
            result = {"status": "error", "error": traceback.format_exc()}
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
