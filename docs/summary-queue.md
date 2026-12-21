# DuckDB queue with summarization enabled

**Check the queue without launching a task.** Use the Python 3.12 environment with ELT-Eval and ADE installed, from the checkout recorded in the manifest.

```bash
cd /mydata/ELT-Eval-summary-queue
~/elt-venv/bin/python -B evaluation_queue.py status
```

The shared run directory resolves to `/mydata/ELT-Eval/runs/summarization-on/`. The three suites use one repeat of the same task roster for each harness.

| Suite | DuckDB tasks | Jobs across 11 harnesses |
|---|---:|---:|
| ADE-Bench | 60 | 660 |
| Data-Eng-Bench | 103 | 1,133 |
| Spider 2.0-DBT | 68 | 748 |
| **Total** | **231** | **2,541** |

## What runs

1. The existing ELT-Eval adapters provide the instructions, environment and native grading. The agent roster is `codex`, `swe`, `claude`, `openhands`, `spider`, `pi`, `mini-swe`, `opencode`, `codex-cli`, `deep-agents` and `minimax-code`.
2. The four existing SDK integrations use the shared inference bridge. Spider uses the study PromptAgent, the project container and its terminal answer. The other six clients run from temporary copies staged in that project's Docker container. These clients use a loopback relay and report the Spider filename through `/tmp/elt-eval-answer`. Their original SDK exit policies apply. This queue is separate from the paired finish-rule pilot.
3. The shared Tinker gateway selects Inkling 2 Mini, TML v0, a 65,536-token window, a 10,240-token generation limit and 100 agent requests. ELT-Eval's temperature is 0.0. The benchmark sets its execution deadline. Each agent keeps its own native tool limits. The queue does not supply Snowflake credentials or select a cloud database.
4. The gateway checks the rendered input before sampling. Above 47,001 tokens, it asks the same model to summarize older visible interaction groups in chunks with up to 2,048 generated tokens per summary. It protects the opening instructions, task and tool definitions, retains recent action groups where possible, and reuses a summary only for a matching prefix. It fails on an empty or invalid summary or a remaining over-budget prompt. The queue also restores native compaction where supported, including Pi, OpenCode, Deep Agents, Codex CLI and MiniMax. Native pruning can occur before the gateway sees the request.
5. The gateway writes observable incoming and active messages, summaries and responses to `summary_trace.jsonl` per attempt. `model_usage.jsonl` separates shared summary calls from ordinary client requests. An SDK's own auxiliary calls appear as client requests and can consume the turn budget. Native pruning and formatting limit what can be observed. A short trajectory can finish with zero summaries.

## Worker storage

**Keep the data disk mounted before dispatch.** The queue uses the resolved runs directory. On this host that puts working data under `/mydata/ELT-Eval/runs/.worker-storage/` and retained submissions under `/mydata/ELT-Eval/runs/<benchmark>/`. The launcher checks the data filesystem and the existing local `python:3.11-slim` cleanup image before claiming a job. It refuses to fall back to the system disk.

| Suite | Temporary Docker mounts on the data volume |
|---|---|
| ADE-Bench | `/app`, `/seeds`, `/tmp` |
| Data-Eng-Bench | Separate agent and grader mounts for `/app` and `/tmp` |
| Spider 2.0-DBT | `/tmp` plus the existing submission directory mounted at `/workspace` for the agent |

Each container receives fresh local Docker volumes backed by private per-worker directories. Docker seeds them with the original image files. The Data-Eng grader starts with an empty application directory and imports the saved submission, including deletions. The agent's temporary files stay separate. The host process uses the data volume for temporary files as well.

Docker images, build cache and other writable layers still use system storage. Monitor both filesystems with `df -h / /mydata`. Data-Eng retains its requested container storage option. That option does not enforce a quota on a mounted directory, so the reported overall enforcement is unknown. Check free space and I/O pressure before raising concurrency.

Worker shutdown releases the volumes before clearing their private directories. After a hard crash, inspect only volumes listed by `docker volume ls --filter label=elt.eval.scratch=true`. Check the backing path with `docker volume inspect` and confirm no container still uses it before cleanup. Never remove the entire storage directory during a run.

## Queue operations

- `evaluation_queue.py create` creates a fresh queue once. It rejects an existing directory. The seeded order is frozen in `jobs.jsonl`, with a SHA-256 digest in `manifest.json`. SQLite stores each job's mutable state.
- `evaluation_queue.py status` refreshes `status.json` and `requirements.json` from the SQLite records and required files. An asset check alone does not establish that an image builds, quota is enforced, the API works or the grader passes.
- Only `evaluation_queue.py dispatch-one` claims a real job. It checks repository revisions, credentials, Docker availability, the queue digest and the exact DuckDB arguments. It reserves one eligible job in a transaction and skips jobs with missing files. There is no background consumer. Each invocation exits after one attempt and never reclaims a previous attempt.
- The attempt ID identifies the log under `dispatch/` and the new output under `runs/<benchmark>/summary-<id>/`. A graded task failure is a completed evaluation. An infrastructure error is retained. A killed worker can leave a running row for manual reconciliation. Preserve the attempt directory before any recovery.

## Local validation

Use the repository's unit tests and `verify_queue_clients.py` for synthetic checks. The latter requires Docker access, the study's renderer cache and Python environments, and the pinned local client images. It uses a disposable task-free DuckDB container and deterministic bridge responses. SWE downloads pinned lint wheels if absent. There is no benchmark request or real inference in this test. A live model preflight and native grader checks remain separate work before scaling up.

```bash
~/elt-venv/bin/python -B -m unittest discover -s tests -p 'test_*.py'
PYTHONPATH=/mydata/ELT-Environment/src /mydata/ELT-Environment/.venv/bin/python -B verify_queue_clients.py
```
