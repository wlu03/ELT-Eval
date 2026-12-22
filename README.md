# ELT-Eval

Run an agent on a data engineering task and check its work with the benchmark’s own grader.

The [offline checks](benchmarks/README.md) cover workspace isolation,
agent startup, SWE tool installation, scripted episodes, checkpoints and
token-for-token prompt replays.

## Layout

- `adapter/` holds benchmark adapters and workspace preparation.
- `agents/` holds the SDK, SWE and Tinker backends. It stays separate from the installed OpenAI `agents` package.
- `benchmarks/` contains offline checks and their recorded results.
- `configs/` contains the runtime Dockerfile and Python dependency lists.
- `tests/` contains the test suite.

Run commands from the repository root. `setup.sh` prepares `source/`, and
`run.py` uses `runner.py` to execute tasks and save results under `runs/`.

## 1. Install and list tasks

Use Python 3.11+ (3.12 recommended), Git and Docker. Install Git LFS first for data-eng-bench. From the repository root, run these commands.

```bash
docker info
bash setup.sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r configs/requirements.txt
python run.py --benchmark spider2-dbt --list-tasks
```

**Look for `airbnb001`.** This check needs no API key. Setup keeps existing checkouts in `source/`.

## 2. Choose a model

- **Tinker** — [Install the bridge and set `TINKER_API_KEY`](docs/tinker.md). Start with `--model smoke-qwen` for Qwen 3.5 4B.
- **OpenAI** — Set `OPENAI_API_KEY` in your shell and omit `--model smoke-qwen` below. Codex uses its default model. For a compatible endpoint, set `OPENAI_BASE_URL`.

## 3. Run one task

[Prepare one DuckDB benchmark](docs/reference.md#duckdb-setup), then run its matching line. These examples use Codex and may incur model charges.

```bash
python run.py --benchmark spider2-dbt --task airbnb001 --model smoke-qwen
python run.py --benchmark data-eng-bench --task dbt-fix-division-by-zero --model smoke-qwen
python run.py --benchmark ade-bench --task airbnb001 --model smoke-qwen
```

## 4. Check the score

Open `summary.json` in the printed results directory. **`evaluated` means grading finished.** Check the [native score](docs/reference.md#read-the-result) to see whether the task passed. For `error`, open `<task-id>/result.json`.

[Other benchmarks](docs/reference.md#other-benchmarks) · [Other agents](docs/reference.md#agents-and-models) · [Tests](docs/reference.md#verify-the-harness) · [Grading](docs/reference.md#how-grading-works)
