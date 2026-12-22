# ELT-Eval reference

[Quickstart](../README.md) · [Tinker setup](tinker.md)

Run commands from the ELT-Eval root.

## DuckDB setup

Choose **one** row and expand its setup instructions below. Run all commands from the ELT-Eval root.

| Benchmark | Example task | Goal |
| --- | --- | --- |
| `spider2-dbt` | `airbnb001` | Build dbt transformations |
| `data-eng-bench` | `dbt-fix-division-by-zero` | Repair a customer metrics model |
| `ade-bench` | `airbnb001` | Replace deprecated dbt macros |

<details>
<summary>Spider 2.0-DBT · Install starting databases and gold files</summary>

1. Download `DBT_start_db.zip` and `dbt_gold.zip` using the [Spider instructions](https://github.com/xlang-ai/Spider2/tree/main/spider2-dbt).
2. Put both archives in `source/Spider2/spider2-dbt/`.
3. Run the setup command below. **Back up edited databases first.** The upstream script replaces existing DuckDB files in the example and gold directories.

```bash
(cd source/Spider2/spider2-dbt && python setup.py)
```

</details>

<details>
<summary>Snowflake Labs data-eng-bench · Build the DuckDB image</summary>

1. Fetch the database with Git LFS.
2. Build the [upstream base image](https://github.com/Snowflake-Labs/data-eng-bench#quickstart). The first build took about 35 minutes on our test host.

```bash
git -C source/data-eng-bench lfs pull
docker build -t ghcr.io/snowflake-labs/data-eng-bench-base:1.0.0 source/data-eng-bench/base-image
```

ELT-Eval builds the task image automatically. DuckDB runs locally without Snowflake credentials.

For data-eng-bench DuckDB, Docker must support writable layer quotas (`--storage-opt size`). On a daemon without quota support, set `ELT_EVAL_ALLOW_UNLIMITED_STORAGE=1` to waive this limit. Results record whether Docker enforced it.

</details>

<details>
<summary>ADE-Bench · Download the Airbnb database</summary>

Install Docker Compose v2 and the GitHub CLI. Download the [shared database](https://github.com/dbt-labs/ade-bench#4-download-the-shared-duckdb-databases) for this example.

```bash
docker compose version
gh release download databases --repo dbt-labs/ade-bench --pattern airbnb.duckdb --dir source/ade-bench/shared/databases/duckdb
```

For all databases, use `--pattern '*.duckdb' --skip-existing` in place of `--pattern airbnb.duckdb`. ADE selects ready tasks with a `base` prompt and a dbt variant for your database.

If the grader reports `test_timeout` during setup, prefix the run command with `DEFAULT_TEST_TIMEOUT_SEC=180`. This raises the default test limit from 30 seconds to 3 minutes.

</details>

## Read the result

Open the directory printed after `Results:`. Start with `summary.json`.

| Status | What to check |
| --- | --- |
| `evaluated` | The grader finished. Check the score below to see whether the submission passed. |
| `error` | Open `<task-id>/result.json` for the setup, agent or grader error. |
| `awaiting_gold` | [Grade the saved BIRD-CRITIC prediction](#bird-critic-deferred-grading) when you have the gold data. |

**Find the score** in `runs/<benchmark>/<run-id>/<task-id>/result.json`.

| Benchmark | Field | Pass |
| --- | --- | --- |
| Spider 2.0-DBT | `native_result.score` | `1` |
| data-eng-bench | `native_reward` | `1` |
| ADE-Bench | `native_result.results[0].is_resolved` | `true` |

Each benchmark keeps its own scoring scale. A run can exit with code 0 even if the submission failed. Check `manifest.json` for the agent, requested model and upstream revisions.

## More ways to run

**Run a full suite.** Check the task list first. `taskall` runs every discovered task sequentially, saves each result and continues after errors.

```bash
python run.py --benchmark spider2-dbt --list-tasks
python run.py --benchmark spider2-dbt --task taskall
```

**Use Snowflake with data-eng-bench or ADE-Bench.** Complete the upstream Snowflake setup and export the required `SNOWFLAKE_*` credentials. Each task creates a fresh database. Check the upstream cleanup rules and costs, especially for ADE, which retains trial resources.

```bash
python run.py --benchmark data-eng-bench --task dbt-fix-division-by-zero --db snowflake
```

## Other benchmarks

Use the ID in each heading with `--benchmark`. Expand the benchmark you need.

### Engineering and analytics

<details>
<summary>dacomp-de · DAComp-DE</summary>

Follow [DAComp's download instructions](https://github.com/ByteDance-Seed/DAComp/tree/main/dacomp-de) for the English tasks and evaluation gold. Extract into `source/DAComp/dacomp-de/tasks/<original-task-id>/` and `evaluation_suite/gold/<config-id>/`. DE-Arch is outside this adapter's scope.

```bash
python run.py --benchmark dacomp-de --task YOUR_ORIGINAL_TASK_ID --model PROVIDER_MODEL
```

DAComp grades against its published DuckDB snapshots. The reference SQL for `dacomp-de-evol-001` uses `CURRENT_DATE` and `CURRENT_TIMESTAMP`. On 2026-12-01, the stock evaluator and the adapter both scored a rebuild of the published solution 5.9/100 against the 2025-11-11 snapshot.

</details>

<details>
<summary>astronomer-de-bench · Astronomer de-bench</summary>

The adapter builds local Docker images with the native Airflow/dbt runtime. Copperline's first build generates the full warehouse. Investigation grading uses the native judge and its `ANTHROPIC_API_KEY` and optional `ANTHROPIC_BASE_URL`.

</details>

<details>
<summary>dec-bench · DEC Bench</summary>

The adapter builds native scenario images from the clone and passes outputs through DEC's native five gates. Task IDs pin `scenario@harness@persona`. Public variants with self-contained Docker runtimes are listed.

#### DEC Bench variants to enable later

- **Tinybird Forward (12 variants).** Run Tinybird Local on a dedicated Docker worker with `linux/amd64` support. Five scenarios reuse the `tb-local` container and `tinybird-data` volume names, so run those attempts sequentially per worker. The scripts generate local workspace tokens. Verify whether the chosen CLI release also needs `tb login` and the upstream `~/.tinybird` mount.
- **Atlas and ClickHouse (2 variants).** Authenticate with `atlas login` on a benchmark account with Atlas Pro ClickHouse access. Mount that `~/.atlas` read-only and check `atlas whoami` inside the task container.
- **514 List Projects (2 variants).** Seed a dedicated 514 organization with at least one test project. Load `HOSTING_CLI_API_KEY`, `HOSTING_CLI_EMAIL`, and `HOSTING_CLI_ORG_ID` at launch and check `514 project list --json`. Resolve both personas from the scenario's `personaPrompts` entries.

Add the specific runtime mounts and credential forwarding to the ELT-Eval adapter. Verify the original five grading gates with known submissions and a lightweight model smoke run before enabling these variants.

</details>

<details>
<summary>pipelinebench · PipelineBench</summary>

The fixtures ship in the clone. The adapter builds a Python 3.13 image using the upstream `uv.lock` and replays the candidate changes against the original pytest grader.

</details>

<details>
<summary>dab · DAB</summary>

Run `bash download.sh` from `source/DataAgentBench` to verify and install the database fixtures. Use `dataset@query` task IDs, such as `bookreview@query1`. The upstream leaderboard covers 54 queries and the current checkout ships 104 available task definitions.

</details>

### Databases and desktop tasks

<details>
<summary>dataclaw-eval · DataClawEval</summary>

Pull the published image with `docker pull --platform linux/amd64 dicemy/dataclaweval@sha256:be7ba5325da78d7f33c09730c052c5b7a8a0069877077ad740eb78fa12944d5f`. The adapter prepares the declared engine and converts recorded tool calls to the native process transcript.

</details>

<details>
<summary>bird-critic · BIRD-CRITIC PostgreSQL</summary>

Place the official PostgreSQL dumps in `source/BIRD-CRITIC-1/evaluation/postgre_table_dumps`, or set `BIRD_CRITIC_PG_DUMPS`. Put the public PG530 data in `source/bird-critic-pg/pg530-public.jsonl` or set `BIRD_CRITIC_PG_DATA`. Obtain the [official private test bundle](https://github.com/bird-bench/BIRD-CRITIC-1#dataset-uses) and set `BIRD_CRITIC_PG_GOLD` to its PostgreSQL JSON or JSONL. The adapter uses PostgreSQL 14.12 and runs the native execution and query-plan checks.

</details>

<details>
<summary>coda-bench · CoDA-Bench</summary>

Install `huggingface_hub` and the `zstd` CLI. The default data directory installs and verifies a missing community from the pinned release on first use. To preload a community, run `python source/CoDA-Bench/scripts/setup_dataset.py --community community_51`. Set `CODA_BENCH_DATA_DIR` to use a separately prepared data directory. The adapter uses the published exact and numeric answer metrics.

</details>

<details>
<summary>spider2-v · Spider2-V</summary>

Follow [Spider2-V's VM setup](https://github.com/xlang-ai/Spider2-V#installation). Run ELT-Eval with the native Python requirements and Chromium installed, `vmrun` on PATH, and a prepared guest with the `init_state` snapshot. Set `SPIDER2_V_VMX` if the guest is outside `source/Spider2-V/vm_data` and `SPIDER2_V_SNAPSHOT` for a different snapshot name. Use `--agent codex`, `claude`, or `openhands` for native desktop actions and accessibility observations. Tasks that use an account require their native account settings in the guest setup.

The Spider2-V contract tests exercise the upstream grader with a deterministic guest controller fixture. Live desktop runs use the prepared VMware guest. The text accessibility mode has its own observation interface, which matters when comparing with screenshot-based runs.

</details>

### BIRD-CRITIC deferred grading

For BIRD-CRITIC, add `--defer-grading` to run inference from public PG530 data. Each attempt saves `prediction.jsonl` and reports `awaiting_gold`. Once you have the official bundle, set `BIRD_CRITIC_PG_GOLD` and grade the saved SQL without rerunning inference.

```bash
python run.py --benchmark bird-critic --task PostgreSQL_0 --agent swe --model inkling-mini --defer-grading
BIRD_CRITIC_PG_GOLD=/path/to/official-pg530.jsonl python run.py --benchmark bird-critic \
  --task PostgreSQL_0 --grade-prediction runs/bird-critic/RUN_ID/PostgreSQL_0/prediction.jsonl
```

## Agents and models

`--agent codex` is the default. Expand an option for its dependencies.

### Pilot 1 compatibility

The DuckDB queue pairs all 11 harnesses with the same 231 tasks. It uses
`inkling-mini`, 100 turns, a 65,536-token window, 10,240 reserved output tokens
and `--summarization off`. The queue selects `ELT_EVAL_PROFILE=pilot1` and
uses native stopping behavior. Preserve its worker environments and settings
when comparing against earlier attempts.

The four standalone clients share workspace instructions by default. Pilot 1
keeps its original agent instructions, Spider filename handling, and 180-second
SWE syntax timeout. The `native-repair-v1` policy also preserves completed
submissions, extends the minimum ADE DuckDB grading timeout to 300 seconds
and flags missing Spider assets for deferred grading.

Use the [offline checks](../benchmarks/README.md) to compare setup and replay
without starting the evaluation queue. These checks measure runtime overhead.
Task success requires a separate benchmark evaluation.

<details>
<summary>SWE-agent · --agent swe</summary>

For `--agent swe`, install the vendored SWE-agent into a separate Python environment. The adapter attaches its tool session to the prepared benchmark container and stages the editor's lint dependency for offline workspaces.

```bash
python3.12 -m venv source/ELT-Bench/agents/SWE-agent/.venv
source/ELT-Bench/agents/SWE-agent/.venv/bin/pip install -e source/ELT-Bench/agents/SWE-agent
```

Set `ELT_EVAL_SWE_PYTHON` to reuse an existing interpreter with those dependencies.
The first launch may need package-index access for the editor tools.
Prepare the wheel cache before an offline run.

```bash
PYTHONPATH=agents .venv/bin/python -c 'import swe_tools; swe_tools._lint_wheels()'
```

The launcher checks the archive digest before reusing files in
`.state/swe-wheels/`. A missing or damaged archive triggers a fresh resolution.
The cache contains only dependency wheels.

</details>

<details>
<summary>Claude and OpenHands · --agent claude or --agent openhands</summary>

Claude and OpenHands use the ELT-Bench SDKs with tools bound to the benchmark's
own environment. Install Claude in the ELT-Eval environment. Use a separate
Python 3.12 environment for OpenHands to isolate the SDK dependencies.

```bash
pip install claude-agent-sdk==0.2.152
python3.12 -m venv .venv-openhands
.venv-openhands/bin/python -m pip install -r configs/requirements-openhands.txt
```

Their Docker tasks use `container_bash` for file inspection, edits, and commands.
Set `ELT_EVAL_CLAUDE_CLI` to select a Claude Code executable. The SDK's bundled
CLI is used by default. Claude sees the tool as `mcp__elt__container_bash`.
The standalone CLI selects `.venv-openhands` for OpenHands when available.
The Pilot 1 queue supplies its own pinned SDK.

</details>

## Verify the harness

Run the six DuckDB adapter checks without model calls.

```bash
python -m unittest discover -s tests -p test_duckdb_adapters.py -v
```

**Expected output** includes `Ran 6 tests` and `OK`.

<details>
<summary>Full suite and opt-in Docker tests</summary>

```bash
python -m unittest discover -s tests -v
ELT_EVAL_DOCKER_TESTS=1 python -m unittest discover -s tests -v
ELT_EVAL_DATACLAW_TESTS=1 python -m unittest discover -s tests -p test_dataclaw_eval.py -v
ELT_EVAL_DAB_TESTS=1 python -m unittest discover -s tests -p test_dab.py -v
```

The opt-in suites exercise native verifiers on reproducible positive and negative submissions. Use a single `run.py --task` with a smoke model to check the full path from agent tools through grading. The original ELT-Bench suite runs through [ELT-Environment's benchmark replay](https://github.com/wlu03/ELT-Environment#inkling-2-small-on-elt-bench).

</details>

## How grading works

Docker agents work inside each benchmark's task container. Gold and scoring assets stay in the evaluator phase. File-edit roots follow the benchmark workspace and shell filesystem access is bounded by its container.

<details>
<summary>Agent integration and native prompts</summary>

`run.py` handles the CLI, task selection, and result files. `runner.py` imports `source/ELT-Bench/agents/codex_agent/run.py` and reuses its `Agent`, streaming reasoning loop, shell tool, patch editor, defaults, and trajectory recorder. It supplies the native prompt and configurable working directory instead of invoking ELT's `main()`, Airbyte setup, new-project instructions, or warehouse reset. These changes happen at runtime; no upstream source patch is required after recloning.

Native instructions can live in more than the task description. Spider's JSONL sentence is rendered through its entire `DBT_SYSTEM` template, including its action descriptions, YAML-edit restrictions, `dbt run` requirement, verification, and database-submission rules. A separate system instruction maps the native action protocol onto ELT's tools. DAComp uses its native prompt builder, data-eng-bench passes the complete `instruction.md`, and ADE supplies its selected prompt and any configuration installed for that agent. Project files remain available for inspection. The exact delivered task and system instructions are saved as `prompt.txt` and `system_prompt.txt` for each attempt.

</details>

<details>
<summary>Workspace and grader details by adapter</summary>

| Adapter | Preparation and agent workspace | Native grading |
| --- | --- | --- |
| `adapter/spider2_dbt.py` | Fresh project and starting DuckDB database at `/workspace`; complete native `DBT_SYSTEM` template with the instruction from `spider2-dbt.jsonl`. Keeps profiles, YAML, macros, and packages. | Uses the returned DuckDB filename for `results_metadata.jsonl`. Missing or invalid answers score zero. Calls Spider's `evaluate.py` with its original gold configuration and table comparisons. |
| `adapter/dacomp_de.py` | Fresh copy of the supplied Python/SQL pipeline at `/workspace`; uses DAComp's original prompt builder. Preserves DE-Impl's no-`ref()` instruction and mounts DE-Evol's `run.py` read-only. | Calls native `cfs` with `--force-rebuild`, which executes `python run.py`. Retains the full native score and partial-credit breakdown. |
| `adapter/data_eng_bench.py` | Original task image and healthcheck, including the starting bug; complete `instruction.md`; tools work at `/app`. Profile configuration assigned by the task remains agent work. | For DuckDB, copies only the stopped agent's /app directory into a fresh container from the original image, injects native tests, and runs `tests/test.sh` (which invokes `test_outputs.py`). Collects its reward and logs. |
| `adapter/ade_bench.py` | Supplies an ELT agent hook to ADE's original harness. ADE copies the shared project/database, applies task setup, and supplies the selected prompt at `/app`; the hook loads `AGENTS.md` for Codex and `CLAUDE.md` for Claude. SWE and OpenHands receive the task prompt without either agent's configuration. | ADE executes `test_setup`, loads hidden solution seeds, and runs its original tests. Retains ADE's complete result, including its all-tests-pass decision. |

</details>
