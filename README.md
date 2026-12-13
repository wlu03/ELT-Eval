# ELT-Eval

The [offline checks](benchmarks/README.md) cover workspace isolation,
agent startup, SWE tool installation, scripted episodes, checkpoints and
token-for-token prompt replays.

Run `bash setup.sh` to clone the ELT-Bench agent source and all external benchmark repositories into `source/`. Existing checkouts keep their current revision.


## Install

Requires Python 3.11+ (tested with 3.12), Git, and a running Docker daemon.

```bash
bash setup.sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=your_api_key
```

The default `--agent codex` uses ELT-Bench's OpenAI Agents SDK runner. A provider model must support its Responses shell and apply-patch tools. Set `OPENAI_BASE_URL` for a compatible endpoint. Omitting `--model` selects the upstream runner's default.

For `--agent swe`, install the vendored SWE-agent into a separate Python environment. The adapter attaches its tool session to the prepared benchmark container and stages the editor's lint dependency for offline workspaces.

```bash
python3.12 -m venv source/ELT-Bench/agents/SWE-agent/.venv
source/ELT-Bench/agents/SWE-agent/.venv/bin/pip install -e source/ELT-Bench/agents/SWE-agent
```

Set `ELT_EVAL_SWE_PYTHON` to reuse an existing interpreter with those dependencies.

The first SWE launch may need package-index access on the host. To prepare
the editor wheels in advance, use the Eval interpreter from the repository root.

```bash
.venv/bin/python -c 'import swe_tools; swe_tools._lint_wheels()'
```

The local cache is `.state/swe-wheels/`. Only a complete archive matching
the expected SHA-256 is reused. A missing or damaged archive falls back to
the package resolver. A different valid dependency set still works for
that process and stays out of the persistent cache. Task data never enters
the archive. See [offline SWE checks](benchmarks/README.md#swe-tool-setup-and-execution).

Claude and OpenHands use the ELT-Bench SDKs with tools bound to the benchmark's
own environment. Install Claude's optional dependency in the ELT-Eval environment.
OpenHands uses a separate Python 3.12+ environment because its provider stack
requires an older OpenAI package than the Codex SDK uses.

```bash
pip install claude-agent-sdk==0.2.152
python3.12 -m venv .venv-openhands
.venv-openhands/bin/python -m pip install -r requirements-openhands.txt
```

Their Docker tasks use `container_bash` for file inspection, edits and commands.
Claude sees the MCP-qualified name `mcp__elt__container_bash`.
Set `ELT_EVAL_CLAUDE_CLI` to select a Claude Code executable. The SDK's bundled
CLI is used by default. `run.py --agent openhands` selects `.venv-openhands`
when it exists.

### Tinker inference

All four agent loops can use ELT-Environment's provider bridge. Keep an ELT-Environment checkout beside ELT-Eval, or set `ELT_ENVIRONMENT_ROOT` to its path. Set `TINKER_API_KEY` and, if needed, `TINKER_PROJECT_ID` in the environment or ELT-Eval's `.env`. The bridge can also read these values from the ELT-Environment checkout's `.env`.

Use a trusted checkout. For supported Mini versions the bridge reuses
unchanged prompt tokens within an attempt. Tinker SWE runs can also use the
checkout's atomic checkpoint writer. Eval checks the installed SWE save
method first and keeps the native writer on an unknown revision. Each
step still publishes a complete `.traj` file. Neither optimization changes
the model request budget.

Install the model gateway dependencies into a directory used by ELT-Environment's Python. Reuse an existing directory with the same versions when available.

```bash
uv pip install --python ../ELT-Environment/.venv/bin/python --no-deps \
  --target ../ELT-Environment/.state/elt-eval-tinker \
  tinker==0.38.0 tinker-cookbook==0.6.0 tml-renderers==0.4.2
export ELT_EVAL_TINKER_DEPS="$PWD/../ELT-Environment/.state/elt-eval-tinker"
```

`--model smoke-qwen` selects Qwen 3.5 4B. `--model tinker:Qwen/Qwen3-8B` selects another small test model. `--model inkling-mini` selects `thinkingmachines/Inkling-2-Mini:peft:65536:free` for a later inference run. Set `ELT_EVAL_TINKER_PYTHON` to use a different gateway interpreter. The agent and grader containers receive no Tinker credentials.


| Benchmark | Data/environment setup |
| --- | --- |
| Spider 2.0-DBT | Follow [Spider's setup](https://github.com/xlang-ai/Spider2/tree/main/spider2-dbt): download `DBT_start_db.zip` and `dbt_gold.zip` into `source/Spider2/spider2-dbt`, then run its `python setup.py` there. This installs the starting databases and private gold files. |
| DAComp-DE | Follow [DAComp's download instructions](https://github.com/ByteDance-Seed/DAComp/tree/main/dacomp-de) for the English tasks and evaluation gold. Extract into `source/DAComp/dacomp-de/tasks/<original-task-id>/` and `evaluation_suite/gold/<config-id>/`. DE-Arch is outside this adapter's scope. |
| data-eng-bench | In `source/data-eng-bench`, run `git lfs pull`, then `docker build base-image/ -t ghcr.io/snowflake-labs/data-eng-bench-base:1.0.0`, as described in the [native setup](https://github.com/Snowflake-Labs/data-eng-bench#quickstart). The adapter builds each task's original Dockerfile on top of that image. |
| ADE-Bench | In `source/ade-bench`, run `gh release download databases --repo dbt-labs/ade-bench --pattern '*.duckdb' --dir shared/databases/duckdb`, following the [native setup](https://github.com/dbt-labs/ade-bench#4-download-the-shared-duckdb-databases). The native harness builds its task containers. |
| Astronomer de-bench | The adapter builds local Docker images with the native Airflow/dbt runtime. Copperline's first build generates the full warehouse. Investigation grading uses the native judge and its `ANTHROPIC_API_KEY` and optional `ANTHROPIC_BASE_URL`. |
| DEC Bench | The adapter builds native scenario images from the clone and passes outputs through DEC's native five gates. Task IDs pin `scenario@harness@persona`. Public variants with self-contained Docker runtimes are listed. |
| DataClawEval | Pull the published image with `docker pull --platform linux/amd64 dicemy/dataclaweval@sha256:be7ba5325da78d7f33c09730c052c5b7a8a0069877077ad740eb78fa12944d5f`. The adapter prepares the declared engine and converts recorded tool calls to the native process transcript. |
| BIRD-CRITIC PostgreSQL | Place the official PostgreSQL dumps in `source/BIRD-CRITIC-1/evaluation/postgre_table_dumps`, or set `BIRD_CRITIC_PG_DUMPS`. Put the public PG530 data in `source/bird-critic-pg/pg530-public.jsonl` or set `BIRD_CRITIC_PG_DATA`. Obtain the [official private test bundle](https://github.com/bird-bench/BIRD-CRITIC-1#dataset-uses) and set `BIRD_CRITIC_PG_GOLD` to its PostgreSQL JSON or JSONL. The adapter uses PostgreSQL 14.12 and runs the native execution and query-plan checks. |
| PipelineBench | The fixtures ship in the clone. The adapter builds a Python 3.13 image using the upstream `uv.lock` and replays the candidate changes against the original pytest grader. |
| DAB | Run `bash download.sh` from `source/DataAgentBench` to verify and install the database fixtures. Use `dataset@query` task IDs, such as `bookreview@query1`. The upstream leaderboard covers 54 queries and the current checkout ships 104 available task definitions. |
| CoDA-Bench | Install `huggingface_hub` and the `zstd` CLI. The default data directory installs and verifies a missing community from the pinned release on first use. To preload a community, run `python source/CoDA-Bench/scripts/setup_dataset.py --community community_51`. Set `CODA_BENCH_DATA_DIR` to use a separately prepared data directory. The adapter uses the published exact and numeric answer metrics. |
| Spider2-V | Follow [Spider2-V's VM setup](https://github.com/xlang-ai/Spider2-V#installation). Run ELT-Eval with the native Python requirements and Chromium installed, `vmrun` on PATH, and a prepared guest with the `init_state` snapshot. Set `SPIDER2_V_VMX` if the guest is outside `source/Spider2-V/vm_data` and `SPIDER2_V_SNAPSHOT` for a different snapshot name. Use `--agent codex`, `claude`, or `openhands` for native desktop actions and accessibility observations. Tasks that use an account require their native account settings in the guest setup. |

For the two Snowflake variants, also complete the respective upstream Snowflake setup and export its `SNOWFLAKE_*` credentials. Their native initialization creates a fresh task database. Native cloud resource lifecycle rules still apply, including ADE's retained trial resources.

### DEC Bench variants to enable later

- **Tinybird Forward (12 variants).** Run Tinybird Local on a dedicated Docker worker with `linux/amd64` support. Five scenarios reuse the `tb-local` container and `tinybird-data` volume names, so run those attempts sequentially per worker. The scripts generate local workspace tokens. Verify whether the chosen CLI release also needs `tb login` and the upstream `~/.tinybird` mount.
- **Atlas and ClickHouse (2 variants).** Authenticate with `atlas login` on a benchmark account with Atlas Pro ClickHouse access. Mount that `~/.atlas` read-only and check `atlas whoami` inside the task container.
- **514 List Projects (2 variants).** Seed a dedicated 514 organization with at least one test project. Load `HOSTING_CLI_API_KEY`, `HOSTING_CLI_EMAIL`, and `HOSTING_CLI_ORG_ID` at launch and check `514 project list --json`. Resolve both personas from the scenario's `personaPrompts` entries.

Add the specific runtime mounts and credential forwarding to the ELT-Eval adapter. Verify the original five grading gates with known submissions and a lightweight model smoke run before enabling these variants.

## Run

```bash
python run.py --benchmark spider2-dbt --task airbnb001 --model PROVIDER_MODEL
python run.py --benchmark dacomp-de --task YOUR_ORIGINAL_TASK_ID --model PROVIDER_MODEL
python run.py --benchmark data-eng-bench --task dbt-fix-division-by-zero --model PROVIDER_MODEL
python run.py --benchmark ade-bench --task airbnb001 --model PROVIDER_MODEL

# Discover a native benchmark's task IDs without inference:
python run.py --benchmark dec-bench --list-tasks

# Replay the lightweight PipelineBench smoke and save its native score:
ELT_EVAL_TINKER_RENDERER=qwen3_5 python run.py --benchmark pipelinebench \
  --task broken_csv_ingestion --agent swe --model tinker:Qwen/Qwen3.5-9B --max-turns 20

# All supported tasks discovered in that benchmark's checkout/downloaded bundles:
python run.py --benchmark spider2-dbt --task taskall --model PROVIDER_MODEL

# Select Snowflake for a task that supports it:
python run.py --benchmark data-eng-bench --task dbt-fix-division-by-zero --db snowflake --model PROVIDER_MODEL
```

`taskall` runs sequentially, records each result, and continues after individual errors. ADE selects ready tasks with the `base` prompt, dbt project type, and requested database. Task IDs and project filenames retain their native meanings: Spider's `airbnb001` implements transformations; ADE's `airbnb001` repairs deprecated macros.

`manifest.json` records the upstream revisions, model, and agent. Scores retain each benchmark's native scale. `status: evaluated` means the grader returned a result for the submission. Read the native result for its pass decision. Agent startup, native setup, and grader errors have `status: error`.

For BIRD-CRITIC, add `--defer-grading` to run inference from public PG530 data. Each attempt saves `prediction.jsonl` and reports `awaiting_gold`. Once you have the official bundle, set `BIRD_CRITIC_PG_GOLD` and grade the saved SQL without rerunning inference.

```bash
python run.py --benchmark bird-critic --task PostgreSQL_0 --agent swe --model inkling-mini --defer-grading
BIRD_CRITIC_PG_GOLD=/path/to/official-pg530.jsonl python run.py --benchmark bird-critic \
  --task PostgreSQL_0 --grade-prediction runs/bird-critic/RUN_ID/PostgreSQL_0/prediction.jsonl
```

## Adapters and agent connection

For container tasks the four clients share the same project rules, edit
boundaries and instruction to verify their work. Their command, edit and
finish protocols differ. The adapter passes through each benchmark's own
task wording and restrictions. The Spider2-V desktop uses its own guest
tools. Keep this operator guide, evaluation logs and reference results out
of the agent's workspace.

For a comparison, hold the native task revision, selected persona, limits,
backend, model and retry policy fixed. Record any differences in available
tools. Compare `prompt.txt` and `system_prompt.txt` together. The
[offline startup check](benchmarks/README.md#agent-startup) pins both
texts on a public Spider example. A failed or incomplete run still belongs
in the count of attempted tasks.

`run.py` handles the CLI, task selection, and result files. `runner.py` imports `source/ELT-Bench/agents/codex_agent/run.py` and reuses its `Agent`, streaming reasoning loop, shell tool, patch editor, defaults, and trajectory recorder. It supplies the native prompt and configurable working directory instead of invoking ELT's `main()`, Airbyte setup, new-project instructions, or warehouse reset. These changes happen at runtime; no upstream source patch is required after recloning.

Native instructions can live in more than the task description. Spider's JSONL sentence is rendered through its entire `DBT_SYSTEM` template, including its action descriptions, YAML-edit restrictions, `dbt run` requirement, verification, and database-submission rules. A separate system instruction maps the native action protocol onto ELT's tools. DAComp uses its native prompt builder, data-eng-bench passes the complete `instruction.md`, and ADE supplies both its selected prompt and the `AGENTS.md` installed by its harness. Project files remain available for inspection. The exact delivered task and system instructions are saved as `prompt.txt` and `system_prompt.txt` for each attempt.

| Adapter | Preparation and agent workspace | Native grading |
| --- | --- | --- |
| `adapter/spider2_dbt.py` | Fresh project and starting DuckDB database at `/workspace`; complete native `DBT_SYSTEM` template with the instruction from `spider2-dbt.jsonl`. Keeps profiles, YAML, macros, and packages. | Writes `results_metadata.jsonl` and calls Spider's `evaluate.py` with its original gold configuration and table comparisons. |
| `adapter/dacomp_de.py` | Fresh copy of the supplied Python/SQL pipeline at `/workspace`; uses DAComp's original prompt builder. Preserves DE-Impl's no-`ref()` instruction and mounts DE-Evol's `run.py` read-only. | Calls native `cfs` with `--force-rebuild`, which executes `python run.py`. Retains the full native score and partial-credit breakdown. |
| `adapter/data_eng_bench.py` | Original task image and healthcheck, including the starting bug; complete `instruction.md`; tools work at `/app`. Profile configuration assigned by the task remains agent work. | Transfers the finished filesystem into a fresh verifier container, injects native tests, and runs `tests/test.sh` (which invokes `test_outputs.py`). Collects its reward and logs. |
| `adapter/ade_bench.py` | Supplies an ELT agent hook to ADE's original harness. ADE copies the shared project/database, applies task setup, and supplies the selected prompt at `/app`; the hook explicitly loads its `AGENTS.md` into the agent's instructions. | ADE executes `test_setup`, loads hidden solution seeds, and runs its original tests. Retains ADE's complete result, including its all-tests-pass decision. |

Docker agents work inside each benchmark's task container. Gold and scoring assets stay in the evaluator phase. File-edit roots follow the benchmark workspace and shell filesystem access is bounded by its container.

## Verify the harness

```bash
python -m unittest discover -s tests -v
ELT_EVAL_DOCKER_TESTS=1 python -m unittest discover -s tests -v
ELT_EVAL_DATACLAW_TESTS=1 python -m unittest discover -s tests -p test_dataclaw_eval.py -v
ELT_EVAL_DAB_TESTS=1 python -m unittest discover -s tests -p test_dab.py -v
```

The opt-in suites exercise native verifiers on reproducible positive and
negative submissions. Use the [four-client startup test](benchmarks/README.md#agent-startup)
for a local check without inference. A full run with `run.py --task` also
needs a model and the native grader. The original ELT-Bench suite runs
through [ELT-Environment's benchmark replay](https://github.com/wlu03/ELT-Environment/blob/perf/agent-startup-and-replay/README.md#inkling-on-elt-bench).

DAComp grades against its published DuckDB snapshots. The reference SQL for `dacomp-de-evol-001` uses `CURRENT_DATE` and `CURRENT_TIMESTAMP`. On 2026-12-01, the stock evaluator and the adapter both scored a rebuild of the published solution 5.9/100 against the 2025-11-11 snapshot.

The Spider2-V contract tests exercise the upstream grader with a deterministic guest controller fixture. Live desktop runs use the prepared VMware guest. The text accessibility mode has its own observation interface, which matters when comparing with screenshot-based runs.


