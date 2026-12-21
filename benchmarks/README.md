# Offline evaluation benchmarks

## Native workspace copies

Run from `ELT-Eval/` with the native projects installed under `source/`.

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python benchmarks/copy_workspaces.py --runs 5 --exercise-write --temp-root . \
    --summary --reference benchmarks/results/workspaces.json
```

The benchmark alternates `shutil.copytree` with the production workspace copier.
It stages the project and gold directories for Spider2 `airbnb001` and DAComp
`dacomp-de-evol-026`. It checks every SHA-256 digest and size, rejects shared
inodes, and checks the original again after the runs. The optional write creates
and checkpoints 10,000 rows in the largest DuckDB file of each disposable
copy. Timers cover copying alone. Validation and writes are outside the timer.

[Recorded results](results/workspaces.json) sum five-run medians for the four
directories. An APFS volume on Apple Silicon copied 424 files in 5.85 ms,
down from 277.33 ms. Both paths preserved 1,433,073,869 logical bytes.
Private file allocation went from 1,434,415,104 bytes to zero before writes
and from 1,467,969,536 to 35,790,848 after writes. Directory metadata and
shared extents are excluded. The measurement uses `ATTR_CMNEXT_PRIVATESIZE`
where available. A null result means private bytes could not be measured.

`--reference` checks the original path, size and content digest of every
file and requires the same write test. Use `--summary` without a reference
to record a new workload. For an APFS regression check, add
`--max-time-ratio 0.25 --max-private-ratio 0.10`. These limits compare
elapsed time, CPU and private allocation with the paired `copytree` run
on the same volume. The allocation limit also applies after the test write
and fails if private allocation cannot be measured.

Use `--temp-root` on the same volume as actual attempts. APFS supports a whole
directory clone for regular trees. Other layouts use normal directory copying
with per-file clone attempts for large regular files on APFS or on Linux
with Python's `FICLONE` support. On Linux a small temporary file checks
whether the destination accepts clones before the copier tries a large database.
Unsupported filesystems and cross-device copies use ordinary `shutil.copytree`. Writes can allocate additional
blocks. A large database rewrite may eventually use the full logical size.

## Observed model use

```bash
.venv/bin/python benchmarks/eval_usage.py --through 2026-12-05T00:00:00Z
```

The [local snapshot](results/usage.json) uses 384 runner-owned model
usage logs across ten benchmarks. It filters on log modification time.
375 logs belonged to runs with a summary. Nine had none. This counts
work, including unsuccessful runs. Across 14,352 sampled calls there
were 299,228,320 input tokens, 6,604,481 output tokens and 466 generation
length stops. The median log had 22.5 samples and the 90th percentile had
100. The scan ignores redirected paths and files in solver submissions.

## Prompt rendering

Install the [Tinker and SWE dependencies](../README.md#tinker-inference)
and cache the tokenizer before running. The benchmark uses the native SWE
checkout's tool definitions, Cookbook 0.6.0, tml-renderers 0.4.2, Tinker
0.38.0 and the same tokenizer alias as the Eval gateway.

```bash
env_root="$PWD/../ELT-Environment"
PYTHONPATH="$env_root/.state/elt-eval-tinker:$env_root/src" \
  "$env_root/.venv/bin/python" benchmarks/inkling.py \
    --through 2026-12-05T00:00:00Z --runs 3 --isolate-reader \
    --max-ratio 0.65 --max-memory-ratio 1.35 \
    --reference benchmarks/results/inkling-renderer.json
```

SWE records the state after each action. The first prompt ends before the
first assistant message. Subsequent prompts use the preceding saved state.
The replay pairs steps and usage entries in order up to the shorter list.
There were 195 extra steps and 46 extra usage entries in these histories.
The reconstructed lengths agree with 13,805 of 14,199 logged counts.
394 differ. Intermediate retries and changes to tools cannot be recovered
from these files alone. The reference checks the exact reconstructed
inputs, token IDs and chunk boundaries on every pass. It does not establish
that the reconstructed prompts reproduce every original HTTP request.

Across 374 histories the original and optimized renderers produced the
same 298,222,621 tokens. A single prefix lives for one attempt. The native
renderer can extend that prefix or re-render one response that SWE
shortened. Other edits fall back to a complete render.

| Three-run medians | Elapsed seconds | CPU seconds | Peak RSS, decimal MB |
| --- | ---: | ---: | ---: |
| [Separate trace reader](results/inkling-renderer.json) | 36.71 → 11.50 | 35.79 → 10.95 | 411 → 402 |
| [Same process](results/inkling.json) | 39.57 → 13.13 | 37.78 → 12.58 | 541 → 622 |

Omit `--isolate-reader` for the second measurement. Each path uses a fresh
worker and alternates order. Timers include request parsing from decoded
JSON and rendering. Input reconstruction, raw JSON decoding, verification
and process startup are outside the timer. Peak RSS covers the whole worker,
including the tokenizer and runtime. Loading the full trajectories in the
same process raises that peak. These checks require no inference or network
calls. They make no claim about provider billing.

## SWE checkpoints

Run in this checkout with the sibling Environment benchmark. Use a private
temporary directory on the filesystem where attempts normally run.

```bash
swe=source/ELT-Bench/agents/SWE-agent/.venv/bin/python
run=$(mktemp -d ./.checkpoint-replay.XXXXXXXX)
replay_checkpoints() {
  "$swe" ../ELT-Environment/benchmarks/checkpoints.py \
    --eval-runs "$PWD/runs" --through 2026-12-05T00:00:00Z \
    --limit 374 --temp-root "$run" "$@"
}
replay_checkpoints --before > "$run/before.json"
replay_checkpoints --reference "$run/before.json"
```

The replay reconstructs each checkpoint from the recorded step messages,
the history prefix and final metadata. It reuses identical history objects
within an attempt. A separate process hashes every decoded snapshot
before the next write. Writer times exclude verification. The original
writer deep-copies and pretty-prints every step. The accelerated writer
uses compact JSON and atomic replacement. It can preserve unchanged bytes
in an independent filesystem clone. Write counts are application bytes
and exclude filesystem metadata. The runner keeps its original writer on
an unrecognized method, a missing module or a non-Tinker run.

The [paired APFS replay](results/checkpoints.json) on Python 3.12
covered 14,394 checkpoints in 374 histories. The two aggregate hashes
matched. Elapsed time fell from 297.81 to 62.68 seconds, CPU from 285.99
to 45.28 seconds and peak RSS from 907 to 155 MB. Writes fell from 47.22
to 3.21 GB. The final files occupied 1.28 GB of logical space, down from
1.46 GB. These figures are from one full pass per writer. To check the
recorded history and decoded output, pass
`--reference benchmarks/results/checkpoints.json` to either invocation.

## Agent startup

Run from `ELT-Eval/` with the sibling Environment interpreter, Eval and
OpenHands environments, SWE-agent interpreter, the Spider2 checkout with
its DuckDB project, and the local `elt-eval-duckdb` image. Prepare the
[editor cache](../docs/reference.md#agents-and-models) before going offline.

```bash
../ELT-Environment/.venv/bin/python benchmarks/agent_startup.py \
  --reference benchmarks/results/agent-startup.json
```

The [four-client check](results/agent-startup.json) loads the native
`airbnb001` instruction, makes a fresh project copy and opens its supplied
DuckDB database read-only through each client's own shell tool. It checks
the actual model request, tool result and finish action using a private
loopback bridge. The request must contain the exact saved task text and
system instruction once each. The native task digest is common to all four
clients. Each system digest also covers its tool names and finish protocol.
Review the changed instructions before replacing a digest. The check
establishes which instructions reached the clients on this fixture.
This test never grades the project or calls a remote model. Keep any
`--verbose` output private.

## SWE tool setup and execution

Use a local `python:3.12-slim` image. The tools and episode benchmarks
default to the verified archive in `.state/swe-wheels/`. Use `--archive PATH`
to point them at another copy of that archive. The comparison uses a
local wheel source for the original resolver to exclude index latency.
The episode benchmark needs Git object
`c485a2e715bbb2557babb80b4500bd7d8baee1a4` for the earlier SWE adapter.

```bash
.venv/bin/python benchmarks/swe_setup.py --docker --runs 5 \
  --reference benchmarks/results/swe-tools.json --max-warm-ratio 0.5
.venv/bin/python benchmarks/shell_checks.py --through 2026-12-05T00:00:00Z --runs 3 \
  --reference benchmarks/results/shell-checks.json --max-ratio 0.5
.venv/bin/python benchmarks/shell_checks.py --through 2026-12-05T00:00:00Z --limit 0 \
  --reference benchmarks/results/shell-checks-all.json
.venv/bin/python benchmarks/swe_episode.py --turns 100 --runs 3 \
  --reference benchmarks/results/episode-100.json --max-ratio 0.75
```

Use the ratio checks on comparable hardware. The setup and episode
benchmarks use temporary networkless containers. The episode report records
`container_peak_bytes` as `null` on kernels without the cgroup memory peak
counter. The shell tests need the
local histories used in the [prompt replay](#prompt-rendering).
They pass recorded shell text to `bash -n` only. No saved task command
runs. The updated transport reuses a Docker connection and launches a
fresh parser per check. The original path remains available for
diagnostics and transport errors.

- [Setup](results/swe-tools.json) compares file contents, permissions and
  ownership for 36 files including eight wheels. Median time over five
  runs was 1.11 seconds originally, 0.86 seconds with a cold cache and
  0.22 seconds warm. The cache stores 327,680 bytes. The isolated warm
  lookup went from 541 milliseconds to 0.46 milliseconds.
- [Shell checks](results/shell-checks-all.json) matched all 27,814 parser
  results from 374 local histories. In one complete pass wall time fell
  from 1,033.76 to 66.32 seconds. Host CPU time fell from 483.78 to
  10.28 seconds and container CPU from 246.32 to 44.49 seconds. This
  workload had no invalid syntax. Separate unit tests cover errors.
- The [100-turn scripted episode](results/episode-100.json) includes
  startup, the native worker, command execution, editor, checkpoints and
  submission. Three pairs took a median 50.51 → 7.32 seconds. The final
  file, observations and actions matched. The test records the prompt
  digest by version and guards against increased estimated input tokens.
  Scripted replies exclude inference, so these are harness timings.
  The [25-turn run](results/episode.json) exercises the shorter case.
