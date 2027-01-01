# Experiment 1 · 300 model calls

The queue evaluates 40 distinct DuckDB tasks with 11 harnesses in three conditions. Each condition has 440 fresh jobs. Each suite has 330 jobs drawn from three easy, four medium and three hard tasks. The roster uses the user’s difficulty labels. Trailing asterisks on the daily revenue and customer LTV IDs are annotations. The hard Spider replacement is superstore001. Earlier scores stay separate.

| Condition | Automatic summarization | Text without a tool | Completion |
|---|---|---|---|
| Original | Native per harness | Native | Native |
| Pilot 1 | Disabled | Native | Native |
| Pilot 2 | Disabled | Continue when planning | Explicit action |

The call ceiling counts sampled model responses, including planning, correction and permitted native summarization calls. It does not count shell commands. Every condition retains native pruning and shared tool-output limits. All run Inkling-2 Mini on its free 65,536-token checkpoint, tml_v0 renderer, temperature 1, 10,240 output reservation, 55,296 input budget and 7,200-second agent timeout. Timeouts, context limits and native stopping behavior can end a task sooner. Seed 42 determines the order of matched triples and the order within each triple. Each job runs once.

## Runners and scoring

ADE-Bench, Spider 2.0-DBT and Data-eng-bench retain the Experiment 0 adapters, pinned environment and graders. ELT-Bench uses the separate ELT-Environment-experiment-1 checkout, the study DuckDB runtime, the previously documented local File connector rebuild, workspace replay and its native grader. An ELT-Bench grade counts as correct at full reward. Partial rewards remain in the native summary. The native grader can score work preserved at a budget limit. The other adapters can report an error at that limit. Compare like benchmarks and inspect trace status alongside grades.

Original permits each client's native summarization where available. Pilot 1 and Pilot 2 suppress known automatic summarizers and reject recognized compaction requests. Pilot 2 adds submit to Claude, Pi, OpenCode, MiniMax Code and Deep Agents. The external adapter also adds it to Codex SDK. ELT-Bench's Codex SDK already provides it. Other native actions include SWE submit, Spider Terminate, OpenHands finish, the Mini-SWE completion marker and the Codex CLI submission command.

ELT-Bench allows up to 420 seconds per Airbyte connector registration request during setup. The original 100-second setup request timed out on the cold File connector. The isolated taskgen checkout allows 180 seconds to start a relay and 120 seconds to attach its network. Source setup gets 360 seconds. The study solver and model relay also allow slower Docker startup. The smoke test allows 180 seconds for Terraform initialization and 120 seconds for its plan. The agent and grading deadlines are unchanged. The queue shares up to 16 workers. At most six can run ELT-Bench simultaneously, matching the earlier validated Airbyte configuration. The shared Airbyte replay lock and the existing disk, memory and I/O guards remain active.

## Execution and records

1. The evaluation, environment and taskgen checkouts are pinned by manifest.json. The evaluation checkout uses the existing runs and source links. The ELT-Bench checkout uses the earlier study assets, Python environments and private host credentials. The manifest records the study source revisions and patch hashes. ELT-taskgen-experiment-1 uses the same local Airbyte credentials. The harness launcher and source server scripts must be readable inside the restricted runtime containers.
2. On the evaluation host the comparison program uses ELT_QUEUE_PROFILE=pilot1 to load common adapter settings. The arm field selects actual policy. Run comparison_queue.py create in an empty experiment-1 root with requested.txt, control/full-queue-hold and validation in place. Creation refuses to overwrite an existing matrix.
3. start_comparison.sh wait starts the service. The older general queue stays on hold across the transition. Its saved worker capacity is restored under the new hold after Experiment 0 records 990 terminal outcomes and releases its hold. An ELT-Bench smoke test and all 33 external client fixtures must pass before admissions. Fixture runs use scripted responses and an empty workspace. A separate operator pause stays in force. A unique queue lock and database claims prevent duplicate starts.
4. live.json and status.json track progress. results.csv includes every job and its output path. comparison.csv shows counts and percentages among graded runs. To include errors as failures, divide correct by all terminal runs. The final completeness_report.json lists missing measurements and warnings. Failures remain in the matrix.
5. Live traces are append-only JSONL. After a job exits, trace streams of at least 1 MiB are stored as .jsonl.zst after a SHA-256 round trip. Read them with zstd -dc. Only exposed model fields are logged. A verified submission archive includes a SHA-256 sidecar. Failed archiving retains the staging files. The native ELT-Bench summary is in evaluation/inkling-mini/<task>/summary.json inside each run.

Look in validation for the smoke logs, scripted boundary tests, native probe option checks and queue validation. Raw traces and generated results stay out of the source commits.
