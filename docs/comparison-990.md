# Experiment 0 · Matched 990-run DuckDB comparison

The table in `comparison_tasks.txt` records ten rows with difficulty, ELT-Bench reference ID, ADE-Bench, Spider2-DBT and Data Eng Bench. Only the last three columns enter the queue. Every suite contributes 3 easy, 4 medium and 3 hard tasks. Each of the 30 tasks is run once by each of the 11 clients in each condition. Seed 42 controls order only. Sampling is stochastic.

| Arm | Automatic summarization | Text-only turns | Completion |
|---|---|---|---|
| original | Native to each client | Native behavior | Native behavior |
| pilot1 | Disabled | Native behavior | Native behavior |
| pilot2 | Disabled | Continue within the same request | Confirmed terminal action |

All arms use DuckDB, Inkling-2 Mini, tml_v0, temperature 1, 65,536 context tokens, 10,240 reserved generation tokens, 55,296 input tokens, 100 samples and a 7,200-second agent timeout. They share the repaired adapters, history pruning policies, tool-output truncation and native benchmark graders. The underlying `pilot1` dispatch profile selects these common settings. Use `comparison_arm` in the per-run manifest and sampler settings to identify the actual protocol.

## What differs

Original enables native Pi and OpenCode automatic compaction, Deep Agents summarization middleware, Codex CLI local compaction at 47,001 tokens, the OpenHands 240-event condenser, Claude's own policy and the pinned MiniMax native compactor. Spider, SWE, Mini-SWE and the direct Codex SDK keep their existing client behavior. No shared model summarizer is introduced. A permitted summary may never trigger. Markers count recognized requests, including blocked attempts, and are not a count of completed summaries.

The two off arms suppress these mechanisms and block recognized compaction requests. The shared renderer may still trim large tool observations. The bridge saves exposed fields and tool calls before routing the response. Only visible assistant text and the pilot continuation instruction enter a planning continuation. Every sample consumes a turn, including corrections and planning. A tool-free turn that reaches the turn ceiling ends at that limit.

Pilot 2 adds a sole `submit` function to Claude, Codex SDK, Deep Agents, MiniMax Code, OpenCode and Pi. The direct ELT-Eval Codex wrapper lacks the submission function available in the previous ELT-Environment pilot. Other actions are native: SWE `submit`, OpenHands `finish`, Spider `Terminate`, Mini-SWE's `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` marker and Codex CLI's `/tmp/elt-submit` command. Native receipts must agree with the sampled terminal action. For Spider2-DBT, Codex, Claude and OpenHands supply the final filename in the terminal action's message. Files from the other clients follow the existing adapter conventions.

The hard Spider task in row 8 is `superstore001`. Its reference has both `dim_regional_managers` and `fct_sales`. The three trailing asterisks in the easy Data Eng cells are annotations. The canonical IDs are `dbt-fix-daily-revenue`, `dbt-fix-customer-ltv` and `dbt-fix-customer-churn`. See `task_selection.json` for the labeled rows, including the ten ELT-Bench reference IDs. No ELT-Bench scores are imported into the comparison.

## Workflow on the evaluation host

1. In a clean checkout with pinned `source` and `runs` links, prepare a private `runs/experiment-0` root with `control` and `validation`. Save `comparison_tasks.txt` as `requested.txt`. Set `control/pause` when staging without launching. Preserve the full queue’s existing priority hold.
2. Run the unit tests and `verify_comparison_gateway.py` using the ELT-Environment Python for the gateway. Use `./start_comparison.sh verify original`, `./start_comparison.sh verify pilot1` and `./start_comparison.sh verify pilot2` for the isolated Docker checks. These use scripted replies and no benchmark cases. Each pair becomes eligible only with a successful client receipt in its validation log.
3. Run `ELT_QUEUE_PROFILE=pilot1 python comparison_queue.py create` once. Verify the manifest and roster. Creation leaves every job queued. On an authorized resume, release the comparison hold and run `./start_comparison.sh run`. The manager checks source revisions, job keys, output paths and arguments.
4. Read `live.json`, `report.md`, `results.csv` and `comparison.csv` under the comparison root. The worker ceiling of 16 includes draining full jobs and active fixture workers. The manager reserves memory and disk and throttles under I/O pressure. A comparison `control/pause` stops new admissions. After 990 terminal outcomes, the service writes `completeness_report.json` and releases only its own unchanged priority hold. A separate operator pause stays in place.

Per-run output paths appear in `results.csv`. The `pilot_trace` directory includes raw observable requests, responses, reasoning availability and context events as JSONL. The SDK's final transport acknowledgement can differ from a sampled terminal tool call. Use the raw trace and `finish_action.json` for attribution. Completed submission folders are published as `submission.tar.zst` with a SHA-256 sidecar after a byte comparison. To inspect a submission, verify the checksum and extract it into a new empty directory with `tar --zstd -xf`. Failed archives retain the staging copy.

Each recorded correct percentage uses graded cases only. Review the separate counts of errors, pending jobs and deferred grades before comparing arms. Original versus Pilot 1 measures the effect of permitting client-specific summarization. Pilot 1 versus Pilot 2 tests continuation and explicit submission together. The latter contrast cannot isolate their individual effects.
