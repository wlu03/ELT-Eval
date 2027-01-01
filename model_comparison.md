# Experiment 0.3 · Original, 300 calls

Use [comparison.csv](comparison.csv) for counts by model and [results.csv](results.csv) for task-level results and paths. [live.json](live.json) records the pause and worker status. Results include failures.

## Design

The queue has 720 unique jobs. Each of six models has 120 jobs across Deep Agents, Pi and Codex CLI. Each harness runs the same 40 DuckDB tasks once, with 10 tasks in each of ELT-Bench, ADE-Bench, Spider 2.0-DBT and Data-eng-bench. See [task_selection.json](task_selection.json) for the task IDs and difficulty labels.

Original uses each harness's native summarization, history pruning and stopping behavior. Availability of compaction varies by harness. The shared summarizer and added finish actions are disabled. Each task allows up to 300 model calls. The configured context window is 65,536 tokens with 10,240 reserved for output. The earlier Kimi K2.6 endpoint allowed 32,768 tokens. The [original Kimi run folder](trajectories/kimi-k2.6/300/original/) uses the 131,072-token endpoint, with the same 55,296-token experimental input budget. Only Codex CLI maps transport IDs to Kimi tool IDs in rendered prompts. This also changes Codex behavior, so any score difference for Codex cannot be attributed to context length alone. See [manifest.json](manifest.json) for model checkpoints and renderers. The queue uses seed 42.

## Kimi K2.6 results

The main ledger, [results.csv](results.csv) and [comparison.csv](comparison.csv) include all 120 Kimi slots. Each task has one result per harness. The [prior 32K attempts](attempts/kimi-32k/rows/) and [setup timeout before inference](attempts/kimi-0009-setup-timeout/attempt.json) are archived separately. Seven workers were interrupted during the folder transfer. [Partial attempts](attempts/kimi-transfer/) are excluded from scoring. The [validation records](validation/kimi-128k/) cover checkpoint availability and the Codex CLI adapter.

## Existing outcomes

The 120 Inkling 2 Mini results come from the 300-call Original cohort in [Experiment 0.2](../experiment-0.2/README.md). The queue stores independent copies in [trajectories/inkling-2-mini/300/original](trajectories/inkling-2-mini/300/original/). Use the output column in results.csv for the local files. The source_output column records provenance. Original paths inside copied logs and metadata are preserved. Queue verification still consults the Experiment 0.2 ledger and original files. The Mini cohort used the earlier software and ran at a different time from the other models.

The five other models account for 600 fresh jobs. Only jobs marked queued are eligible for dispatch. Match results by key across queue versions because sequence numbers change.

## Operation

1. From `/mydata/ELT-Eval-model-comparison`, run `./model_service.sh verify` to check settings, plan hashes, source metadata, unique combinations and imported results.
2. Keep `control/pause` in place until release. After authorization, move the pause file outside the control directory and use `./model_service.sh run` to start the queue. Restore the pause file to drain it.
3. The worker ceiling is 16, including workers observed in other queues. Up to six ELT-Bench jobs can run concurrently. The scheduler checks RAM, disk and I/O pressure before starting a job.

Validation covers the selected roster using mocked external adapters and native ELT-Bench probes that stop before inference.
