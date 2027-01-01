# Reviewing Experiment 0.3

Use `model_queue_config.py` for the final model matrix. The controller selects the Original condition, a 300-call budget and three harnesses (Deep Agents, Pi and Codex CLI). Six models × three harnesses × 40 tasks gives 720 result slots. The 120 Inkling 2 Mini results come from the 300-call Original cohort of Experiment 0.2.

The three-condition queue in `comparison_queue.py` covers the initial 11-harness study. Its historical 100-call and 300-call runs used different revisions. The current planner uses 300 calls. The source manifest in each run directory records the revision used at the time.

## Companion checkouts

1. Use the ELT-Environment comparison branch with `pilot/model_catalog.json` and the native ELT-Bench probe. Set `ELT_COMPARISON_ENV` to its absolute path. Without an override the queue looks for a sibling `ELT-Environment-model-comparison` and then `ELT-Environment`.
2. Set `ELT_COMPARISON_TASKGEN` to the corresponding ELT-taskgen checkout. The sibling defaults are `ELT-taskgen-experiment-1` and `ELT-taskgen`, in that order.
3. Keep the pinned benchmark assets, worker interpreters and tokenizer caches on the evaluation host. The native launcher receives the Eval directory through `ELT_COMPARISON_EVAL`. The systemd service wrappers use the original host layout, so check their local paths before use.

## Offline checks

Run from the Eval root with its dependencies and benchmark fixtures available.

```sh
export ELT_QUEUE_PROFILE=pilot1
python verify_model_dispatch.py
python verify_comparison_gateway.py
python verify_model_adapters.py
```

The profile selects shared infrastructure. Each job carries its own condition. The dispatch check uses mocked adapters and verifies the refusal to schedule Mini imports. The gateway and renderer checks use scripted replies. Keep Hugging Face in offline mode with local tokenizer caches when running the renderer checks.

## Historical recovery

`model_queue_transfer.py` and `model_transfer.sh` are one-time recovery tools for a previously staged checkpoint handoff. They require the original transfer record, exact worker claims, pause markers, queue databases and archival paths. Running the transfer can move attempt directories and change the live ledger. Do not use it to launch a fresh comparison or reproduce published results.
