# DuckDB native-repair-v1

Keep the paused queue and original results intact during review. The repair is a new ELT-Eval revision for the Pilot 1 DuckDB queue. A frozen deployment needs a separate versioned manifest with the matching source revision. The queue rejects an accidental launch against an earlier manifest.

## What changes

| Component | Behavior for new attempts |
|---|---|
| ADE | The adapter gives the native test script at least 300 seconds, preserving any longer task deadline. The agent still has 7,200 seconds. Native setup and scoring are unchanged. The host creates the writable agent log before tmux starts. |
| Data Eng | For isolated Docker volumes, pause the workspace and copy it before teardown. Publish the complete submission by renaming a staging directory. Preserve available work on agent failure. If the copy fails, retain the volumes and record their location. |
| Teardown | Check removal of each owned container and volume. Retry up to four times. Leave unverified backing directories intact. Persist cleanup warnings separately from the primary result. Keep available verifier output on command timeout. |
| Spider harness | Offer the same Bash, CreateFile, EditFile and Terminate actions with JSON argument schemas. Dispatch a single schema-valid action directly to its native class. Plain text still enters Spider's native parser. Reuse the original one-correction budget for invalid calls. |
| Spider2-DBT benchmark | Clarify how the existing final response, native action or answer file carries the filename. Preserve the original metadata function and native scorer. |

All eleven clients keep their native stopping rules. A no-call response still goes back to the client. No new submit action, forced continuation or explicit-finish switch is added. The queue retains the 100-call ceiling, model, sampling settings, input budget, generation reservation and summary-off policy.

## Review checks

1. Run `python -m unittest discover -s tests -p test_native_repairs.py` with the ELT-Eval environment. Run the full suite with `python -m unittest discover -s tests`.
2. Replay copied ADE submissions in fresh task containers at the candidate concurrency levels. Check known passes and zeros as well as timeouts. Keep validation outcomes separate from official results.
3. Verify that Data Eng copies survive container removal and that one complete native verifier pass or failure is readable after cleanup. Inspect each attempt's `lifecycle.jsonl` for unresolved cleanup.
4. Check Spider's first action on affected prompts and verify file edits in an isolated workspace. A valid first action does not imply task success.
5. Preserve original fingerprints and outcomes for every proposed retry. Check submissions before repeating inference. Missing assets and unresolved agent limits require separate review.

The dispatcher passes `ELT_EVAL_PROFILE=pilot1` and `ELT_EVAL_REPAIRS=native-repair-v1` to new jobs. Per-attempt manifests and sampler settings identify the revision. A pending pause also blocks manual one-job dispatch.
