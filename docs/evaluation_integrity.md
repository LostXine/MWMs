# Evaluation integrity and resuming runs

## Run identity

Policy evaluation writes `run.json` beside `seq_NNNNN.json`. It records SHA-256 identities of the checkpoint,
base weights, text contexts, simulator configuration and relevant CALVIN files, plus the exact initial states,
task sequences, seed and action execution settings. Every result carries its sequence ID and run ID. Resume
validates all existing results before loading the policy. Aggregation checks the exact expected IDs, task order,
seed, completion bounds and result schema.

Video generation writes `<output>.run.json` and embeds the same manifest in every H5 part at `_mwm/provenance`.
Its identity includes checkpoint and base-weight contents, contexts, source settings, window inventory, sampling
settings and VAE conversion. Changing a checkpoint in place is detected. `--merge` validates every input and
checks overlapping clips before copying or deleting anything. Conflicting or unversioned parts fail without
changing the prediction files. Workflow scripts stop before merging or aggregating when a worker fails.

Hashing model weights and contexts adds startup I/O. Keep inputs immutable while a run is active. CALVIN H5
identity uses the absolute path, size, modification time and window/prompt inventory; which detect changes to the input. Keep manifests with their artifacts when copying runs.

## Complete and partial policy reports

Policy aggregation requires all expected sequence IDs by default. For diagnostic results from an
interrupted run, explicitly pass `--allow_partial`:

```bash
python -m mwm.policy.evaluate --output_dir outputs/policy_run --aggregate --allow_partial
```

Partial reports have `complete: false` and list missing sequence IDs. Policy aggregation without
`--episodes` uses the count recorded in `run.json`; the standard benchmark has 1,000 chains.
For video generation, use `--max_windows N` to select a subset before generating. Merge checks
provenance and overlapping clips before modifying any output files.

## Data and numerical corrections

No-language CALVIN episodes are now split at every `ep_start_end_ids.npy` trajectory boundary before minimum
length filtering. Regenerate no-language H5 files and derived artifacts for new training; existing checkpoints
retain their original training history. See [calvin.md](calvin.md#data) for the historical segmentation caveat.

All VAE inputs now use the same conversion for training and generation: scale float32 pixels to `[-1,1]`,
then cast to bf16. The old CALVIN implementation cast pixels to bf16 before scaling, which rounded them earlier.
This intentionally changes CALVIN inputs, including policy observations, relative to the original preprocessing. Use `--legacy_calvin_normalization` to restore that order. Regenerate predictions and
policy results when comparing the new conversion; run manifests distinguish it from the old order.
