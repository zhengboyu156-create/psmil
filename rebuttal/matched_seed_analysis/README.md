# Matched-seed ablation artifacts

This directory records the completed BRACS7 and BRACS3 matched-seed reruns for Reviewer 5, Comment 2.

## Scope and selection

- 80 runs: 2 datasets × 5 original splits × 2 matched model seeds (2022, 2023) × 4 variants.
- Variants: Full, Random Semantic, Class-shuffled Semantic, and No Text Guidance.
- Each run trained for 20 epochs with early stopping disabled. Checkpoint selection used validation AUC.
- Random semantic vectors and class-shuffle permutations were generated deterministically by dataset and model seed; each class permutation was shared across magnifications and all five splits.
- The older BRACS3 No Text Guidance run selected by validation loss is excluded.

## Reading the tables

`Supplementary_Table_S4_MatchedSeed_Ablations.csv` contains one row per training run. Metrics are percentages (0–100); difference tables use percentage points. `matched_seed_variant_by_split.csv` averages the two seeds within each split and reports their SD. `matched_seed_differences_per_seed.csv` preserves each matched seed contrast; `matched_seed_differences_by_split.csv` averages those paired differences within split.

The five split means are descriptive. The repeated seeds are training repetitions on the same partitions, not new test cohorts. No new significance test was applied to the 10 split-by-seed observations. BRACS3 test slides overlap across folds.

The training loop selects by macro one-vs-rest validation AUC over classes present in each validation split. Three BRACS7 validation splits lack one class; the separate fixed-seven-class final validation summary is NaN on those folds. Every selected checkpoint's finite AUC was verified against its per-epoch validation record.

`matched_seed_provenance.json` records split hashes/counts, feature-cache and code hashes, control seeds and permutations, metric definitions, and this limitation without local absolute paths, slide or patient identifiers, per-slide predictions, or weights. Checkpoint SHA-256 values are included as provenance; checkpoint files are not included.

## Reproduction and audits

`matched_seed_epoch_logs.csv` contains the per-epoch train/validation summaries. Its AUC, accuracy, balanced-accuracy, and macro-F1 columns are percentages; loss and learning rate retain their native units. `matched_seed_run_status.csv` records sanitized start/end times, runtime, GPU snapshots, and selected-checkpoint hashes. `matched_seed_effective_configs.json` records the complete effective CLI arguments with local data/output paths replaced by source/control aliases.

Run `rebuttal/collect_matched_seed_results.py` with `--results-root` and `--out-dir` to verify the 80 run records and regenerate these aggregate outputs from the local result archive. The associated control-generation, feature-cache hashing, and launch scripts are in `rebuttal/`.

`matched_seed_effective_config_audit.csv` confirms that all four variants used identical effective training arguments within each split/seed group except prompt/control inputs, the two No Text flags, and output naming. `matched_seed_artifact_audit.csv` checks training loss evidence, validation-AUC selection, metrics, and checkpoint hashes. `matched_seed_upload_manifest.csv` hashes the aggregate deliverables; it does not hash itself.
