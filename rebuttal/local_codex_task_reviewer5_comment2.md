# Local Codex task — Reviewer 5, Comment 2

## Execution scope update — 2026-12-14

A later user instruction supersedes the earlier audit-only restriction: proceed with the matched-seed ablation training. Run BRACS7 and BRACS3 only (four variants × five original splits × model seeds 2022 and 2023 = 80 new runs); BRCA4 is out of scope for this phase.

For the new runs, use the same source feature cache, split CSVs, model configuration within each dataset, optimizer settings, and preprocessing across all four variants. Use a fixed 20-epoch budget with early stopping disabled and select the checkpoint by validation AUC for every variant. Set `no_preload` consistently across all variants to control RAM use. Pair the same model seed across variants within each split. Keep the BRACS3 2021 No Text Guidance loss-selected outputs separate from these new AUC-selected results.

Generate and retain deterministic random-semantic tensors, class-shuffled tensors, their control seeds, class order, exact permutations, hashes, and source prompt hashes. The new class permutation is shared across 5x/10x/20x for a dataset/model-seed pair and reused across the five splits. Use unique output directories and preserve per-run logs, effective arguments, GPU evidence, checkpoints, metrics, and failures.

Preflight status before launch: all 80 CLI configurations round-trip through the training parser; all five split unions contain 535 IDs per dataset and the corresponding three-scale features and map-info files are present; control features are generated and hash-verified. The training queue must wait until at least 6 GiB GPU memory is free. Record the live queue state in the local results archive and update this file after launch and completion.

Read and follow `rebuttal/reviewer5_comment2_paired_tests_and_ablations.md`. This task concerns the statistical-comparison and ablation-stability reviewer comment only.

## Required work

1. Inspect the current checkout, training code, split files, checkpoints, logs, and saved per-split predictions. The GitHub repository currently contains the manuscript and rebuttal records, but may not contain the training code, model weights, split CSVs, or raw prediction files. Locate authorized local sources without substituting unrelated artifacts.
2. Record the five split definitions, split membership, patient grouping, encoder, method, seed, metric, checkpoint-selection rule, and whether compared methods share identical test cases. Preserve provenance for every input.
3. Recover or recompute the five per-split metrics. Run the paired baseline tests and core ablation tests specified in the plan. Do not derive p-values from published means and SDs.
4. Audit the Class-shuffled implementation before rerunning it. If its permutation does not alter the intended class-to-prototype mapping or is invariant in the modulation pathway, report this and distinguish any corrected experiment from the original ablation.
5. Run the additional matched seeds for BRACS7 and BRACS3 (80 runs total if the four variants and original five splits are available). Include BRCA4 only if compute permits (120 total across all three datasets). Record each run, including failures. Do not count split-seed repetitions as independent cohorts.
6. Produce the supplementary result tables and reproducible analysis script. Update the reviewer-response draft with verified findings and limitations only.

## Scope and reporting safeguards

- Do not change abstract text or unrelated manuscript sections.
- Do not fabricate or estimate missing split scores, p-values, CIs, seeds, or results.
- If raw split-level results cannot be recovered, stop statistical claims, document the missing artifact and its location search, and report what remains blocked.
- Keep paired results aligned by split ID and test subjects. Use patient-level resampling only when patient identifiers and appropriate out-of-fold predictions are available.
- Report the n = 5 Wilcoxon resolution limit and any split dependence.
- Keep code, raw inputs, derived tables, test settings, and reviewer-response text linked by clear file names.
- Commit the analysis, supplementary tables, and corresponding rebuttal-record update to `zhengboyu156-create/psmil`, push to GitHub, and verify the commit and file links. Do not mark the experiments complete until verified results are on the remote branch.

## Completion note

When complete, report the exact input files, comparisons and tests run, added-seed count, failed runs, generated files, commit SHA, and any remaining limitations. If blocked, state the concrete missing inputs and leave the task status pending.

## Execution record — 2026-12-14

- Completed the requested priority phase: BRACS7 and BRACS3, four variants, five original splits, model seeds 2022 and 2023; 80/80 runs completed, zero failed.
- Each run completed 20 epochs without early stopping. All variants used the same effective training arguments within each matched split/seed group except the declared prompt/control inputs, No Text Guidance flags, and isolated output names. Checkpoints were selected by validation AUC. The legacy BRACS3 No Text Guidance loss-selected result was excluded.
- The selector's validation AUC averages one-vs-rest AUC over classes present in that validation fold. Three BRACS7 validation folds lack one class; the separate fixed-seven-class summary is NaN for those folds, but each selected checkpoint's finite training-loop AUC was verified against its selected-epoch record.
- No new significance test treated the two seeds as independent test cohorts. Results and within-split seed variability are descriptive; BRACS3 test slides overlap across original splits.
- Reproducible aggregate tables, validation/config/checkpoint audits, deterministic control seeds/permutations, and sanitized provenance are recorded in `matched_seed_analysis/`. Model weights, slide/patient identifiers, and per-slide predictions are excluded from the uploaded aggregate artifacts.
- The reviewer-response draft now reports the mixed dataset- and metric-dependent findings and the class-shuffle mechanism limitation. The response should not claim a consistent semantic-prior benefit.
- Result bundle pushed to GitHub `main` in commit `ea767397d7e6cfea17ba43a2975255e2e32c97be`; the remote branch and Supplementary Table S4 blob were fetched and verified. The commit is an ancestor of the current remote `main`.
