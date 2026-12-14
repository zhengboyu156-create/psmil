# Local Codex task — Reviewer 5, Comment 2

## Execution scope override — 2026-12-14

The user authorized a local-data audit and verifiable paired tests, and explicitly instructed not to start training. Accordingly, the original split-level audit and tests are complete and recorded in `rebuttal/reviewer5_comment2_results.md`; the additional matched-seed phase was not run and remains pending. Do not report new-seed results or mark the entire reviewer request complete.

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
