# Reviewer 5, Comment 2 — local audit and paired results

**Execution status (2026-12-14):** the available local split results were audited and the planned paired tests were computed. No new training was started. The requested multi-seed training phase remains pending.

## What was verified

- Five saved split definitions (`s0`–`s4`) were read for each compared run. Raw fold metrics were recovered from per-fold JSON files or recomputed from saved per-slide prediction pickles. Each value was checked against `paper_table_mean_std_audit.csv`, and paired methods were required to have identical test slide IDs within each split.
- The Table 1 comparator was fixed to the method with the highest reported mean for the same dataset, encoder, and metric. This is a post hoc, exploratory selection. The 24 comparisons use two-sided exact Wilcoxon signed-rank tests on the five split differences, with Holm correction across the Table 1 family.
- The 45 predeclared Table 2 contrasts use the same exact test and Holm correction across that family.
- Patient grouping was verified from the local slide-to-case metadata where available. Paired patient-cluster bootstrap intervals were computed from saved, paired out-of-fold probabilities for eligible BRCA4 and TCGA-Lung settings only.
- The class-shuffled control implementation and available provenance were inspected; see `implementation_audit.csv`.

## Paired split-level tests

No Table 1 comparison or Table 2 ablation contrast has a Holm-adjusted p-value below 0.05. For both families the minimum raw p-value is 0.0625, and all Holm-adjusted p-values are 1.0. With five nonzero paired differences, 0.0625 is the smallest attainable two-sided exact Wilcoxon p-value. These results are inconclusive at this sample size and do not establish equivalence.

The reviewer-highlighted Table 1 AUC comparisons were:

| Dataset / encoder | Fixed baseline | Mean paired difference (pp) | Exact p | Holm p |
|---|---|---:|---:|---:|
| BRACS7 / CONCH | MAP-MIL | +0.783 | 0.0625 | 1.000 |
| BRCA4 / CONCH | MAP-MIL | +0.716 | 0.0625 | 1.000 |
| BRACS3 / PLIP | MAP-MIL | +0.069 | 0.6250 | 1.000 |

The reported 95% intervals in the paired-test files are Student-t intervals for the mean split difference with df = 4. Split scores are not independent training replicates, and BRACS3 test cases overlap across splits, so these intervals and p-values should be treated as exploratory.

## Patient-level bootstrap

The bootstrap used 2,000 stratified patient-cluster resamples and shared resampled patients for both methods. It resampled patients within class while retaining all slides belonging to each sampled patient. The point estimate is the difference in metrics recomputed on the pooled unique out-of-fold slides; it is not the mean of the five split-level differences. The percentile intervals quantify test-sample uncertainty and do not measure variation across new training seeds. The 12 intervals are nominal, unadjusted intervals.

- **BRCA4:** 517 unique test slides from 502 patients; no patient appeared in more than one test split, and no patient crossed train/validation/test roles within a split. Each patient contributed at most two slides.
- **TCGA-Lung:** 1,016 unique test slides from 921 patients; no patient appeared in more than one test split, and no patient crossed roles within a split. Each patient contributed at most ten slides.
- **BRACS3:** 270 test appearances but 218 unique slides; 52 slide appearances were repeats and 48 patients appeared in more than one test split. It was excluded from unique-OOF patient bootstrap.
- **BRACS7:** 535 unique test slides were present, but the available master CSV has no case identifier, so patient-cluster resampling could not be verified.

Some nominal bootstrap intervals exclude zero, including BRCA4/PLIP AUC against MAP-MIL (pooled OOF difference -2.778 pp; 95% CI -5.036 to -0.556) and TCGA-Lung/PLIP AUC against CoD-MIL (+0.527 pp; 95% CI +0.009 to +1.072). These are unadjusted test-sample intervals and must not be presented as evidence of training stability or as multiplicity-corrected conclusions.

## Provenance and design limitations

- The BRACS3/PLIP PSM-MIL source that reproduces the paper's values is in the local `plip/results` archive. A same-named run under `实验结果汇总` is older and does not reproduce the table. The exact source override is recorded in the analysis script and manifests. The BRACS3/PLIP MAP-MIL comparator was likewise sourced from its paper-matching local run.
- The BRACS3 `No Text Guidance` configuration selected checkpoints by validation loss; the Full, Random Text, and Class-shuffled Text configurations used validation AUC. That comparison changes the checkpoint-selection rule as well as the model condition.
- The BRACS7 class-shuffle generator and metadata record a fixed prototype permutation. The corresponding BRACS3 and BRCA4 class-shuffled feature tensors and run configurations exist, but generator/permutation metadata was not found in their local `text_controls` folders. Their exact permutation provenance remains unresolved.
- The model's text intent is a softmax-weighted sum over prototype rows. A consistent row permutation leaves this forward intent unchanged at fixed parameters because the similarity weights and prototype vectors are permuted together. The text classifier still associates output rows with fixed class labels, so class shuffling changes that mapping; training gradients can also alter the shared projection and indirectly affect the gate. The existing control therefore does not isolate the effect of class-to-prototype correspondence in the modulation pathway.
- No additional seeds were trained in this execution. The original seed/configuration records are not a substitute for the requested new matched seeds, so the reviewer's training-stability request remains open.

## Reproducibility files

- `analyze_reviewer5_comment2.py` — split-score recovery, paired membership checks, exact tests, Holm adjustment, and input hashes.
- `patient_bootstrap_reviewer5_comment2.py` — patient-role audit and patient-cluster bootstrap. Its one-pass split-file reader was corrected before the final run; the resulting audit now contains nonzero counts.
- `reviewer5_comment2_analysis/analysis_environment.json` and `patient_bootstrap_environment.json` — software versions and statistical settings.
- `reviewer5_comment2_analysis/analysis_script_manifest.csv` — SHA-256 hashes for the analysis scripts and environment records.
- `reviewer5_comment2_analysis/input_manifest.csv` and `patient_bootstrap_manifest.csv` — local input aliases, byte sizes, and SHA-256 hashes; raw prediction files and model weights are not included in this repository.
- `reviewer5_comment2_analysis/run_config_audit.csv`, `split_audit.csv`, `patient_split_audit.csv`, and `implementation_audit.csv` — configuration, split, patient, and class-shuffle audits.
- `Supplementary_Table_S1_Table1_Paired_Tests.csv` and `table1_fold_differences.csv` — Table 1 summary and all five split differences.
- `Supplementary_Table_S2_Ablation_Paired_Tests.csv` and `table2_fold_differences.csv` — Table 2 summary and all five split differences.
- `Supplementary_Table_S3_Patient_Cluster_Bootstrap.csv` — eligible patient-level intervals.

To reproduce on the source machine, set `BSPC_RESULTS_ROOT` and the four `BSPC_*_METADATA` variables to the local paths used for this audit, then run the two scripts with the candidate roots recorded in the task history. No model training is performed by either script.

The audited source paths and commands were:

```powershell
$env:BSPC_RESULTS_ROOT = 'C:\Users\Administrator\Desktop\实验结果汇总'
$env:BSPC_BRACS7_METADATA = 'C:\Users\Administrator\Desktop\new spilt\bracs7_master.csv'
$env:BSPC_BRACS3_METADATA = 'D:\bracs7\TTTT\TPPR-MIL - plip\dataset_csv\bracs3_master.csv'
$env:BSPC_BRCA4_METADATA = 'C:\Users\Administrator\Desktop\实验结果汇总\brca4-conch\数据集划分\BRCA_Molecular_PAM50_4class.csv'
$env:BSPC_TCGA_METADATA = 'C:\Users\Administrator\Desktop\tcga-split\TCGA_Lung_available_1016_main.csv'

python rebuttal\analyze_reviewer5_comment2.py `
  --candidate-root 'C:\Users\Administrator\Desktop\plip\results' `
  --candidate-root 'D:\bracs7\TTTT\TPPR-MIL - plip\dataset_csv' `
  --candidate-root 'C:\Users\Administrator\Desktop\tcga-split' `
  --candidate-root 'C:\Users\Administrator\Desktop\new spilt' `
  --out-dir rebuttal\reviewer5_comment2_analysis

python rebuttal\patient_bootstrap_reviewer5_comment2.py `
  --candidate-root 'C:\Users\Administrator\Desktop\plip\results' `
  --candidate-root 'D:\bracs7\TTTT\TPPR-MIL - plip\dataset_csv' `
  --candidate-root 'C:\Users\Administrator\Desktop\tcga-split' `
  --candidate-root 'C:\Users\Administrator\Desktop\new spilt' `
  --analysis-dir rebuttal\reviewer5_comment2_analysis `
  --replicates 2000
```

The copied supplementary tables are byte-for-byte copies of the corresponding generated summaries. `table1_fold_differences.csv` and `table2_fold_differences.csv` contain the individual paired split differences.
