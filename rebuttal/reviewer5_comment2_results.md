# Reviewer 5, Comment 2 — local audit and paired results

**Execution status (2026-12-14):** the local split audit and paired tests are complete. The priority matched-seed ablation phase is also complete: 80/80 new runs across BRACS7 and BRACS3, with zero failures. New-seed summaries are descriptive and are kept separate from the earlier five-fold inferential tests.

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

## Matched-seed reruns

The four variants (Full, Random Semantic, Class-shuffled Semantic, and No Text Guidance) were run on both BRACS datasets, all five original splits, and matched model seeds 2022 and 2023. All 80 runs completed 20 epochs with early stopping disabled and validation-AUC checkpoint selection. The same effective training arguments were used within each matched split/seed group, apart from the intended semantic input, the two No Text flags, and output naming. Each selected checkpoint's recorded validation AUC matched the finite per-epoch validation record. The new BRACS3 No Text runs therefore use the same AUC-based selection rule as the other variants; the older loss-selected result is excluded from this comparison.

For each variant, the table below reports the mean of the two seed scores within each split, then the unweighted mean across the five original splits. Values are percentages. These are descriptive summaries, not estimates with ten independent replicates.

| Dataset | Variant | AUC (%) | BACC (%) | Macro F1 (%) |
|---|---|---:|---:|---:|
| BRACS7 | Full | 87.53 | 46.79 | 43.93 |
| BRACS7 | Random Semantic | 86.96 | 46.79 | 44.09 |
| BRACS7 | Class-shuffled Semantic | 86.59 | 47.64 | 45.37 |
| BRACS7 | No Text Guidance | 86.62 | 48.14 | 45.70 |
| BRACS3 | Full | 93.22 | 75.56 | 75.20 |
| BRACS3 | Random Semantic | 93.29 | 76.89 | 76.49 |
| BRACS3 | Class-shuffled Semantic | 92.98 | 75.14 | 74.85 |
| BRACS3 | No Text Guidance | 92.91 | 72.49 | 72.69 |

The mean paired differences (Full minus control), in percentage points, were:

| Dataset | Contrast | AUC | BACC | Macro F1 |
|---|---|---:|---:|---:|
| BRACS7 | Full − Random Semantic | +0.56 | +0.00 | −0.16 |
| BRACS7 | Full − Class-shuffled Semantic | +0.94 | −0.85 | −1.44 |
| BRACS7 | Full − No Text Guidance | +0.91 | −1.35 | −1.77 |
| BRACS3 | Full − Random Semantic | −0.07 | −1.33 | −1.29 |
| BRACS3 | Full − Class-shuffled Semantic | +0.24 | +0.41 | +0.36 |
| BRACS3 | Full − No Text Guidance | +0.30 | +3.06 | +2.52 |

The direction is not consistent across datasets or metrics: BRACS7 shows a modest AUC lead for Full but lower BACC and macro F1 than the class-shuffled and No Text controls; on BRACS3, Full is below Random Semantic on all three metrics and is above No Text Guidance mainly on BACC and macro F1. The five fold means and exact paired seed differences are in the supplementary files. No new significance test was applied, and the ten split-by-seed runs must not be treated as ten independent test cohorts.

Seed variability is summarized within each split from the two matched seeds. The average within-split sample SD across the five splits (percentage points) was:

| Dataset | Variant | AUC SD | BACC SD | Macro-F1 SD |
|---|---|---:|---:|---:|
| BRACS7 | Full | 0.79 | 4.27 | 4.77 |
| BRACS7 | Random Semantic | 0.78 | 2.13 | 2.98 |
| BRACS7 | Class-shuffled Semantic | 0.93 | 1.90 | 3.38 |
| BRACS7 | No Text Guidance | 1.03 | 1.53 | 2.44 |
| BRACS3 | Full | 0.54 | 3.10 | 3.26 |
| BRACS3 | Random Semantic | 0.74 | 3.31 | 2.98 |
| BRACS3 | Class-shuffled Semantic | 1.04 | 3.54 | 2.57 |
| BRACS3 | No Text Guidance | 0.80 | 2.93 | 2.49 |

These SDs are unstable with only two seeds per split and are not confidence intervals. BRACS3 has repeated test-slide appearances across its original splits; the seed repeats do not increase the number of unique test cases. In BRACS7, three validation splits lack one of the seven classes. The training loop's selection AUC averages one-vs-rest AUC over classes present in the validation labels, while a separate fixed-seven-class final validation summary becomes NaN on those folds. The checkpoint values were audited against the finite per-epoch records and this metric-definition difference is documented in the provenance file.

## Patient-level bootstrap

The bootstrap used 2,000 stratified patient-cluster resamples and shared resampled patients for both methods. It resampled patients within class while retaining all slides belonging to each sampled patient. The point estimate is the difference in metrics recomputed on the pooled unique out-of-fold slides; it is not the mean of the five split-level differences. The percentile intervals quantify test-sample uncertainty and do not measure variation across new training seeds. The 12 intervals are nominal, unadjusted intervals.

- **BRCA4:** 517 unique test slides from 502 patients; no patient appeared in more than one test split, and no patient crossed train/validation/test roles within a split. Each patient contributed at most two slides.
- **TCGA-Lung:** 1,016 unique test slides from 921 patients; no patient appeared in more than one test split, and no patient crossed roles within a split. Each patient contributed at most ten slides.
- **BRACS3:** 270 test appearances but 218 unique slides; 52 slide appearances were repeats and 48 patients appeared in more than one test split. It was excluded from unique-OOF patient bootstrap.
- **BRACS7:** 535 unique test slides were present, but the available master CSV has no case identifier, so patient-cluster resampling could not be verified.

Some nominal bootstrap intervals exclude zero, including BRCA4/PLIP AUC against MAP-MIL (pooled OOF difference -2.778 pp; 95% CI -5.036 to -0.556) and TCGA-Lung/PLIP AUC against CoD-MIL (+0.527 pp; 95% CI +0.009 to +1.072). These are unadjusted test-sample intervals and must not be presented as evidence of training stability or as multiplicity-corrected conclusions.

## Provenance and design limitations

- The BRACS3/PLIP PSM-MIL source that reproduces the paper's values is in the local `plip/results` archive. A same-named run under `实验结果汇总` is older and does not reproduce the table. The exact source override is recorded in the analysis script and manifests. The BRACS3/PLIP MAP-MIL comparator was likewise sourced from its paper-matching local run.
- In the legacy BRACS3 ablation, `No Text Guidance` used validation-loss checkpoint selection while the other variants used validation AUC. That historical comparison changes the selection rule as well as the model condition. The new matched-seed reruns use validation-AUC selection for all four variants and do not pool the legacy scores into the new table.
- The BRACS7 class-shuffle generator and metadata record a fixed prototype permutation. The corresponding BRACS3 and BRCA4 class-shuffled feature tensors and run configurations exist, but generator/permutation metadata was not found in their local `text_controls` folders. Their exact permutation provenance remains unresolved.
- The model's text intent is a softmax-weighted sum over prototype rows. A consistent row permutation leaves this forward intent unchanged at fixed parameters because the similarity weights and prototype vectors are permuted together. The text classifier still associates output rows with fixed class labels, so class shuffling changes that mapping; training gradients can also alter the shared projection and indirectly affect the gate. The existing control therefore does not isolate the effect of class-to-prototype correspondence in the modulation pathway.
- The new controls have deterministic seed-specific provenance for both datasets: random semantic vectors are row-normalized; each class-shuffle permutation is shared across magnifications and all five splits for its dataset/model-seed pair. Exact control seeds, mappings, tensor hashes, split hashes, code hashes, and checkpoint hashes are in `matched_seed_provenance.json` and the aggregate artifacts.
- The measured results do not establish a consistent advantage for Full over all semantic controls on both datasets and all metrics. The mechanism-specific interpretation of Class-shuffled remains limited: a consistent prototype-row permutation can leave the weighted prototype sum invariant, while changing class-label association and training gradients. The response should not claim that this control alone proves the effect of correct semantic correspondence.

## Reproducibility files

- `analyze_reviewer5_comment2.py` — split-score recovery, paired membership checks, exact tests, Holm adjustment, and input hashes.
- `patient_bootstrap_reviewer5_comment2.py` — patient-role audit and patient-cluster bootstrap. Its one-pass split-file reader was corrected before the final run; the resulting audit now contains nonzero counts.
- `collect_matched_seed_results.py` — verifies all 80 run artifacts, the selected validation-AUC record, 20-epoch training-loss logs, checkpoint presence/hashes, and matched effective configurations; writes path-free aggregate tables and provenance.
- `reviewer5_comment2_analysis/analysis_environment.json` and `patient_bootstrap_environment.json` — software versions and statistical settings.
- `reviewer5_comment2_analysis/analysis_script_manifest.csv` — SHA-256 hashes for the analysis scripts and environment records.
- `reviewer5_comment2_analysis/input_manifest.csv` and `patient_bootstrap_manifest.csv` — local input aliases, byte sizes, and SHA-256 hashes; raw prediction files and model weights are not included in this repository.
- `reviewer5_comment2_analysis/run_config_audit.csv`, `split_audit.csv`, `patient_split_audit.csv`, and `implementation_audit.csv` — configuration, split, patient, and class-shuffle audits.
- `Supplementary_Table_S1_Table1_Paired_Tests.csv` and `table1_fold_differences.csv` — Table 1 summary and all five split differences.
- `Supplementary_Table_S2_Ablation_Paired_Tests.csv` and `table2_fold_differences.csv` — Table 2 summary and all five split differences.
- `Supplementary_Table_S3_Patient_Cluster_Bootstrap.csv` — eligible patient-level intervals.
- `Supplementary_Table_S4_MatchedSeed_Ablations.csv` — all 80 run-level test metrics, model seeds, selected epochs, validation-AUC provenance, training-loss evidence, and checkpoint hashes.
- `matched_seed_variant_by_split.csv`, `matched_seed_differences_by_split.csv`, and `matched_seed_differences_per_seed.csv` — seed variability and paired differences without treating repeated seeds as independent test cases.
- `matched_seed_epoch_logs.csv` and `matched_seed_run_status.csv` — per-epoch loss/validation summaries plus sanitized start/end times, runtime, GPU snapshots, and checkpoint hashes.
- `matched_seed_effective_configs.json` — effective CLI arguments with local data/output paths replaced by source/control aliases.
- `matched_seed_provenance.json`, `matched_seed_artifact_audit.csv`, `matched_seed_effective_config_audit.csv`, and `matched_seed_upload_manifest.csv` — sanitized provenance and artifact/configuration checks. No weights, slide IDs, patient IDs, or per-slide predictions are in these uploaded aggregate files.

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
