# Reviewer 4, Comment 5 per-class metrics

## Scope and files

This audit recomputes class-wise Precision, Recall, F1, and support from saved five-fold test predictions. It prioritizes PSM-MIL on BRACS7, then includes PSM-MIL on the other datasets where saved predictions were available. MAP-MIL is included as the principal Table 1 comparator. Saved CoD-MIL probability outputs for BRACS7 are reported separately because their archived aggregate results do not reproduce the Table 1 row.

- `per_fold_metrics.csv` contains each fold and class. Metrics are percentages and support is an integer count.
- `summary_by_class.csv` contains the mean and population standard deviation across the five folds, plus per-fold support summaries.
- `table1_reproduction_check.csv` compares five-fold AUC, BACC, and macro-F1 mean and population SD against the manuscript values.
- `bracs7_udh_fea_error_patterns.csv` records the per-fold confusions for UDH and FEA without slide identifiers.
- `archived_codmil_table1_alignment.csv` records the BRACS7 archived CoD-MIL version and its Table 1 mismatch.
- `coverage_and_limitations.csv` lists aligned, available-but-unaligned, and missing source combinations.
- `label_and_partition_consistency.csv` and `test_split_overlap_counts.csv` summarize partition overlap and label consistency using counts only.
- `class_mapping.json` records the ordered class names and the hashed manifest used to verify the class-index map.
- `source_hash_manifest.csv` records SHA-256 hashes for every prediction, fold metric, split file, label manifest, and relevant CoD-MIL summary file used.
- `../collect_reviewer4_per_class.py` is the reproducible calculation script.
- `reviewer_response_draft.md` is a draft response. It assumes the supplementary table will be inserted into the manuscript. The manuscript itself has not yet been edited in this task.

## BRACS7 PSM-MIL result

Values below are mean ± population SD across five folds. Supports sum to the 535 unique BRACS7 test slides because the five test partitions are disjoint.

| Class | Support | CONCH Precision | CONCH Recall | CONCH F1 | PLIP Precision | PLIP Recall | PLIP F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Type_N | 39 | 52.38 ± 22.63 | 39.52 ± 22.57 | 44.57 ± 23.29 | 47.78 ± 7.54 | 42.66 ± 18.29 | 42.08 ± 9.50 |
| Type_PB | 145 | 62.73 ± 8.46 | 77.67 ± 9.02 | 69.16 ± 8.00 | 59.47 ± 11.11 | 62.81 ± 16.46 | 58.33 ± 2.96 |
| Type_UDH | 70 | 31.95 ± 18.36 | 30.62 ± 18.04 | 31.22 ± 18.14 | 22.51 ± 7.21 | 37.87 ± 28.16 | 25.67 ± 14.72 |
| Type_FEA | 41 | 55.91 ± 24.38 | 28.33 ± 14.76 | 32.87 ± 12.72 | 9.00 ± 11.14 | 5.33 ± 6.86 | 6.49 ± 8.05 |
| Type_ADH | 48 | 47.00 ± 17.03 | 38.80 ± 10.54 | 40.17 ± 11.35 | 32.95 ± 18.21 | 27.24 ± 11.32 | 27.51 ± 12.60 |
| Type_DCIS | 61 | 54.08 ± 11.74 | 58.38 ± 14.60 | 55.65 ± 11.40 | 49.86 ± 21.53 | 39.63 ± 14.51 | 43.51 ± 16.37 |
| Type_IC | 131 | 88.50 ± 5.70 | 92.35 ± 2.46 | 90.33 ± 3.95 | 80.77 ± 4.67 | 84.02 ± 2.35 | 82.30 ± 3.09 |

UDH and FEA have substantially lower F1 than Type_IC in both feature settings. The most frequent UDH error was Type_PB in CONCH and PLIP. FEA errors were distributed across Type_PB, UDH, ADH, and DCIS in CONCH. For PLIP, FEA was most often confused with UDH, followed by Type_PB. These are descriptive patterns from the saved predictions. They do not establish a causal explanation for the errors.

## Source alignment and coverage

Thirteen of the sixteen PSM-MIL and MAP-MIL dataset/encoder rows have five-fold AUC, BACC, and macro-F1 means and population SDs that reproduce Table 1 after rounding to two decimals. For included PSM-MIL and MAP-MIL folds, the recomputed macro-F1 matches the selected per-fold metric file. The script stores selection criterion and selected epoch where the source artifact recorded them. CoD-MIL is handled separately because its per-fold predictions have no surviving selected-metric file for this cross-check.

The following saved prediction sets are present but do not reproduce their Table 1 rows:

- BRACS3 with PLIP for PSM-MIL. Its saved means are 86.55% AUC, 67.98% BACC, and 68.22% macro-F1, versus 87.56%, 70.15%, and 70.56% in the manuscript.
- BRACS3 with PLIP for MAP-MIL. Its saved means are 86.37%, 71.53%, and 70.61%, versus 87.49%, 70.91%, and 70.37% in the manuscript.
- TCGA-Lung with PLIP for MAP-MIL. Its saved means are 96.29%, 90.19%, and 90.17%, versus 94.26%, 87.61%, and 89.16% in the manuscript.
- BRACS7 CoD-MIL. Both encoders have complete saved probability pickles. The surviving summary labels them as an old/new 107-test split, and the selected-checkpoint rule is absent. Their per-class metrics are therefore separated from the Table 1 comparison. The archived aggregate results also differ from the manuscript row.

BRACS7, BRCA4, and TCGA-Lung test partitions are pairwise disjoint across their five folds in the audited artifacts. BRACS3 uses five test partitions of 54 slides with overlap. The five partitions contain 218 unique slides, each pair overlaps by up to 11 slides, and all ten fold pairs overlap. Per-fold means and SDs are therefore reported without treating the fold rows as independent test samples. No pooled confusion matrix is provided.

## Metric and privacy conventions

For each fold and class, Precision is TP/(TP+FP), Recall is TP/(TP+FN), and F1 is the harmonic mean of Precision and Recall. A zero denominator returns zero (`zero_division=0`). The fold macro-F1 is the arithmetic mean of the class F1 values. Mean and SD are calculated across the five fold-level class metrics, using population SD (`ddof=0`) to match the manuscript convention. Support is the number of true samples of that class in that fold. `support_sum_across_folds` is a sum of fold supports and is not necessarily a unique-sample count when partitions overlap.

The output was scanned for slide IDs, patient identifiers, and per-example prediction arrays before packaging. No weights, images, IDs, or per-slide predictions are included.
