# Reviewer 5, Comment 2 — paired tests and ablation stability

> **Status (2026-12-14):** The original split-level paired tests and source audit are complete. The priority matched-seed phase is also complete: 80/80 runs across BRACS7 and BRACS3, with four variants, five original splits, and model seeds 2022 and 2023. See `reviewer5_comment2_results.md`, `reviewer5_comment2_response_draft.md`, and the matched-seed artifacts listed there. The new runs are descriptive stability evidence only; they do not turn the five overlapping/reused split partitions into additional independent test cohorts.

## Reviewer concern

The reviewer requests paired statistical tests against the strongest baselines and repeated ablation experiments with additional random seeds. The concern is that some Table 1 AUC differences are small relative to the reported standard deviations, while Table 2 control variants change rank across datasets.

## Phase 0 — audit the experimental records

Before calculating statistics, locate and verify:

- the five split definitions and whether they are five-fold CV or five repeated train/validation/test partitions;
- a stable split identifier and the patient/WSI membership of each split;
- the per-split score for every method, task, encoder, and metric;
- confirmation that methods being compared use the same test cases within each split;
- training seeds, checkpoints, validation-based model selection, and any missing or failed runs;
- per-slide probabilities and patient IDs, if out-of-fold predictions were saved.

Use the per-split results or recompute scores from saved predictions. **Means and standard deviations in the paper are insufficient to recover a paired test**, because the paired differences and their covariance are unknown. Do not infer p-values from Table 1 or Table 2 summary statistics.

Keep the split unit and patient grouping explicit. If the five partitions reuse patients or have overlapping training sets, report that dependence as a limitation of split-level inference. Do not treat repeated appearances of the same patient as independent observations.

## Phase 1 — Table 1 baseline comparisons

For each dataset, encoder, and metric, compare PSM-MIL against the baseline with the highest reported mean for that same setting and metric. Keep the baseline choice fixed for all five paired splits. If baseline means tie, retain all tied baselines or state a predeclared tie-breaking rule. This is a post hoc comparison based on the reported table and should be described as exploratory.

The reviewer’s highlighted AUC comparisons are:

| Setting | PSM-MIL AUC | Baseline | Baseline AUC | Mean difference |
|---|---:|---|---:|---:|
| BRACS7, CONCH | 87.05 | MAP-MIL | 86.27 | +0.78 pp |
| BRCA4, CONCH | 83.89 | MAP-MIL | 83.18 | +0.71 pp |
| BRACS3, PLIP | 87.56 | MAP-MIL | 87.49 | +0.07 pp |

Also test the strongest-baseline comparisons for BACC and macro F1, because the reviewer frames the question as applying to the comparative results generally. This yields 24 primary comparisons before accounting for tied baselines: four tasks × two encoders × three metrics.

For every comparison:

1. Align the five scores by split ID and calculate the five paired differences, PSM-MIL minus baseline.
2. Report all five differences, their mean and standard deviation, a 95% confidence interval for the mean paired difference, the test statistic, raw p-value, and multiplicity-adjusted p-value.
3. Use a two-sided paired Wilcoxon signed-rank test as the primary analysis. Report the exact method and handling of zero differences or ties. A paired t-test may be included as a sensitivity analysis if its assumptions are reasonable, with t, degrees of freedom, and p-value reported.
4. Apply Holm correction across the Table 1 comparison family. Make clear that the baseline was chosen from the observed mean results.
5. Do not describe a numerical lead as statistically significant unless the adjusted result supports that statement.

With only five nonzero paired differences, the smallest attainable two-sided exact Wilcoxon p-value is 0.0625. Therefore, this test alone cannot reach p < 0.05 with n = 5. A nonsignificant result should be reported as inconclusive evidence at this sample size, rather than as proof of equivalence. Overlap between split training sets further limits the interpretation of p-values.

If per-slide out-of-fold probabilities are available for the same patients, add a paired patient-level bootstrap confidence interval for the metric difference using shared resamples for both methods and resampling at the patient level. State whether each patient contributes exactly one out-of-fold prediction. This estimates test-sample uncertainty and does not replace the split-level analysis of training variability. If the test sets overlap, preserve the split structure and prevent duplicate patient appearances from being treated as independent.

## Phase 2 — Table 2 paired ablation comparisons

Use paired split-wise scores to compare the full model with the three controls most relevant to the reviewer’s concern:

- Random Semantic;
- Class-shuffled Semantic;
- No Semantic Prior.

Also directly test Class-shuffled versus Random Semantic and Class-shuffled versus No Semantic Prior. Report AUC, BACC, and macro F1 on BRACS7, BRACS3, and BRCA4. Treat BACC and macro F1 as the main endpoints for the reviewer’s threshold-dependent-metric concern, and AUC as a separate ranking metric. Apply Holm correction across the predeclared ablation comparison family and report effect sizes and uncertainty, not p-values alone.

The published means show why interpretation must be cautious. On BRACS7, Class-shuffled exceeds Random Semantic by 1.51 BACC points and 2.53 macro-F1 points, and exceeds No Semantic Prior by 1.11 and 0.45 points. On BRACS3, Class-shuffled is below Random Semantic by 3.21 BACC points and 3.94 macro-F1 points, and below No Semantic Prior by 6.06 and 5.55 points. These are differences between reported means, not paired-test results.

Audit the Class-shuffled implementation before rerunning. A consistent permutation of prototype indices and their corresponding similarity weights leaves a sum of the form q = sum_c beta_c t_c unchanged. Verify what is actually shuffled, which pathways use the shuffled mapping, and whether the intervention changes the intended class-to-prototype correspondence. If the existing implementation is functionally invariant for semantic modulation, document that limitation and treat any corrected control as a new experiment. Do not relabel old results as if they came from a changed implementation.

Across BRACS7 semantic ablations, the reported AUC means span 86.06–87.05%, with SDs of approximately 0.81–1.69 points. Report this limited AUC separation alongside BACC and macro-F1 results, and avoid attributing all changes exclusively to correct semantic correspondence unless the controls support that conclusion.

## Phase 3 — additional random-seed runs

Repeat four core variants:

1. Full PSM-MIL.
2. Random Semantic.
3. Class-shuffled Semantic.
4. No Semantic Prior.

Use the same five splits, feature cache, preprocessing, model-selection rule, optimizer settings, and training schedule as the original ablation. Run three matched training seeds per split in total, counting the original run only when its seed and configuration can be verified. Add two new seeds.

| Scope | Variants × splits × two added seeds | Additional training runs |
|---|---:|---:|
| Minimum priority: BRACS7 and BRACS3 | 4 × 5 × 2 × 2 datasets | 80 |
| Recommended if compute permits: add BRCA4 | 4 × 5 × 2 × 3 datasets | 120 |

Pair the same split and seed across variants. Record the model-initialization seed separately from the random-prototype or class-permutation seed. Define those controls deterministically and save the sampled vectors and permutations. Report split-level and seed-level variability separately. Do not treat 15 split-seed runs as 15 independent test cohorts. For inference, average the matched seed runs within each split and retain the five split-level paired differences, with the n = 5 limitation stated. If runs fail, document them and do not silently replace or omit them.

## Deliverables

Prepare and commit:

- Supplementary Table S1 with Table 1 paired comparisons and raw split-level differences;
- Supplementary Table S2 with paired ablation contrasts;
- Supplementary Table S4 with per-split, per-seed ablation results and variability summaries (S3 is already used for patient-cluster bootstrap intervals);
- the analysis script, input-file schema, software versions, and commands needed to reproduce the tables;
- an updated point-by-point response that reports the actual tests, confidence intervals, corrected p-values, seed counts, and limitations.

The plan above records the pre-execution protocol. Report only outcomes present in the audited files; do not infer significance from the repeated seeds or invent missing fold scores, p-values, confidence intervals, or training outcomes.
