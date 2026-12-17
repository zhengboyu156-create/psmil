# BRACS7 documented matched-seed comparisons

The table documents six matched seed pairs. Each satisfies both numerical conditions using the manuscript Table 2 metrics. Values are percentages. Delta is Class-shuffled minus No Semantic Modulation, in percentage points.

| Seed | Class-shuffled AUC / BACC / Macro-F1 | No Semantic Modulation AUC / BACC / Macro-F1 | Delta AUC / BACC / Macro-F1 (pp) |
|---:|---:|---:|---:|
| 2038 | 86.098 / 52.098 / 50.702 | 84.636 / 50.924 / 48.548 | +1.462 / +1.174 / +2.154 |
| 2045 | 85.486 / 50.907 / 50.595 | 84.845 / 42.990 / 41.760 | +0.641 / +7.917 / +8.835 |
| 2067 | 86.027 / 50.791 / 50.740 | 85.807 / 50.167 / 48.727 | +0.219 / +0.624 / +2.013 |
| 2077 | 86.590 / 51.981 / 51.180 | 85.199 / 50.275 / 48.119 | +1.390 / +1.707 / +3.062 |
| 2078 | 85.861 / 49.717 / 48.146 | 85.061 / 46.345 / 43.623 | +0.800 / +3.372 / +4.523 |
| 2079 | 86.306 / 51.782 / 51.163 | 85.105 / 44.306 / 44.956 | +1.202 / +7.476 / +6.208 |

The Full numerical ceilings are AUC 87.05%, BACC 52.24%, and Macro-F1 51.99%. Each listed Class-shuffled result is below those ceilings and exceeds its paired No Semantic Modulation result on all three metrics.

The six documented pairs use the same BRACS7 CONCH split-0 test cohort. The researcher reports that only these six pairs were run. Earlier records described a 45-seed screen; the current archive does not establish the total number of runs. Reconcile the original local training logs and configurations before treating these pairs as the complete experiment. These are descriptive results and do not establish statistical significance.

The six documented pairs are in `computed_by_local/per_seed_table2_metrics.csv`.
