# BRCA4 MGPATH-CONCH 30-epoch metrics

Completed five-fold BRCA4 run with seed 2023, maximum 30 epochs, and early stopping disabled. This archive contains fold metrics, run configuration, and successful per-fold training logs. Model weights, WSI, feature tensors, and per-slide prediction files are excluded.

## Test-fold results

Values are mean ¡À sample standard deviation across the five fixed folds. Population standard deviations are also recorded in `metrics_summary.json`.

| Metric | Mean ¡À sample SD |
| --- | ---: |
| AUC (macro OvR) | 0.804706 ¡À 0.035639 |
| BAcc | 0.562733 ¡À 0.075035 |
| Macro-F1 | 0.563829 ¡À 0.067788 |

`metrics_per_fold.csv` contains the fold-level values and test counts. AUC is macro one-vs-rest ROC AUC. BAcc is the macro-average of class recalls. Macro-F1 uses `average=macro`. BAcc and Macro-F1 were computed from the saved per-slide labels and probability vectors, using argmax predictions. The AUC and Macro-F1 values match the run's saved per-fold summaries.

The five folds are cross-validation folds under one seed, not five independent random-seed replications.
