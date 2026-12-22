# BRACS7 MGPATH-CONCH 30-epoch run

Completed five fixed folds with seed 2023, a 30-epoch budget, and early stopping disabled. The run uses precomputed 512D CONCH features with the local MGPATH-CONCH adapter. It is an adapted implementation, not an unmodified official MGPATH reproduction.

## Test-fold metrics

Values are mean ± sample standard deviation across the five fixed folds. Population SD is also recorded in `metrics_summary.json`.

| Metric | Mean ± sample SD |
| --- | ---: |
| AUC (macro OvR) | 0.833616 ± 0.025733 |
| BAcc | 0.444188 ± 0.066210 |
| Macro-F1 | 0.429247 ± 0.074172 |
| Accuracy | 0.545794 ± 0.059329 |

AUC is macro one-vs-rest. BAcc is macro-average class recall. Macro-F1 uses `average=macro`. Class predictions use argmax over saved class probabilities.

Fold 0 was retained from the earlier run. Folds 1-4 were completed sequentially under the same fixed splits and settings. An initial fold-1 attempt failed before training because the adapter input dimension did not match the 512D CONCH features. The adapter was corrected to 512D and the fold then completed. The fold-0 log is truncated before a later incomplete rerun attempt.

The archive contains metrics, run configuration and successful fold logs. Checkpoints, WSI, feature tensors and per-slide predictions are excluded. The five folds are not independent random-seed replications.
