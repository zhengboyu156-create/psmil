# BRACS3 MGPATH-CONCH 30-epoch run

This archive records the completed five-fold BRACS3 run with seed 2023 and a 30-epoch training budget. The archive contains per-fold metrics, split CSVs, saved prediction objects, the training log with trailing end-of-line whitespace removed, run configuration, and the adapter source used for this run. Model checkpoints, WSI, and feature tensors are excluded.

## Test-fold results

Values are mean ± population standard deviation across the five fixed folds. The standard deviation matches the upstream writer's `numpy.std` default (`ddof=0`). The sample standard deviation is also included in `metrics_summary.json` for reference.

| Metric | Mean ± population SD |
| --- | ---: |
| AUC (macro OvR) | 0.906738 ± 0.025386 |
| BAcc | 0.724622 ± 0.012963 |
| Macro-F1 | 0.714484 ± 0.009122 |
| Accuracy | 0.766667 ± 0.032288 |

BAcc was recomputed from each fold’s saved per-slide labels and probabilities using argmax predictions. The per-fold measurements are in `metrics_per_fold.csv` and the untouched upstream fold table is in `summary.csv`. In the upstream `result.csv`, the second row is labeled `var`, although the writer computes `numpy.std`, so those entries are standard deviations rather than variances.

## Run configuration

- Dataset size was 535 slides with 254 Benign, 89 Atypia, and 192 Malignant slides.
- Five folds used the `task_bracs3_100` split set.
- Seed was 2023 and `max_epochs` was 30.
- Optimizer was Adam with learning rate 0.0009.
- Dropout was enabled and weighted sampling was disabled.

## Method and scope

This run used the local `run_mgpath_conch_adapter.py` source included here. It uses precomputed CONCH text vectors and a learnable feature-space context residual. It does not instantiate the original token-level PLIP prompt encoder. The archived results should therefore be identified as this local MGPATH-CONCH adapter run, rather than an unmodified official MGPATH reproduction.

The five folds are cross-validation folds under one seed. They are not five independent random-seed replications.

## Correction to an earlier status message

The values AUC 0.9070, F1 0.7304, and accuracy 0.7926 belong to the separate 20-epoch BRACS3 run. The correct 30-epoch values are the ones shown above.
