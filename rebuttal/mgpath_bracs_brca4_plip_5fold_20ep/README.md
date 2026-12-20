# MGPATH-PLIP results on BRACS3, BRACS7, and BRCA4

This archive records five fixed folds per dataset, trained for 20 epochs with seed 2023. The run settings and multiclass compatibility adjustments are documented in [RUN_PROTOCOL.md](RUN_PROTOCOL.md) and [run_protocol.json](run_protocol.json).

## Fold-mean results

Values are mean ± sample standard deviation across the five supplied folds. Fold variation is descriptive and does not represent independent-seed uncertainty.

| Dataset | Accuracy | Balanced accuracy | Macro-F1 | Macro-AUC (OvR) |
|---|---:|---:|---:|---:|
| BRACS3 | 0.6741 ± 0.0534 | 0.5735 ± 0.0534 | 0.5636 ± 0.0771 | 0.8183 ± 0.0180 |
| BRACS7 | 0.4000 ± 0.0320 | 0.3181 ± 0.0245 | 0.2739 ± 0.0251 | 0.7646 ± 0.0144 |
| BRCA4 | 0.5230 ± 0.0660 | 0.4129 ± 0.0648 | 0.3971 ± 0.0772 | 0.7496 ± 0.0375 |

## Interpretation notes

- The BRACS3 test memberships overlap across fixed folds, so the fold statistics must not be treated as independent repetitions.
- The pinned MGPATH implementation uses binary optimal transport. A run-local adapter extends its Sinkhorn calculation to the multiclass class count.
- Some BRACS7 validation folds omit a class. Validation AUC uses the classes represented in that fold. Test AUC uses the full one-vs-rest macro calculation.
- For BRCA4, four-nearest-neighbor graphs were used for 102 slides whose 5x coordinates did not yield regular grid spacing.

## Contents

- `summaries/` contains per-fold metrics and their summary.
- `results/` contains per-fold prediction dictionaries with labels and class probabilities.
- `logs/` contains successful per-fold training logs and runner logs.
- The protocol, input manifest, status snapshots, and run scripts record provenance.
- Model checkpoints, PLIP feature caches, and raw whole-slide images are excluded from this Git archive.
- `SHA256SUMS.txt` provides checksums for the archived files except itself.
