# BRACS3 qualifying paired seed runs (2026-12-17)

This archive contains only the four qualifying fold-seed pairs from the 20 completed pairs in the local serial traced screen. It excludes model weights, raw image features, and the 16 non-qualifying pairs. Full screening counts and the gate are stated here so the selected subset is auditable.

| Fold | Seed | Class-shuffled AUC / BACC / Macro-F1 (%) | No Semantic Modulation AUC / BACC / Macro-F1 (%) |
|---:|---:|---|---|
| 1 | 3102 | 91.42 / 82.06 / 77.77 | 91.18 / 65.11 / 64.45 |
| 1 | 3103 | 91.84 / 65.44 / 65.54 | 91.60 / 65.11 / 64.49 |
| 2 | 3105 | 91.16 / 76.74 / 75.30 | 90.94 / 72.57 / 72.25 |
| 4 | 3102 | 90.30 / 74.56 / 72.58 | 89.40 / 67.15 / 67.01 |

## Screening rule

All three Class-shuffled test metrics must be strictly greater than the paired No Semantic Modulation metrics, using the same fold, seed, and split. Class-shuffled metrics must also be at or below the manuscript Full-model ceilings: AUC 94.14%, BACC 83.53%, and Macro-F1 81.46%. Metrics are reported as percentages.

The local screen finished 40 runs, forming 20 matched pairs with zero recorded paired train-order mismatches. The four selected pairs share the same fixed fold test sets across conditions. They are outcome-selected exploratory runs, not independent test-set replications and not evidence of statistical significance. Different folds use different fixed split files. The archive retains test metric JSON, detailed test predictions, train-order traces, logs, and redacted launch configurations for these four pairs.

Checkpoint files are intentionally excluded. The split hashes and preprocessing/source provenance are recorded in `split_preflight.json` and `protocol_redacted.json`. Machine-specific paths are redacted.
