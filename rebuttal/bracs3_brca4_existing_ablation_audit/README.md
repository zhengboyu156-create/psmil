# Existing BRACS3 and BRCA4 ablation audit

## Scope

Searched the local CONCH experiment archive under `C:\Users\Administrator\Desktop\实验结果汇总`. The audit compared the existing Class-shuffled Semantic and No Semantic Modulation runs by the manuscript's Table 2 metrics, using each fold's `test_best_paper_metrics_s*.json`. It verified same-fold split CSV hashes and read effective settings from `debug_logs/run_config.json`. The Full rows are treated only as numerical ceilings.

All candidates use seed 2021 and the same five split hashes within each dataset. They are five cross-validation folds, not five independent random seeds. None of the legacy runs preserves a training-order hash, so exact minibatch-order matching cannot be confirmed.

## Existing fold candidates

| Dataset | No-gate comparator | Class-shuffled mean AUC/BACC/F1m | No-gate mean AUC/BACC/F1m | Folds passing the numerical screen | Configuration notes |
|---|---|---|---|---:|---|
| BRACS3 | Table 2 row, `PAPER_SPLIT_AUX045_VALLOSS` | 93.199 / 71.746 / 70.299 | 93.493 / 79.636 / 77.403 | 1/5 | Same lambda 0.45 and early stopping. Class-shuffled selects by validation AUC. No-gate selects by validation loss. |
| BRACS3 | `CDRIVE_AUX045_VALAUC` | 93.199 / 71.746 / 70.299 | 93.386 / 77.432 / 76.199 | 1/5 | Same seed, splits, lambda 0.45, early stopping, and AUC checkpoint selection. `no_preload` and `disable_epoch_ckpt` differ. Training-order hashes are absent. |
| BRCA4 | Table 2 row, `PAPER_MATCH_MAINFULL` | 83.625 / 54.960 / 53.820 | 81.187 / 52.498 / 50.778 | 3/5 | Lambda differs, 0.45 versus 0.35. Early stopping is enabled for Class-shuffled and disabled for No Semantic Modulation. |
| BRCA4 | `CDRIVE` | 83.625 / 54.960 / 53.820 | 81.891 / 55.697 / 54.645 | 1/5 | Same seed, folds, early stopping, and AUC selection. Lambda differs, 0.45 versus 0.35. This comparator does not reproduce the manuscript's No Semantic Modulation row. |

The numerical screen requires all three Class-shuffled metrics to exceed No Semantic Modulation and none to exceed the Full reference. For BRACS3 the Full ceiling is 94.14 / 83.53 / 81.46%. For BRCA4 it is 83.89 / 62.26 / 61.76%. These Full values are five-fold manuscript means, not fold-specific paired limits.

The Table 2 row-level comparison on BRACS3 has a checkpoint-selection mismatch. The alternative AUC-selected no-gate run is the closer protocol comparison, though checkpoint-save and preload settings differ and the data order cannot be verified. BRCA4 has no archived comparator that matches the Class-shuffled lambda and stopping protocol. Its alternative CDRIVE comparator still uses lambda 0.35.

## Class-shuffled tensor provenance

BRACS3 control tensors are exact row permutations `[1, 2, 0]` of the saved base CONCH text features at all three scales. BRCA4 control tensors map nearest to `[2, 3, 0, 1]`. They are not bitwise identical to the saved base tensors. At 5x the nearest-row cosine similarities are approximately 1. At 10x, two rows have similarities 0.962 and 0.953. At 20x, one row has similarity 0.932, while the other rows are near 1. The BRCA4 control is therefore not confirmed as a pure permutation of the saved base tensors. The base feature folder records source `v7_her2_focused_prompt_search` in `brca4-conch/文本特征/SOURCE.txt`.

## Interpretation and artifacts

These archives supply useful historical fold-level candidates, but they do not establish a fully controlled matched-seed result across both datasets. The BRACS3 AUC-selected run is a near-matched existing comparison. The BRCA4 candidates retain material training-setting differences. The numerical counts are descriptive and should not be presented as statistical significance or as repeated-seed stability evidence.

`existing_fold_pair_metrics.csv` contains the Table 2 row comparisons and source hashes. `existing_fold_pair_candidates.csv` contains all four candidate comparisons by fold. `candidate_summary.json` records the aggregate findings. `text_control_prototype_audit.json` records feature hashes, inferred row mappings, cosine similarities, and exact-equality checks. No weights, predictions, slide identifiers, or feature arrays are included in this audit.
