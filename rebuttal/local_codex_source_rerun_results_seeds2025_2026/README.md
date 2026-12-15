# BRACS7 seed 2025 and 2026 matched ablations

Four new 20-epoch runs were completed: both ablation conditions for each of seeds 2025 and 2026. Each seed is paired across the two conditions on original split 0. Full was not retrained.

## Fixed protocol

- Split 0 counts: train 375, validation 53, test 107; no overlap. All slides in the split have features at 5x/10x/20x and the matching maps. Twelve rows in the 547-row master file were outside the split and lacked all scales.
- Each run used 20 epochs, no early stopping, and selected its checkpoint by validation AUC.
- Within each seed, all 20 ordered training-sample hashes match between the two conditions.
- Class-shuffled Semantic uses permutation `[3,4,5,6,0,1,2]`, with gate and text classifier enabled. No Semantic Modulation uses base text features, disables only the gate, and retains the text classifier.

## Results

Full precision is in `results_by_seed.csv`; per-epoch aggregates are in `epoch_metrics.csv`. The table reports test AUC, BACC, and Macro-F1 for each paired seed.

| Seed | Variant | Selected epoch | Validation AUC | Test AUC | BACC | Macro-F1 |
|---:|---|---:|---:|---:|---:|---:|
| 2025 | Class-shuffled Semantic | 19 | 0.88479 | 0.86489 | 0.54912 | 0.54021 |
| 2025 | No Semantic Modulation | 11 | 0.89868 | 0.85708 | 0.50075 | 0.49452 |
| 2026 | Class-shuffled Semantic | 12 | 0.91238 | 0.85782 | 0.51640 | 0.50301 |
| 2026 | No Semantic Modulation | 12 | 0.90564 | 0.86069 | 0.48510 | 0.46975 |

`two_seed_summary.csv` reports the mean and sample SD across the two new seeds for description only. The test slides are the same across all runs, so seeds do not create independent test sets. No significance test or stability claim is made.

Class-shuffled uses a shuffled prototype mapping, while No Semantic Modulation uses the correctly matched base text features with the gate off. The difference cannot be attributed to gate state alone. These runs do not form a matched comparison with Full.

## Environment and provenance

Runs used Python 3.10.22, PyTorch 2.1.2+cu118, and RTX 2080 Ti. This is the same remote runtime as the seed 2024 pilot but differs from the earlier recorded local environment (Python 3.14.4, PyTorch 2.11.0+cu128, RTX 5070 Ti). `preflight_provenance.json`, four sanitized configurations, source/asset hashes, launcher hash, and `run_verification.json` record provenance.

The archive excludes checkpoints/weights, feature arrays, predictions, split files, and slide or patient identifiers. Selected checkpoint hashes are provenance only.
