# BRACS7 matched ablations: seeds 2027 and 2028

Four new 20-epoch runs completed: Class-shuffled Semantic and No Semantic Modulation for each of seeds 2027 and 2028. Each seed is paired across conditions on original split 0. Full was not retrained.

## Protocol

- Split 0 contains 375 training, 53 validation, and 107 test slides, with no overlap. The previous full preflight hashed all 4,815 feature files with zero mismatches; current source and asset manifests were rechecked with zero mismatches.
- Each run trained for 20 epochs, with early stopping disabled and checkpoint selection by validation AUC. Class-shuffled Semantic keeps gate and text classifier enabled with the recorded class permutation [3,4,5,6,0,1,2]. No Semantic Modulation disables only the text gate and retains the text classifier.
- Within each seed, the two variants have matching 20-epoch training-order hashes.

## Results

| Seed | Variant | Selected epoch | Validation AUC | Test AUC | BACC | Macro-F1 |
|---:|---|---:|---:|---:|---:|---:|
| 2027 | Class-shuffled Semantic | 18 | 0.90580 | 0.86447 | 0.52531 | 0.52436 |
| 2027 | No Semantic Modulation | 8 | 0.90110 | 0.86308 | 0.49018 | 0.45827 |
| 2028 | Class-shuffled Semantic | 13 | 0.90602 | 0.85964 | 0.53830 | 0.51923 |
| 2028 | No Semantic Modulation | 14 | 0.89245 | 0.86643 | 0.53388 | 0.52400 |

Full-precision metrics are in results_by_seed.csv; the 80 per-epoch aggregates are in epoch_metrics.csv; paired order hashes and within-seed differences are provided separately.

The same 107 test slides were used for all runs, so seeds do not create independent test sets. The two-seed mean and sample SD are descriptive only; no significance test or stability claim is made. Class-shuffled uses a permuted prototype mapping, while No Semantic Modulation uses base text features with its gate off, so their difference cannot be attributed to gate state alone.

## Provenance and exclusions

Runs used Python 3.10.22, PyTorch 2.1.2+cu118, and NVIDIA RTX 2080 Ti. Source, asset, launcher, selected checkpoint, and launch configuration SHA-256 values are recorded. The archive excludes weights/checkpoints, feature arrays, predictions, split membership files, slide identifiers, and patient identifiers.
