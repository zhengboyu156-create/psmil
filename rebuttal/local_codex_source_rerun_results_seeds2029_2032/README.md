# BRACS7 matched ablations: seeds 2029 to 2032

Eight new 20-epoch runs completed: Class-shuffled Semantic and No Semantic Modulation for each of seeds 2029, 2030, 2031, and 2032. Each seed is paired across conditions on original split 0. Full was not retrained.

## Protocol

- Split 0 contains 375 training, 53 validation, and 107 test slides, with no overlap. The previous full preflight hashed all 4,815 feature files with zero mismatches; current source and asset manifests were rechecked with zero mismatches.
- Each run trained for 20 epochs, with early stopping disabled and checkpoint selection by validation AUC. Class-shuffled Semantic keeps gate and text classifier enabled with the recorded class permutation [3,4,5,6,0,1,2]. No Semantic Modulation disables only the text gate and retains the text classifier.
- Within each seed, the two variants have matching 20-epoch training-order hashes.

## Results

| Seed | Variant | Selected epoch | Validation AUC | Test AUC | BACC | Macro-F1 |
|---:|---|---:|---:|---:|---:|---:|
| 2029 | Class-shuffled Semantic | 14 | 0.90740 | 0.87330 | 0.51141 | 0.51052 |
| 2029 | No Semantic Modulation | 17 | 0.92265 | 0.86429 | 0.54912 | 0.54223 |
| 2030 | Class-shuffled Semantic | 8 | 0.90755 | 0.84498 | 0.45829 | 0.45835 |
| 2030 | No Semantic Modulation | 12 | 0.90727 | 0.84946 | 0.53313 | 0.50667 |
| 2031 | Class-shuffled Semantic | 18 | 0.91707 | 0.86047 | 0.52531 | 0.51746 |
| 2031 | No Semantic Modulation | 12 | 0.90495 | 0.86380 | 0.48601 | 0.47021 |
| 2032 | Class-shuffled Semantic | 19 | 0.90661 | 0.85793 | 0.49600 | 0.48980 |
| 2032 | No Semantic Modulation | 13 | 0.90451 | 0.85992 | 0.51898 | 0.51692 |

Full-precision metrics are in results_by_seed.csv; the 160 per-epoch aggregates are in epoch_metrics.csv; paired order hashes and within-seed differences are provided separately.

The same 107 test slides were used for all runs, so seeds do not create independent test sets. The four-seed mean and sample SD are descriptive only; no significance test or stability claim is made. Class-shuffled uses a permuted prototype mapping, while No Semantic Modulation uses base text features with its gate off, so their difference cannot be attributed to gate state alone.

## Provenance and exclusions

Runs used Python 3.10.22, PyTorch 2.1.2+cu118, and NVIDIA RTX 2080 Ti. Source, asset, launcher, selected checkpoint, and launch configuration SHA-256 values are recorded. The archive excludes weights/checkpoints, feature arrays, predictions, split membership files, slide identifiers, and patient identifiers.
