# BRACS7 split 0 matched ablation rerun

Two new training runs were completed on the original BRACS7 split 0. The Full configuration was not retrained and is not part of this matched-seed comparison.

## Protocol

- Variants: Class-shuffled Semantic and No Semantic Modulation.
- Training seed: 2024 for both; 20 epochs; early stopping disabled.
- Split: original split 0; train/validation/test counts 375/53/107, no overlap. All 535 split slides had the three scale features and corresponding maps. Twelve entries in the 547-row master file were outside this split and lacked all scale features.
- Training settings, model, features, preprocessing, and checkpoint rule were shared. The checkpoint with the highest validation AUC was evaluated on the test set.
- The 20 per-epoch training-order hashes match exactly between the two runs.
- Class-shuffled Semantic used the recorded prototype permutation `[3,4,5,6,0,1,2]`, with gate and text classifier enabled. No Semantic Modulation used the base text features, disabled only the text gate, and retained the text classifier.
- One preliminary Class-shuffled launch stopped before its first training batch because the task-local sampler patch was missing standard-library imports. It produced zero optimizer updates and no checkpoint. That attempt is preserved remotely; the import fix and new attempt directory are recorded in `attempt_history.json`.

## Results

See `results.csv` for full-precision test metrics.

| Variant | Val AUC | Selected epoch | Test AUC | Accuracy | BACC | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Class-shuffled Semantic | 0.90946 | 16 | 0.87096 | 0.60748 | 0.50383 | 0.52116 | 0.60336 |
| No Semantic Modulation | 0.90247 | 9 | 0.85980 | 0.57944 | 0.50042 | 0.49977 | 0.58593 |

See `epoch_metrics.csv` for training and validation aggregates and `matched_train_order_hashes.csv` for the exact order-hash match.

The Class-shuffled condition uses a shuffled class-prototype mapping, whereas No Semantic Modulation uses the correctly matched base text features with its gate disabled. Because these text-prototype mappings differ, the observed difference cannot be attributed to the gate alone.

These are two configurations on one split and one seed. The differences are descriptive; no significance test or stability claim is made. They do not form a matched comparison with the existing Full result, whose seed differs.

## Environment and provenance

The remote environment was Python 3.10.22, PyTorch 2.1.2+cu118, and RTX 2080 Ti. This differs from the environment in the earlier recorded run (Python 3.14.4, PyTorch 2.11.0+cu128, RTX 5070 Ti), so absolute metrics should be interpreted as this controlled rerun, not an exact software/hardware reproduction. `preflight_provenance.json`, both sanitized configs, source and asset SHA-256 manifests, and `run_verification.json` record provenance.

No weights/checkpoints, feature arrays, predictions, split CSVs, or slide/patient identifiers are included in this archive. Selected checkpoint hashes are recorded for provenance only.
