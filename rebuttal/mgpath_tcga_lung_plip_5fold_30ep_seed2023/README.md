# TCGA-Lung MGPATH-PLIP, 30 epochs

## Final fold results

All five fixed PSM folds completed with seed 2023, 30 epochs, and early stopping disabled. The results below are mean ± sample SD across folds. Fold variation is descriptive and does not represent independent-seed uncertainty.

| Metric | Mean ± sample SD |
|---|---:|
| AUC | 0.9601 ± 0.0163 |
| BACC | 0.9001 ± 0.0277 |
| Macro-F1 | 0.9001 ± 0.0274 |
| Accuracy | 0.9008 ± 0.0264 |

See `metrics_per_fold.csv` for exact fold values. BACC was recomputed from the per-class correct/test counts in each completed test log.

## Protocol and provenance

- Dataset: 1,016 TCGA-Lung slides, fixed five PSM splits, labels LUAD/LUSC.
- PLIP 512-dimensional image features were read from the existing remote caches. PLIP text prototypes were averaged from 5x, 10x, and 20x and shared across the two model branches.
- Training: seed 2023, maximum 30 epochs, no early stopping, learning rate 9e-4, dropout enabled, GAT-conv graph adapter, graph ratio 0.2.
- This is a matched MGPATH adaptation with cached PLIP prototypes and a learned feature-space context residual. The PLIP encoder itself was not trained during MIL.
- Exact input coverage, scale mapping, graph counts, and storage provenance are in `input_manifest.json`.

## Recovery history

The first attempt was interrupted by a host reboot during fold 0 and was preserved under the remote run logs. The full restart completed folds 0 and 1. Fold 2 then stopped on a permission error because the shared PLIP 10x feature directory lacked execute permission. The directory was changed to mode 701 so known files could be traversed without granting directory listing, and folds 2–4 were resumed. A later reboot interrupted fold 3 after epoch 16. That partial log is retained, and folds 3–4 were rerun from the start. The final five metrics use only the completed logs listed as `logs/fold0.log` through `logs/fold4.log`.

## Archive scope

This archive includes run configuration, input manifest, exact fold logs, interrupted-attempt logs, runner and adapter source, and aggregate metrics. It excludes model weights, feature tensors, WSI, and per-slide predictions. SHA-256 values are provided for included files in `SHA256SUMS.txt`.
