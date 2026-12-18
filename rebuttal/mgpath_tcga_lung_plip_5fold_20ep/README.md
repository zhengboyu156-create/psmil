# MGPATH-compatible PLIP baseline on TCGA lung

This directory archives the completed remote five-fold run and its audit trail. It reports fixed PSM split results. The five folds are cross-validation partitions, not independent random-seed replicates.

## Result

| Fold | Test slides | AUC | Balanced accuracy | Macro-F1 | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 204 | 0.9568 | 0.9265 | 0.9264 | 0.9265 |
| 1 | 192 | 0.9723 | 0.8991 | 0.8958 | 0.8958 |
| 2 | 208 | 0.9552 | 0.9037 | 0.9038 | 0.9038 |
| 3 | 206 | 0.9539 | 0.8979 | 0.8980 | 0.8981 |
| 4 | 206 | 0.9523 | 0.8773 | 0.8780 | 0.8786 |
| Mean ± population SD | 1,016 | 0.9581 ± 0.0073 | 0.9009 ± 0.0157 | 0.9004 ± 0.0156 | 0.9006 ± 0.0154 |

The mean and population standard deviation are descriptive summaries across the five fixed folds. They should not be interpreted as an independent-seed confidence interval.

## Run protocol and provenance

- Run state: all five folds finished on the remote GPU host.
- Maximum training budget: 20 epochs. Early stopping was disabled.
- Split files: the original five PSM fixed splits, validated as disjoint and complete. Test folds cover 1,016 slides in total.
- Run seed: 2023. The five-fold partition is fixed, so this is not a multi-seed study.
- MGPATH source commit: `ed703fd6e1ae200b4821d611ec895dd75ecf8219`.
- Parent PSM-MIL commit: `60d77594e784a60dd4550aee1d2d9d1132da8de3`.
- Backbone branch: MGPATH PLIP-only path with cached 512-dimensional local PLIP image features and the pretrained PLIP text encoder. The image projector is supplied as an identity adapter because the pinned PLIP-only branch does not initialize it for these already-embedded inputs. Upstream files were not modified.
- Augmentation: disabled because augmented PLIP feature copies were unavailable in the local cache.
- Input feature coverage: local PLIP H5/PT caches contain all 1,016 slides at 5x, 10x, and 20x. The public GigaPath assets contain 1,007 of 1,016 slides, so this run uses the local PLIP cache for the complete PSM cohort and is not a GigaPath-weight result.
- Magnification caveat: 9 slides lacked a source magnification entry. Their 40x magnification was inferred from coordinate metadata. Their identifiers and the mapping are recorded in `input_manifest.json` and `magnification_mapping.csv`.
- Scale mapping and graph construction are documented in `input_manifest.json` and `remote_input_manifest.json`.

This is a MGPATH-compatible PLIP baseline using a pinned code branch and documented compatibility changes. It should not be described as an unmodified official MGPATH reproduction.

## Files

- `metrics_per_fold.csv` and `metrics_summary.json`: fold metrics and descriptive summary.
- `predictions_per_slide.csv`: one held-out prediction per slide across the five test folds.
- `logs/`: controller, input-preparation, and per-fold training logs.
- `input_manifest.json`, `remote_input_manifest.json`, `run_status.json`, and `prepare_status.json`: run configuration, input coverage, split sizes, and completion state.
- `magnification_mapping.csv`: slide-to-scale mapping used by preprocessing.
- `run_five_folds_remote.py`, `run_mgpath_plip_adapter.py`, `summarize_mgpath_plip_results.py`, and `prepare_remote_inputs.py`: archived run and metric scripts.
- `SHA256SUMS.csv`: checksums for the archived files, excluding the checksum file itself.
- `UPLOAD_SCOPE.json`: file inclusion and exclusion record.

No model weights, raw slides, feature tensors, graph arrays, or third-party source archives are included.

## Storage migration

After training completed, the full remote run directory was moved to `/mnt/b-2/mgpath_tcga_lung_plip_psm5fold_20ep` at the user's request. The source under `/root/autodl-tmp` was removed after rsync returned exit code 0 and five key result and provenance files matched byte-for-byte. Transfer details are recorded in `MIGRATION_RECORD.md`. The original `run_status.json` retains the training-time result path.
