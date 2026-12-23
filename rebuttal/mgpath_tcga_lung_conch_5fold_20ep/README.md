# MGPATH-CONCH on TCGA-Lung

Completed remote five-fold run using the 1,016-slide PSM TCGA-Lung cohort and its fixed folds.

## Results

Metrics are percentages and are reported as mean ± sample standard deviation across the five fixed folds.

| Fold | Test slides | AUC | BACC | Macro-F1 | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 204 | 97.49 | 93.14 | 93.14 | 93.14 |
| 1 | 192 | 97.45 | 91.37 | 91.13 | 91.15 |
| 2 | 208 | 98.57 | 93.25 | 93.26 | 93.27 |
| 3 | 206 | 98.26 | 93.69 | 93.69 | 93.69 |
| 4 | 206 | 96.22 | 89.48 | 89.31 | 89.32 |
| Mean ± sample SD | 1,016 | 97.60 ± 0.91 | 92.19 ± 1.75 | 92.11 ± 1.85 | 92.11 ± 1.84 |

Each slide appears in exactly one test fold. These are five fixed cross-validation folds, not five independent seeds. The standard deviations describe variation among folds and are not independent-seed confidence intervals.

## Protocol and provenance

- Remote run directory `/mnt/a-3/mgpath_conch_tcga_20ep/`.
- Run completed at 2026-12-23 09:12:25 CST after about 55 minutes 32 seconds.
- Seed 2023, maximum 20 epochs per fold, early stopping disabled.
- Class mapping `0=LUAD`, `1=LUSC`.
- MGPATH source submodule commit `ed703fd6e1ae200b4821d611ec895dd75ecf8219`. The core source file hash is recorded in `run_config.json` and matches the pinned submodule.
- CONCH image inputs are the existing remote 512-dimensional PT features. Input directories use symlinks to avoid copying the feature tensors. The MGPATH input adapter reads the same feature tensor as the graph node features and constructs edges from the matching coordinates and patch metadata.
- For mixed source magnifications, the scale mapping follows the archived TCGA MGPATH-PLIP mapping. The exact slide-to-magnification mapping is included in `magnification_mapping.csv`.
- The fixed class text prototypes are the per-class normalized mean of the available remote 5x, 10x and 20x CONCH text-feature vectors. The same prototypes are used by both model branches.
- This is a documented MGPATH-CONCH adaptation. The archived MGPATH-PLIP TCGA experiment used up to 50 epochs with early stopping, so training-budget results are not directly protocol-matched.

## Archived files

- `metrics_per_fold.csv`, `metrics_summary.json`, and `predictions_per_slide.csv` contain metrics and held-out predictions.
- `logs/` contains the five fold logs.
- `splits/` contains the exact fixed splits used by the run.
- `input_manifest.json`, `run_config.json`, `run_status.json`, and `magnification_mapping.csv` document inputs and configuration.
- `code/` contains the input preparation, model adapter, fold runner and metric summarizer.
- `upstream_fold_outputs/` contains upstream per-fold metric CSVs and prediction pickles.
- `SHA256SUMS.csv` lists file checksums.

Model checkpoints, raw WSI, image/text feature tensors and third-party source archives are excluded.
