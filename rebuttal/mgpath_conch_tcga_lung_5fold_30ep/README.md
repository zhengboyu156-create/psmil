# MGPATH-CONCH on TCGA-Lung with 30 fixed epochs

This archive records the completed five-fold MGPATH-CONCH comparison on the fixed TCGA-Lung cohort of 1,016 slides.

## Protocol and completion

The run used seed 2023, five fixed PSM splits, 30 epochs per fold, and disabled early stopping. Each fold log contains 30 epoch records. The final run status is `ALL_FOLDS_FINISHED`.

Fold 2 initially stopped after a transient `PermissionError` while a DataLoader worker opened a graph file. The file was readable in a direct check, so the fold was rerun with the same training arguments. Folds 2, 3, and 4 completed on the resumed controller. The original failed log and the successful resumed logs are retained for provenance.

The run reused the existing remote CONCH feature caches through read-only symlinks. This archive contains no model checkpoints, feature tensors, WSI files, or per-slide prediction pickles.

## Test metrics

Values are percentages. The spread is the sample standard deviation across five fixed folds.

| Metric | Mean ± sample SD |
|---|---:|
| AUC | 97.06 ± 1.33 |
| BACC | 92.26 ± 0.10 |
| Macro-F1 | 92.21 ± 0.05 |
| Accuracy | 92.22 ± 0.06 |

`per_fold_metrics_fixed30.csv` has the fold-level results. `summary_metrics_fixed30.json` includes fold values and the exact unrounded aggregates. The summary script verified that every prediction ID matched the corresponding test split and that each probability array was finite and two-class.

The five folds are the recorded fixed PSM folds. Their standard deviation describes variation across those folds and should not be interpreted as five independent random seeds.

## Files

- `run_config.json` and `input_manifest.json` record the model, feature and split setup.
- `run_status.json` records completion.
- `logs/` contains the original and resumed fold logs plus controllers.
- `code/` contains the remote adapter, run controllers, and metric summarizer.
- `SHA256SUMS.txt` records the hashes of the archived files.

A stale informational string in the initial controller mentioned 20 epochs. The run configuration, command line, and all five epoch logs verify the actual 30-epoch setting.
