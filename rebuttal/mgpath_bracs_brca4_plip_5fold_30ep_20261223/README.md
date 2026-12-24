# MGPATH-PLIP 30-epoch runs on BRACS3, BRACS7 and BRCA4

This archive records the 30-epoch, five-fold MGPATH-PLIP runs completed on the remote host. Runs used seed 2023, Adam with learning rate 9e-4, dropout enabled, GAT-conv, graph ratio 0.2, a frozen PLIP encoder, and no early stopping. The model used the existing PLIP 512-dimensional features at 10x and 5x, saved text prompts, graphs, and fixed split files from the corresponding 20-epoch run archive. Only the epoch budget and experiment code changed.

The 30-epoch outputs are stored by dataset. Each dataset folder contains fold logs, split files, per-slide predictions, and the program's partial metric CSVs. `metrics_per_fold.csv` and `metrics_summary.json` are recomputed from the saved per-slide predictions. The reported standard deviation is the sample standard deviation across the five fixed folds. BRACS3 fold test sets may overlap, so the fold summary is descriptive and does not treat folds as independent seed replications.

The remote input was reused through a symlink. Raw WSI, feature arrays, and model checkpoints are not included in this Git archive. The 15 saved checkpoints are excluded. Run scripts, preflight, status records, and a run manifest are included under `provenance/`.

To reproduce the metric summary from this archive, run `python compute_metrics.py` in an environment with NumPy and scikit-learn.
