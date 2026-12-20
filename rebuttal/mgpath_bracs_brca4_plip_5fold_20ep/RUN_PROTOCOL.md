# MGPATH-PLIP BRACS and BRCA4 runs

Remote run root: `/mnt/b-2/mgpath_bracs_plip_5fold_20ep/`

## Protocol

- Pinned MGPATH implementation copied from the verified TCGA-Lung run source, commit `ed703fd6e1ae200b4821d611ec895dd75ecf8219`.
- PLIP 512-dimensional cached features, using 10x as the small-scale input and 5x as the large-scale input.
- Five study-defined fixed train/validation/test partitions per dataset. BRACS3 partitions overlap in their test memberships, as recorded in the manuscript audit.
- Seed 2023, Adam, learning rate `9e-4`, dropout enabled, GAT graph module, graph ratio `0.2`, maximum 20 epochs, early stopping disabled.
- PLIP text encoder frozen. The MGPATH model expects two ordered prompt blocks, so the 5x prompt for every class is followed by the 10x prompt for every class.

## Dataset coverage

- BRACS7 uses 535 WSIs and seven histologic classes.
- BRACS3 uses the same 535 WSIs and three grouped classes.
- BRCA4 uses 517 TCGA-BRCA WSIs and four PAM50 classes.
- Features and coordinates are checked per slide before graph construction. BRCA4 5x maps use a four-nearest-neighbor graph on 102 slides where a regular grid spacing could not be inferred. Other maps use the four-direction coordinate grid adjacency.

## Adaptations and interpretation

The pinned MGPATH code hard-codes two-class optimal transport. The run adapter generalizes the same Sinkhorn transport calculation to the requested class count without editing the pinned source. For BRACS7 validation splits that omit a class, validation macro-AUC is averaged over represented classes only. Test AUC remains the full one-vs-rest macro-AUC when all test classes are present. These extensions are required for multiclass runs and should be disclosed when presenting this as an MGPATH baseline.

A retry wrapper handles intermittent NFS `PermissionError` reads without changing data. The three dataset runners are detached from the SSH session and write logs and results under this directory.

## Key files

- `run_dataset.py` and `run_mgpath_plip_adapter.py` record the execution path and compatibility adapters.
- `prepare_mgpath_three.py` and `prepare_brca4.py` record feature/graph preparation.
- `logs/` contains per-fold training logs and detached runner logs.
- `results/` contains per-fold predictions and checkpoints.
- `status_bracs3.json`, `status_bracs7.json`, and `status_brca4.json` are runner status snapshots.
