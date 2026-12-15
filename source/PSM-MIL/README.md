# PSM-MIL implementation source

This curated source snapshot contains the three-branch text-guided MIL implementation and the training/data-loader files needed by its `ThreeBranchABMIL_TEXT` entry point.

## Provenance

The recovered local project is the `TPPR-MIL` working copy. A BRACS7 CONCH run record identifies `model_type=ThreeBranchABMIL_TEXT`, `branch_aux_lambda=0.35`, and a multi-resolution map directory under that project. The manuscript describes the same three magnification branches, scale-specific text guidance, branch auxiliary losses, and learnable logit fusion.

The run record is dated 2026-06-01 and does not pin a Git commit or source-file hashes. The project contains a `backup_20260604` snapshot. It preserves earlier `core_utils.py` and three-branch model files than the versions modified later on June 4; files unchanged in that backup are recorded in `SOURCE_MANIFEST.csv`. This is the closest recovered source snapshot, but the historical run's exact source bytes cannot be proven from the available metadata.

## Included and omitted files

Included are the training entry point, training loop, multi-resolution model support, dataset loader, PSM-MIL model modules, and their required utilities. Slide data, patient/slide split CSVs, feature tensors, checkpoints, weights, logs, caches, and unrelated experiment launchers are omitted. They must be supplied separately through command-line paths.

For public use, `main.py` accepts only `ThreeBranchABMIL_TEXT` and requires explicit paths for the 5x, 10x, and 20x text-feature tensors. Machine-specific feature paths were removed from `main.py` and `core_utils.py`; the three-branch model files and other included runtime files are copied unchanged from the recovered snapshot. The source folder did not contain a pinned dependency file. No training or code tests were run as part of this archive.

The training/data utilities include CLAM-derived code. The corresponding GPL-3.0 license text is preserved in `LICENSES/CLAM-GPL-3.0.md`.