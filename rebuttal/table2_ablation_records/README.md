# Table 2 ablation run records

This archive links the Table 2 rows in Manuscript_BSPC.tex to locally recovered training configurations and fold-level metrics.

## Contents

- TABLE2_ROW_AUDIT.csv: 24 dataset-by-variant rows, including manuscript means, five-fold scores, selected local record path relative to the local results archive, and archived config identifier.
- configs/Rxxx/run_config.json: one sanitized configuration per unique selected run directory. It retains the recorded environment, seed, model type, training arguments, and ablation flags. Absolute workstation paths are replaced with descriptive placeholders.
- configs/Rxxx/SOURCE.txt: lightweight source notes, when present, with workstation paths redacted.
- RUN_MANIFEST.csv: maps archive IDs to local record folders and gives SHA-256 hashes for archived configs.

## Reading the audit

OK_ROUNDED means the selected record reproduces manuscript means after rounding to displayed precision. It supports a numerical match; it does not prove which source-code bytes produced the historical run. NEAR means only a near-scoring candidate was found.

The BRACS7 No Prototype Prediction row is unresolved: the closest candidate is a combined run with both disable_text_gate=True and disable_text_classifier=True. It cannot verify an isolated removal of prototype prediction. For BRACS3 and BRCA4, some rows have multiple candidates that match rounded means; the selected path is recorded but is not uniquely established as the historical run.

The run configs do not pin a Git commit or source-file hashes. The separately archived PSM-MIL source snapshot is therefore a recovered implementation, not a byte-for-byte proven training checkout.

## Excluded

This archive does not include slide data, patient-level split files, feature tensors, checkpoints, model weights, patient-level predictions, or large debug traces. Referenced local paths in configs have been sanitized. No new training was run to create this archive.