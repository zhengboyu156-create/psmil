# ViLa-MIL + PLIP: four datasets, five folds, 30 epochs

ViLa-MIL architecture adapted for 512-dimensional PLIP image and text embeddings, at 10x and 20x. This is not the unmodified original encoder. Four tasks BRACS3, BRACS7, BRCA4 and TCGA-Lung completed five fixed splits each, 30 epochs per fold. Seed 2023, AdamW, learning rate 0.0002, weight decay 0.00001, batch size 1, 16 prototypes, no early stopping.

Metrics in `metrics_recomputed.json` were recomputed from per-slide test probabilities. Each fold prediction ID set matched its fixed test split. AUC is binary for Lung and macro one-vs-rest for multiclass; standard deviations use ddof=0. BRACS3 test sets overlap: 218 distinct slides across five 54-slide tests. The five folds are not independent random-seed repetitions.

The source code is the ViLa adapter identified by per-file SHA-256 hashes in the manifests, based on upstream commit 68a11cf0d5cf092dd980f0da1cb38ccac8747a82. The controller, input provenance, manifests, checksums and 20 training logs are included. Feature data, weights and per-slide predictions remain on the source host. Remote root: `/mnt/b-2/vila_plip_four_datasets_30ep_20261224/`.
