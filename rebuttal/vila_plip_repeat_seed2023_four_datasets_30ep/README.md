# ViLa-MIL + PLIP repeat, four datasets, 30 epochs

A fresh repeat of the four-dataset five-fold run using the same fixed splits and seed 2023. All 20 folds reached epoch 29 (30 epochs) and finished; five checkpoints and predictions per dataset were verified remotely. The 20 prediction files were byte-compared with the first run and all matched. Thus metrics_recomputed.json is copied from the first run, where it was computed from test predictions. These are not independent random-seed replications. BRACS3 test sets overlap.

Training: AdamW, learning rate 0.0002, weight decay 0.00001, batch size 1, no early stopping; PLIP image and text features, 10x and 20x. See manifests and logs for full provenance. Model weights, features and per-slide predictions remain on the remote host.

Remote source: `/mnt/b-2/vila_plip_four_datasets_30ep_repeat_seed2023_20261225/`. First run archive: `../vila_plip_four_datasets_5fold_30ep/`.
