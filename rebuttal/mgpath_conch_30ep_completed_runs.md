# Completed MGPATH-CONCH 30-epoch runs

Five fixed cross-validation folds, seed 2023, maximum 30 epochs, and early stopping disabled. Values are mean ± sample SD across folds, not independent-seed uncertainty.

| Dataset | AUC (macro OvR) | BAcc | Macro-F1 | Archive |
| --- | ---: | ---: | ---: | --- |
| BRACS3 | 0.906738 ± 0.028382 | 0.724622 ± 0.014494 | 0.714484 ± 0.010199 | [results](mgpath_conch_bracs3_30ep_seed2023/README.md) |
| BRACS7 | 0.833616 ± 0.025733 | 0.444188 ± 0.066210 | 0.429247 ± 0.074172 | [results](mgpath_conch_bracs7_30ep_seed2023/README.md) |
| BRCA4 | 0.804706 ± 0.035639 | 0.562733 ± 0.075035 | 0.563829 ± 0.067788 | [results](mgpath_conch_brca4_30ep_seed2023/README.md) |

Each archive contains fold metrics, configuration/provenance, and successful logs. Checkpoints and raw feature/slide data are excluded. The BRACS3 archive also retains previously uploaded split tables and per-slide prediction objects.
