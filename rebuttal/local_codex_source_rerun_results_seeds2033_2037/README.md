# BRACS7 matched ablations: seeds 2033–2037

Five new matched seeds were run on BRACS7 CONCH split 0: Class-shuffled Semantic and No Semantic Modulation for each seed, ten runs total. All runs completed 20 epochs with early stopping disabled; checkpoint selection used highest validation AUC. Full was not retrained.

## Protocol and verification

- Split 0 contains 375 training, 53 validation, and 107 test slides, with no overlap. Each seed pair had identical training-order hashes for all 20 epochs.
- Class-shuffled Semantic retained the text gate and classifier with prototype permutation [3,4,5,6,0,1,2]. No Semantic Modulation disabled only the text gate and retained the text classifier.
- 122 source files and 9 asset files matched their SHA-256 manifests. All 4,815 visual feature files passed size and SHA-256 checks.
- Only Table 2 metrics are compared: AUC, BACC, and F1m. Values are percentages, mean ± sample SD across five seeds.

## Results

| Metric | Class-shuffled | No Semantic Modulation | Full (Table 2 reference) |
|---|---:|---:|---:|
| AUC | 85.83 ± 0.72 | 85.75 ± 0.63 | 87.05 |
| BACC | 52.39 ± 3.45 | 53.23 ± 4.08 | 52.24 |
| F1m | 52.26 ± 2.89 | 51.97 ± 4.33 | 51.99 |

The per-seed condition count is 0/5 for Class-shuffled to exceed No Semantic Modulation on all three metrics while not exceeding the Full reference on any. See results_by_seed.csv and threshold_check_by_seed.csv for every seed.

The Full values are the manuscript's five-split means, while this new batch uses split 0 only. Treat the Full comparison as a numeric reference rather than a matched same-split comparison. All runs share the same 107-slide test set, so seed repeats do not create independent test cohorts. These means are descriptive; no significance claim is made.

The archive excludes model weights/checkpoints, slide-level predictions, split-membership CSVs, feature arrays, and patient identifiers.
