# ViLa-MIL architecture with CONCH on TCGA-Lung

This run evaluates the adapted ViLa-MIL architecture with CONCH 10x/20x image features and CONCH text vectors. It is not the original CLIP-RN50 ViLa baseline. The run used 1,016 TCGA-Lung slides across five fixed folds, seed 2023, and 30 epochs per fold with early stopping disabled.

## Training setup

- AdamW, learning rate `2e-4`, weight decay `1e-5`, batch size 1
- Transformer mode, two classes, 512-dimensional embeddings, 16 prototypes
- ViLa ReduceLROnPlateau scheduler retained with factor 0.1 and patience 10
- Original remote `.pt` feature tensors and matching coordinates were read directly from `/mnt/a-3/1/pt`
- Text feature tensors were read from `/mnt/a-3/1/text_feature`
- Runtime PyTorch `2.1.2+cu118`, CUDA 11.8. The manuscript lists PyTorch 2.11.0, so this environment differs.

## Five-fold test results

| Metric | Mean +/- SD (%) |
|---|---:|
| AUC | 97.88 +/- 0.75 |
| BACC | 93.78 +/- 1.82 |
| Macro-F1 | 93.85 +/- 1.78 |
| Accuracy | 93.88 +/- 1.76 |

SD is the population standard deviation across the five folds (ddof=0). Each of the 1,016 slides appears exactly once in the held-out test predictions, and every fold prediction file was checked against its fixed test split.

| Fold | Test n | AUC | BACC | Macro-F1 | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 204 | 97.18 | 93.63 | 93.63 | 93.63 |
| 1 | 192 | 98.71 | 92.85 | 93.13 | 93.23 |
| 2 | 208 | 98.78 | 97.10 | 97.11 | 97.12 |
| 3 | 206 | 97.69 | 93.70 | 93.69 | 93.69 |
| 4 | 206 | 97.01 | 91.61 | 91.70 | 91.75 |

## Metric correction and files

The upstream ViLa `summary()` implementation collected the test prediction and label after leaving the loop, so its printed and raw CSV Macro-F1 values reflected only the final slide. The original files are retained as `*_raw_upstream.csv`. The corrected `summary.csv`, `result.csv`, and `metrics_recomputed.json` were recomputed from all per-slide probabilities in the five `split_*_results.pkl` files.

No model checkpoints or weights are included in this archive. `run.log`, `run_manifest.json`, the runner, split files, predictions, and the source patch provide experiment provenance.
