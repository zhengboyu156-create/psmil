# Reviewer 4 Comment 4: Computational Complexity and Scalability Benchmark

**Status: COMPLETED (2026-12-25).** All five target methods (**PSM-MIL** [both paper-formulated static fusion and historical BRCA4-PLIP adaptive fusion], **MAP-MIL**, **CoD-MIL**, **ViLa-MIL**, and **MGPATH**) completed full configured fold-0 training and synchronized repeated model-only test inference on the fixed BRCA4 PLIP fold-0 split in one unified PyTorch/CUDA environment.

---

## 1. Benchmark Protocol & Environment

- **Task & fixed split**: BRCA4 (TCGA-BRCA PAM50 4-class subtyping), cached PLIP 512-dim features, fixed **fold 0** (`splits_0.csv`, SHA-256 `771f315cd9f093aa763cc3901ee2283f4f57b2000e45c50b564638d845ed08de`): **357 train / 53 validation / 107 test WSIs** (verified identical 107-slide test membership across all five methods).
- **Hardware**: Single NVIDIA GeForce RTX 5070 Ti (16,303 MiB VRAM, WDDM driver `591.74`). Before each isolated subprocess, unrelated training was paused; desktop baseline GPU usage was ~4–7% utilization and ~1.75–1.83 GiB used.
- **Unified software environment**: Python `3.12.4`, PyTorch `2.7.1+cu128`, CUDA `12.8`, cuDNN `90701`, `transformers 4.49.0`, `torch_geometric 2.6.1`.
  - *Environment note*: The historical BRCA4 runs in the manuscript used PyTorch `2.11.0+cu128` (Python 3.14) for PSM-MIL/MAP-MIL/CoD-MIL and remote Linux PyTorch environments for MGPATH/ViLa-MIL. Running all five methods inside one unified local environment ensures strictly matched hardware and CUDA/PyTorch kernels for timing and memory comparisons.
- **Process isolation**: Each method ran in its own fresh Python subprocess, sequentially (zero GPU contention), with `torch.cuda.reset_peak_memory_stats()` at each training/inference boundary.
- **Scope boundary**: All timings cover the **MIL classifier stage** consuming pre-extracted cached PLIP patch features (and precomputed spatial graphs for MGPATH). WSI decoding, tiling, vision-encoder feature extraction, and offline graph construction are **excluded** from classifier timings and discussed separately below.
- **Inference protocol**:
  - Trained checkpoints in `.eval()` under `torch.no_grad()`, batch size = 1 WSI, float32.
  - For **PSM-MIL (historical adaptive)**, **MAP-MIL**, and **CoD-MIL**, inference used the **exact historical Table 1 fold-0 checkpoints**, verified `strict=True` with max probability difference $\le 1.2 \times 10^{-7}$ against saved Table 1 fold-0 prediction archives.
  - For **PSM-MIL (paper static)**, **ViLa-MIL**, and **MGPATH**, inference used the **freshly trained fold-0 checkpoints** produced during the benchmark's full configured fold-0 training run (20 / 30 / 30 epochs, respectively).
  - **Model-only GPU inference**: Each slide's inputs were transferred to GPU outside the timer (keeping only 1 WSI resident on GPU at a time so peak VRAM reflects true batch-size-1 inference), warmed up across 1 full pass (107 WSIs), then timed with `torch.cuda.synchronize()` immediately before and after every forward call across **5 full passes** (535 timed forwards per method).
  - **Separate I/O + H2D timing**: Disk loading (`.pt` / `.h5` / `.pickle`), CPU preprocessing (e.g., MAP-MIL per-slide LayerNorm), and CPU-to-GPU transfer were measured separately across **3 full passes** over the 107 test slides.

---

## 2. Patch-Count and Graph-Size Distributions (Fold-0 Test Set, 107 WSIs)

From `brca4_plip_fold0_test_patch_counts.json` and `raw_logs/result_mgpath.json`:

| Scale / Input | Count Type | Median | 90th Percentile | Max | Total (107 WSIs) |
|---|---|---:|---:|---:|---:|
| 5× PLIP | Patches ($N_{5\times}$) | 772 | 1,361.2 | 2,064 | 87,716 |
| 10× PLIP | Patches ($N_{10\times}$) | 2,988 | 5,255.0 | 8,140 | 338,876 |
| 20× PLIP | Patches ($N_{20\times}$) | 11,679 | 20,557.2 | 32,125 | 1,321,163 |
| MGPATH 5× graph | Directed edges ($E_{5\times}$) | 2,892 | 5,114.0 | 7,888 | — |
| MGPATH 10× graph | Directed edges ($E_{10\times}$) | 11,344 | 19,854.4 | 31,468 | — |

*(Note: The largest single test slide contains 2,064 + 8,140 + 32,125 = **42,329 patches** across 5×/10×/20×.)*

---

## 3. Measured Resource Benchmark Results

Generated reproducibly from `raw_logs/result_*.json` via `python summarize_benchmark.py` (full machine-readable table in `resource_benchmark_summary.csv`):

| Method | Scales / Inputs (Non-Identical) | Params (Total / Trainable) | Config Epochs | Train GPU Compute Med (s/ep) | Train Epoch Wall Med (s/ep) | Full Train Wall (s)* | Train Peak VRAM Alloc / Res (MiB) | Model-Only Test 107 WSIs (s, mean ± SD) | Model-Only Per-WSI Med [IQR] (ms) | Model-Only Per-WSI p90 / Max (ms) | Infer Peak VRAM Alloc / Res (MiB) | Warm I/O+H2D 107 WSIs Med (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PSM-MIL (paper static)** | 5×, 10×, 20× + precomp. text | 1.98M / 1.97M | 20 | **3.59** | **7.89** | 303.0 | **571.5** / 1,162 | **0.423 ± 0.007** | **3.90** [0.55] | 4.55 / 6.47 | **286.7** / 698 | 1.035 |
| **PSM-MIL (hist. adaptive)** | 5×, 10×, 20× + precomp. text + fusion MLP | 2.05M / 2.04M | 20 | **5.43** | **9.83** | 254.3 | **572.5** / 1,164 | **0.637 ± 0.011** | **5.88** [0.60] | 6.66 / 8.38 | **287.2** / 700 | 1.561 |
| **MAP-MIL** | 20× only (+ LayerNorm; 4 pseudo-bags in train) | 0.20M / 0.20M | 20 | **11.19** | **15.07** | 337.3 | **426.1** / 722 | **0.058 ± 0.002** | **0.51** [0.25] | 0.81 / 1.31 | **160.1** / 312 | 0.896 |
| **CoD-MIL** | 10× + top-16 mapped 20× + precomp. text | 0.66M / 0.66M | 20 | **1.60** | **5.23** | 165.9 | **195.5** / 400 | **0.211 ± 0.005** | **1.91** [0.19] | 2.21 / 3.40 | **131.4** / 296 | 1.261 |
| **ViLa-MIL (PLIP adapted)** | 10×, 20× + precomp. text (+ unused coords) | 2.31M / 2.31M | 30 | **3.56** | **7.54** | 285.6 | **771.5** / 1,562 | **0.563 ± 0.009** | **4.87** [3.78] | 8.85 / 14.90 | **443.8** / 1,020 | 1.070 |
| **MGPATH (PLIP adapted)** | 10×, 5× + GAT graphs + live PLIP text enc. | 38.42M / 0.59M | 30 | **18.71** | **27.74** | 994.7 | **1,476.5** / 2,852 | **3.414 ± 0.011** | **31.88** [0.73] | 32.61 / 34.10 | **403.2** / 890 | 2.208 |

*\*Notes on training wall time & protocol differences*:
1. **Cold OS disk cache on Epoch 0**: Because `Full Train Wall (s)` includes cold Windows file-system reads on Epoch 0 (e.g., 75 s for `psm_static`, 37 s for `map_mil`, 143 s for `mgpath`), **Train GPU Compute Med (s/ep)** (CUDA-synchronized forward + backward + optimizer step only) and **Train Epoch Wall Med (s/ep)** (steady-state warm-cache epoch) provide cache-independent comparisons.
2. **Epoch budgets differ by original protocol**: PSM-MIL, MAP-MIL, and CoD-MIL use 20 epochs; ViLa-MIL and MGPATH use 30 epochs. Both per-epoch and full-run totals are reported without silently altering configured schedules.
3. **Non-identical inputs**: Inputs are not strictly identical across methods—PSM-MIL consumes 5×+10×+20×, MAP-MIL consumes 20× only, CoD-MIL consumes 10× plus at most 16 mapped 20× patches, ViLa-MIL consumes 10×+20× (and loads coordinates), and MGPATH consumes 10×+5× plus precomputed spatial graphs and live raw text prompts.

---

## 4. Key Takeaways & Practical Scalability Interpretation

1. **PSM-MIL scales linearly in patch count with low GPU footprint**: Without any $O(N_s^2)$ patch self-attention, three-scale PSM-MIL (paper static) requires **3.90 ms/WSI** median (**6.47 ms** max on a 42,329-patch WSI) and **286.7 MiB** allocated VRAM for inference, and **3.59 s/epoch** GPU compute (**571.5 MiB** allocated VRAM, ~3.5% of a 16 GiB GPU) for training. The historical adaptive-fusion variant adds ~2 ms/WSI (5.88 ms median) and <1.1 MiB VRAM.
2. **Favorable efficiency among multimodal multi-scale methods**:
   - Compared with single-scale **MAP-MIL (20×)**, PSM-MIL has higher inference latency (3.90 vs. 0.51 ms/WSI) and memory (286.7 vs. 160.1 MiB) due to processing three scales and text modulation, but **3.1× lower per-epoch GPU training compute** (3.59 vs. 11.19 s/epoch) because MAP-MIL performs attention sorting and 4 additional pseudo-bag forward passes per training slide.
   - Compared with **CoD-MIL**, PSM-MIL is heavier (3.90 vs. 1.91 ms/WSI; 571.5 vs. 195.5 MiB train VRAM) because CoD-MIL (`CoT_BRACS`) restricts its 20× branch to at most 16 selected patches rather than processing all 20× patches.
   - Compared with dual-scale **ViLa-MIL (PLIP adapted)**, three-scale PSM-MIL static achieves **lower inference latency** (3.90 vs. 4.87 ms/WSI; max 6.47 vs. 14.90 ms) and **lower peak VRAM** (571.5 vs. 771.5 MiB train; 286.7 vs. 443.8 MiB infer), with matched per-epoch GPU compute (3.59 vs. 3.56 s/epoch).
   - Compared with **MGPATH (PLIP adapted)**, PSM-MIL static is **8.2× faster at inference** (3.90 vs. 31.88 ms/WSI), **5.2× faster per epoch in training compute** (3.59 vs. 18.71 s/epoch), and uses **2.6× less training VRAM** (571.5 vs. 1,476.5 MiB), because MGPATH evaluates and backpropagates through a frozen 12-layer PLIP text transformer on every slide forward alongside GATConv message passing and Sinkhorn optimal transport.
3. **End-to-end bottleneck lies in offline feature extraction and I/O, not MIL compute**: For all methods except MGPATH, warm-cache disk I/O + H2D transfer for 107 slides (**0.90–1.56 s**) already exceeds GPU MIL inference time (**0.06–0.64 s**). In clinical or large-cohort deployment, multi-magnification overhead is dominated by offline WSI tiling and vision-encoder extraction across 5×, 10×, and 20× (where 5× and 10× add ~32.2% more patches on top of 20× on BRCA4: 434,627 + 1,682,351 vs. 6,573,322 patches).

---

## 5. Files in This Directory

- `resource_benchmark_summary.csv`: Machine-readable per-method timing, memory, parameter, and environment summary.
- `raw_logs/result_*.json`: Sanitized per-method timing and memory logs (no slide/patient IDs, no feature arrays, no predictions, no checkpoints; exact source & split SHA-256 hashes recorded).
- `summarize_benchmark.py`: Reproducible summarizer script generating `resource_benchmark_summary.csv` from `raw_logs/`.
- `complexity_derivation.md`: Finalized source-verified complexity and activation-memory derivation for all five methods.
- `reviewer4_comment4_response_draft.md`: Concise draft response to Reviewer 4 Comment 4 (and applicable to Reviewer 6 Comment 9).
- `brca4_plip_fold0_test_patch_counts.json` & `count_brca4_patches.py`: Fold-0 test patch-count audit.
- `LOCAL_CODEX_RESOURCE_BENCHMARK_TASK.md`, `MODEL_HANDOFF.md`, `complexity_derivation_draft.md`: Historical task specification, handoff record, and preliminary draft (superseded by `complexity_derivation.md`).

### Reproducing the Summary Table
```bash
python summarize_benchmark.py
```
