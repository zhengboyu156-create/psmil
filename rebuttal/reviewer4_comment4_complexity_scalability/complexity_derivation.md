# Source-Based Computational and Memory Complexity Derivation

This document supersedes the preliminary `complexity_derivation_draft.md` and derives exact per-WSI (batch size = 1) forward time complexity, training-step overhead, and activation-memory scaling directly from the benchmarked source code for all five methods on **BRCA4 (PLIP 512-dim cached features, $C = 4$ classes, float32)**.

## Shared Notation

- $N_s$: number of patches (instances) at magnification $s \in \{5\times, 10\times, 20\times\}$. On the fixed BRCA4 fold-0 test set (107 WSIs):
  - $N_{5\times}$: median $772$, p90 $1{,}361$, max $2{,}064$
  - $N_{10\times}$: median $2{,}988$, p90 $5{,}255$, max $8{,}140$
  - $N_{20\times}$: median $11{,}679$, p90 $20{,}557$, max $32{,}125$
  - Combined three-scale count $N_{\mathrm{tot}} = N_{5\times} + N_{10\times} + N_{20\times}$: up to $42{,}329$ patches on the largest test slide.
- $E_s$: number of directed graph edges at scale $s$ (MGPATH only). On the 107 fold-0 test slides:
  - $E_{10\times}$ (`graphs_s_1024`): median $11{,}344$, p90 $19{,}854$, max $31{,}468$
  - $E_{5\times}$ (`graphs_l_2048`): median $2{,}892$, p90 $5{,}114$, max $7{,}888$
- $d = 512$: input PLIP feature dimension.
- $C = 4$: number of classes (PAM50 subtypes).
- $S$: number of magnification branches processed ($S = 3$ for PSM-MIL; $S = 1$ for MAP-MIL; $S = 2$ for CoD-MIL, ViLa-MIL, and MGPATH).
- **Fixed vs. WSI-dependent parameters**: All model weights, class count $C$, prototype/center counts ($K$), hidden widths ($h$), and prompt lengths ($L_{\mathrm{tok}}$) are fixed constants independent of WSI size. Only $N_s$ (and $E_s$ for MGPATH) grow with slide area.
- **No $O(N_s^2)$ full patch self-attention** occurs in any of the five audited implementations.

---

## 1. PSM-MIL (`ThreeBranchABMIL_TEXT`)

### Inspected Source & SHA-256
- **Paper static formulation** (`source/PSM-MIL`, Eq. 3–22 & Algorithm 1):
  - `models/three_branch_abmil_text.py` (`0eeba7e1...`, `ThreeBranchABMIL_TEXT.forward`, lines 92–143)
  - `models/abmil_text.py` (`e04a7de1...`, `AttentionGated.forward` lines 101–129; `ABMIL_TEXT._compute_text_intent` lines 331–384; `ABMIL_TEXT.forward` lines 386–507)
  - Parameters: **1,980,294 total** (**1,974,150 active & trainable**; 3 unused fallback linear classifiers of $4 \times 512$ account for 6,144 inactive parameters when text guidance is enabled).
- **Historical BRCA4-PLIP adaptive variant** (`TPPR-MIL11`, verified `1.19e-7` match to Table 1 `split_0_results.pkl`):
  - `models/three_branch_abmil_text.py` (`58960983...`, `ScaleAdaptiveFusion.forward` lines 53–68; `ThreeBranchABMIL_TEXT.forward` lines 361–470)
  - `models/abmil_text.py` (`7a025476...`)
  - Parameters: **2,048,135 total** (**2,041,991 active & trainable**). Adds a 67,841-parameter `ScaleAdaptiveFusion` MLP ($516 \to 128 \to 1$ per scale) over the three pooled bag embeddings ($O(S d h_f)$ with $h_f = 128$, independent of $N_s$).

### Exact Operator Breakdown (per scale $s \in \{5\times, 10\times, 20\times\}$, $d = 512$, $h = 128$)
1. **Visual projection** (`self.feature`): `Linear(d, d, bias=False) + ReLU` on $[N_s, d]$ $\rightarrow$ $O(N_s d^2)$ (`2 * N_s * 512^2` FLOPs).
2. **Slide global mean & text-intent gate** (`_compute_text_intent`):
   - `bag_mean = H.mean(dim=0)` $\rightarrow$ $O(N_s d)$.
   - `text_proj = fc_text(_text_proto)` on $[C, d]$ $\rightarrow$ $O(C d^2)$.
   - Cosine similarity + softmax + weighted sum $\rightarrow$ $O(C d)$.
   - Channel-wise modulation `H_att = H * sigmoid(intent)` $\rightarrow$ $O(N_s d)$.
3. **Gated attention pooling** (`AttentionGated`):
   - Two projections `Linear(d, h, bias=False)` (`attention_a`, `attention_b`) + elementwise gate + `Linear(h, 1, bias=False)` $\rightarrow$ $O(N_s d h)$.
   - Softmax + weighted sum `M = A @ H_att` $\rightarrow$ $O(N_s d)$.
4. **Cosine prototype classification**: `fc_text` + normalized dot product $\rightarrow$ $O(C d^2 + C d)$ (independent of $N_s$).
5. **Multi-scale logit fusion**:
   - Paper static: `softmax(raw_alpha)` weighted sum over $S = 3$ logit vectors $\rightarrow$ $O(S C)$.
   - Historical adaptive: 3-scale MLP `ScaleAdaptiveFusion` over pooled $[1, d+4]$ vectors $\rightarrow$ $O(S d h_f + S C)$ (independent of $N_s$).

### Asymptotic Complexity & Memory Scaling
- **Inference time**: $O\!\left(\sum_{s \in \{5\times,10\times,20\times\}} N_s (d^2 + d h) + S C d^2\right)$, strictly **linear** in $N_{\mathrm{tot}} = N_{5\times} + N_{10\times} + N_{20\times}$.
- **Training step**: Same $O(\sum_s N_s (d^2 + d h))$ order plus a constant-factor backward pass; auxiliary branch cross-entropy losses (`L_aux`) reuse the three branch logits already computed in forward (`maplite_enable=False`), adding only $O(S C)$ work.
- **Activation memory**:
  - Training retains `H`, `H_att`, and `AttentionGated` intermediates (`a`, `b`, `A`) across all three branches for backpropagation: $O\!\left(\sum_s N_s (d + h)\right)$ (measured peak: **571.5 MiB allocated / 1,162 MiB reserved** on RTX 5070 Ti for paper static; **572.6 / 1,164 MiB** for historical adaptive).
  - Inference (`torch.no_grad()`) does not retain backward graphs; peak memory holds the three input tensors and single-branch intermediates: $O\!\left(\sum_s N_s d + \max_s N_s (d + h)\right)$ (measured peak: **286.7 MiB allocated / 698 MiB reserved**).

---

## 2. MAP-MIL (`AttnMIL6`)

### Inspected Source & SHA-256
- `architecture/transformer.py` (`3c1ddce5...`, `AttnMIL6.forward`, lines 663–720)
- `architecture/network.py` (`19b3333d...`, `DimReduction`, `Classifier_1fc`)
- `architecture/Attention.py` (`Attention_Gated`)
- Training loss & pseudo-bag loop: `run_bracs3_mapmil_conch_31063.py` (`d2884e33...`, `mapmil_loss`)
- Parameters: **198,021 total / trainable** ($d = 512$, $D_{\mathrm{inner}} = 256$, $h = 128$, $C = 4$).

### Exact Operator Breakdown (20× only, $N_{20}$)
- **Preprocessing**: Per-slide `F.layer_norm` on $[N_{20}, d]$ $\rightarrow$ $O(N_{20} d)$ (in DataLoader / CPU preprocessing).
- **Inference forward** (`use_attention_mask=False, pseudo_bag=False`):
  1. `DimReduction`: `Linear(512, 256, bias=False) + ReLU` $\rightarrow$ $O(N_{20} d D_{\mathrm{inner}})$.
  2. `Attention_Gated`: `V, U: Linear(256, 128)` + `Linear(128, 1)` + softmax + `A @ x` $\rightarrow$ $O(N_{20} D_{\mathrm{inner}} h)$.
  3. `Slide_classifier`: `Linear(256, 4)` $\rightarrow$ $O(D_{\mathrm{inner}} C)$.
- **Training step** (`mapmil_loss`, `numGroup = 4`, `mask_drop = 0.05`, `topk = 0.05`):
  1. **Main masked forward**: `DimReduction` + `Attention_Gated` + `torch.argsort` ($O(N_{20} \log N_{20})$) + random masking of 5% non-top-5% patches + pooling.
  2. **Attention-stratified pseudo-bag partitioning**: `torch.topk(attn, N_20)` ($O(N_{20} \log N_{20})$) + CPU numpy split into $G = 4$ disjoint pseudo-bags whose sizes sum to $N_{20}$.
  3. **$G = 4$ additional forward passes** (`model(group_bag, pseudo_bag=True)`) over the 4 disjoint sub-bags (combined patch count $= N_{20}$), plus $G$ cross-entropy terms and `MSE*` feature dispersion loss ($O(G D_{\mathrm{inner}})$).
  - Thus, each training step executes **2× the patch-projection/attention FLOPs** of a single pass (1 full masked pass + 4 sub-bags summing to $N_{20}$), plus **$O(N_{20} \log N_{20})$ sorting and 5× kernel-launch / CPU-GPU sync overhead** — directly explaining why MAP-MIL has the fastest model-only inference (**0.51 ms/WSI**) yet **3.1× slower per-epoch GPU training compute** than PSM-MIL static (**11.19 s vs. 3.59 s/epoch**).

### Asymptotic Complexity & Memory Scaling
- **Inference time**: $O(N_{20} (d D_{\mathrm{inner}} + D_{\mathrm{inner}} h))$.
- **Training step**: $O(N_{20} (d D_{\mathrm{inner}} + D_{\mathrm{inner}} h + \log N_{20}))$ with $2\times$ patch compute and $1 + G = 5$ forward invocations per slide.
- **Activation memory**:
  - Training retains activations from the full masked pass **and** all $G = 4$ pseudo-bag passes simultaneously until `loss.backward()`: $O(N_{20} (D_{\mathrm{inner}} + h))$ with a ~2× constant factor (measured peak: **426.1 MiB allocated / 722 MiB reserved**).
  - Inference: $O(N_{20} (d + D_{\mathrm{inner}}))$ (measured peak: **160.1 MiB allocated / 312 MiB reserved**).

---

## 3. CoD-MIL (`CoT_BRACS`)

### Inspected Source & SHA-256
- `models/model_CoT_bracs.py` (`e703a7de...`, `AttentionBlock.forward` lines 102–110; `CoT_BRACS.forward` lines 135–238)
- `utils/core_utils.py` (`5ce161e8...`), `main.py` (`5a8d8572...`)
- Parameters: **656,769 total / trainable** (`AttentionBlock(512, 128)` shared by 10× and selected 20× patches + 2-layer `fc_text: 512 -> 512 -> 512`).
- **Source correction vs. preliminary draft**: The actual BRCA4 implementation (`CoT_BRACS`) does **not** invoke `MultiheadAttention` or any transformer self-attention layer; it uses only `AttentionBlock`, `fc_text`, linear matrix-vector projections, and top-$k$ indexing.

### Exact Operator Breakdown (10× all patches + up to $Q = \min(N_{10}, 16)$ mapped 20× patches)
1. **Cross-scale map lookup** (`_load_map_cached`): On first access per slide, loads `_map_info.pt` and builds a 1D `10x -> 20x` index array on CPU; subsequent passes transfer the cached $[N_{10}]$ `int64` tensor to GPU ($O(N_{10})$).
2. **10× branch**: `AttentionBlock` on $[N_{10}, d]$ ($O(N_{10} d h)$) + `fc_text` on $[2C, d]$ ($O(C d^2)$) + patch-class similarity `text_low @ M.T` ($O(N_{10} C d)$).
3. **Background loss & top-$k$ selection**: `torch.topk` for top 10% (`0.1 * N_{10}`) background exclusion and `k_select = min(N_{10}, 16)` high-res selection ($O(N_{10} \log N_{10})$ worst-case; $O(N_{10})$ average selection) + background similarity sum ($O(N_{10} C d)$).
4. **20× branch**: Indexes at most $Q \le 16$ patches from `x_l` (`[N_{20}, d]`) and runs `AttentionBlock` + similarity on $[Q, d]$ $\rightarrow$ $O(Q (d h + C d))$, which is **$O(1)$ with respect to $N_{20}$** (over 99.8% of 20× patches are never processed by neural layers, though the full `x_l` tensor is still loaded into GPU memory for indexing).

### Asymptotic Complexity & Memory Scaling
- **Inference & training compute**: $O(N_{10} (d h + C d + \log N_{10}) + Q d h + C d^2)$ with $Q \le 16$. Because $N_{10}$ is ~4× smaller than $N_{20}$ and there is no $d \times d$ visual linear layer on patches, CoD-MIL achieves the lowest GPU training compute (**1.60 s/epoch**) and lowest VRAM (**195.5 MiB** train / **131.4 MiB** infer allocated).
- **Activation memory**: $O(N_{10} (d + h) + N_{20} d)$ (the $N_{20} d$ term is input-tensor residency only; neural activations scale with $N_{10}$ and $Q \le 16$).

---

## 4. ViLa-MIL (`ViLa_MIL_Model`, PLIP Adapted)

### Inspected Source & SHA-256
- `models/model_ViLa_MIL.py` (`53c8c1af...` — byte-identical to `rebuttal/vila_plip_four_datasets_5fold_30ep/manifests/brca4.json`; `ViLa_MIL_Model.forward`, lines 187–245)
- `models/model_utils.py` (`8a0a91de...`, `MultiheadAttention` / `multi_head_attention_forward`)
- Parameters: **2,307,649 total / trainable** (`cross_attention_1`, `cross_attention_2` each with `embed_dim=512, num_heads=1`, `attention_V/U/weights` with `D=192`, `LayerNorm(512)`, and `learnable_image_center` of shape `[16, 1, 512]`).
- **Coordinate verification**: `coord_s` and `coords_l` are passed as arguments to `ViLa_MIL_Model.forward(x_s, coord_s, x_l, coords_l, label)` and **are never referenced in any arithmetic operation** inside `forward`; they affect only dataset I/O and H2D transfer.

### Exact Operator Breakdown (10× and 20×, $K = 16$ prototypes, $C = 4$ classes, $d = 512$, $h = 192$)
For each scale $s \in \{10\times, 20\times\}$:
1. **Prototype-guided cross-attention (`cross_attention_1`)**: Query = `learnable_image_center` $[K, 1, d]$, Key = Value = $M_s \in \mathbb{R}^{N_s \times d}$:
   - Linear K/V projections on $N_s$ patches: `Linear(d, 2d)` $\rightarrow$ $O(N_s d^2)$.
   - Cross-attention weights `bmm([1, K, d], [1, d, N_s])` + softmax + `bmm([1, K, N_s], [1, N_s, d])` $\rightarrow$ $O(N_s K d)$.
   - Output projection + `LayerNorm` on $K$ prototypes $\rightarrow$ $O(K d^2)$.
2. **Prototype gated attention pooling**: `Attention(512 -> 192 -> 1)` over the $K = 16$ prototypes $\rightarrow$ $O(K d h)$ (independent of $N_s$).
3. **Context-guided text cross-attention (`cross_attention_2`)**: Query = `text_features` $[C, 1, d]$, Key = Value = `cat(prototypes, M_s)` of length $K + N_s$:
   - Linear K/V projections on $N_s + K$ tokens: `Linear(d, 2d)` $\rightarrow$ $O((N_s + K) d^2)$.
   - Cross-attention weights `[1, C, d] @ [1, d, N_s + K]` + softmax + value aggregation $\rightarrow$ $O((N_s + K) C d)$.
4. **Logit matching**: Dot product between slide embedding and updated text features for both scales $\rightarrow$ $O(C d)$.

### Asymptotic Complexity & Memory Scaling
- **Inference time**: $O\!\left(\sum_{s \in \{10\times, 20\times\}} N_s (d^2 + (K + C) d)\right)$ with $K = 16, C = 4$. Linear in $N_{10} + N_{20}$ (no $O(N_s^2)$ term), **but** every patch passes through **four** $d \times d$ linear projections (K and V in both `cross_attention_1` and `cross_attention_2`), explaining why ViLa-MIL uses **higher VRAM** (**771.5 MiB** train / **443.8 MiB** infer allocated) and **higher inference latency** (**4.87 ms** median, **14.90 ms** max) than three-scale PSM-MIL static (**571.5 / 286.7 MiB**, **3.90 ms** median, **6.47 ms** max).
- **Training step**: Same order plus backward pass through both cross-attention layers and prototype updates; note that ViLa-MIL's PLIP adaptation uses precomputed text tensors (`use_external_text_features=True`), avoiding a live text encoder pass (whereas original CLIP-RN50 ViLa-MIL would additionally run a text transformer every forward).
- **Activation memory**: $O\!\left(\sum_{s \in \{10\times, 20\times\}} N_s (d + K + C)\right)$ with high constant factor from materialized K, V, and attention-weight tensors in both cross-attention layers across both scales.

---

## 5. MGPATH (`MGPATHPlipInputAdapter`)

### Inspected Source & SHA-256
- `third_party/MGPATH/src/models/mgpath.py` (`e97b56c2...`, `PromptLearner.forward` lines 169–226; `PLIPTextEncoder.forward` lines 88–124; `MGPATH.forward` lines 409–475; `Sinkhorn` lines 507–522)
- `run_mgpath_plip_adapter.py` (`bc718117...`, `MGPATHPlipInputAdapter`, multiclass `_multiclass_do_ot`)
- Parameters: **38,422,017 total** (**592,385 trainable**; 37,829,632 frozen PLIP text transformer parameters).

### Exact Operator Breakdown (10× small + 5× large + precomputed spatial GAT graphs + live PLIP text encoder)
1. **Per-forward PLIP text encoding** (`PromptLearner` + `PLIPTextEncoder`):
   - Constructs $P = N_{\mathrm{prompt}} \cdot 2C = 4 \times 8 = 32$ token sequences of fixed length $L_{\mathrm{tok}} = 77$ with learnable context vectors `ctx` of shape $[4, 16, 512]$.
   - Runs the **full 12-layer PLIP CLIPTextEncoder** ($d_{\mathrm{txt}} = 512$, $L_{\mathrm{tok}} = 77$) on all 32 sequences **on every single WSI forward pass**: $O(P \cdot L_{\mathrm{enc}} (L_{\mathrm{tok}}^2 d_{\mathrm{txt}} + L_{\mathrm{tok}} d_{\mathrm{txt}}^2))$ (constant w.r.t. $N_s$, but large fixed cost!).
   - **Critical training overhead**: Even though transformer weights are frozen (`requires_grad=False`), gradients must flow **backward through all 12 transformer layers** to update `prompt_learner.ctx`, saving all 12 layers' activations for $32 \times 77$ tokens!
2. **Spatial graph message passing (`GATConv(512, 512)`, single head)** for $s \in \{10\times, 5\times\}$:
   - Linear node transform $O(N_s d^2)$ + edge attention & neighborhood aggregation over $E_s$ directed edges (+ self-loops) $O((E_s + N_s) d)$.
3. **Dual multi-center attention (`aggregator`)** with $M = 64$ `learnable_image_center` tokens:
   - Computes `standard_attention` twice per scale (raw patch features $M_s$ and graph features $M_{\mathrm{graph}, s}$): $O(N_s M d)$ per scale.
4. **Multiclass Sinkhorn optimal transport (`_multiclass_do_ot`)**:
   - Pairwise similarity between $M = 64$ visual centers and $N_{\mathrm{prompt}} = 4$ text prompt groups across $C = 4$ classes: $O(M N_{\mathrm{prompt}} C d)$.
   - Up to $T \le 100$ Sinkhorn iterations (under `torch.no_grad()`, early-stopping at `thresh=1e-2`): $O(T C M N_{\mathrm{prompt}})$ per scale.

### Asymptotic Complexity & Memory Scaling
- **Inference time**: $O\!\left(\sum_{s \in \{5\times, 10\times\}} (N_s d^2 + E_s d + N_s M d) + P L_{\mathrm{enc}} (L_{\mathrm{tok}}^2 d_{\mathrm{txt}} + L_{\mathrm{tok}} d_{\mathrm{txt}}^2) + T C M N_{\mathrm{prompt}}\right)$. Although MGPATH omits 20× entirely, the fixed per-slide 12-layer PLIP text encoder pass dominates latency (**31.88 ms/WSI**, **8.2× slower** than PSM-MIL static), with tiny IQR (**0.73 ms**) confirming the constant text-encoder bottleneck.
- **Training step**: Backpropagating through the frozen 12-layer text transformer to `ctx` plus GATConv and 64-center attention yields **18.71 s/epoch** GPU compute (**5.2×** PSM-MIL static) and **1,476.5 MiB** allocated VRAM (**2.6×** PSM-MIL static).
- **Offline graph construction**: Precomputing 4-neighbor/kNN spatial graphs (`prepare_brca4.py`) is an additional preprocessing stage outside MIL timing ($O(N_s \log N_s)$ per slide via grid hashing or KD-tree).

---

## Summary Comparison Table

| Method | Scales & Extra Inputs | Per-WSI Inference Complexity | Training Overhead vs. Inference | Peak Activation Memory Scaling (Train) |
|---|---|---|---|---|
| **PSM-MIL (paper static)** | 5×, 10×, 20× + precomputed text | $O\!\left(\sum_{s\in\{5,10,20\}} N_s (d^2 + dh) + SCd^2\right)$ | $1\times$ forward + backprop + $O(SC)$ aux CE | $O\!\left(\sum_{s\in\{5,10,20\}} N_s(d + h)\right)$ |
| **PSM-MIL (hist. adaptive)** | 5×, 10×, 20× + precomputed text + fusion MLP | Same + $O(S d h_f)$ (independent of $N_s$) | Same + gradient clip & adaptive gate MLP | Same + $O(S h_f)$ |
| **MAP-MIL** | 20× only (+ LayerNorm) | $O(N_{20}(d D_{\mathrm{in}} + D_{\mathrm{in}} h))$ | $2\times$ patch compute ($1$ masked + $4$ pseudo-bags) + $O(N_{20}\log N_{20})$ sort | $O(N_{20}(D_{\mathrm{in}} + h))$ ($\sim 2\times$ factor) |
| **CoD-MIL (`CoT_BRACS`)** | 10× + top-16 mapped 20× + precomputed text | $O(N_{10}(dh + Cd + \log N_{10}) + Qdh)$, $Q\le 16$ | $1\times$ forward + background CE + backprop | $O(N_{10}(d+h) + N_{20}d)$ |
| **ViLa-MIL (PLIP adapted)** | 10×, 20× + precomputed text (+ unused coords) | $O\!\left(\sum_{s\in\{10,20\}} N_s(d^2 + (K+C)d)\right)$, $K=16$ | $1\times$ forward (4× $N_s d^2$ proj) + backprop | $O\!\left(\sum_{s\in\{10,20\}} N_s(d + K + C)\right)$ |
| **MGPATH (PLIP adapted)** | 10×, 5× + GAT graphs + live PLIP text encoder | $O\!\left(\sum_{s\in\{5,10\}} (N_s d^2 + E_s d + N_s M d) + T_{\mathrm{txt}}\right)$, $M=64$ | Backprop through 12-layer frozen text transformer to `ctx` + GAT + OT | $O\!\left(\sum_{s\in\{5,10\}} (N_s(d+M) + E_s) + M_{\mathrm{txt}}\right)$ |
