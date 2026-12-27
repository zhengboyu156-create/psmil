# Reviewer 6, Comment 6: Pathology Text Wording and Structure Sensitivity

## 1. Experimental Protocol (Zero-Retraining Stress Test)
- **Dataset & Encoder:** TCGA-BRCA PAM50 4-class subtyping (`BRCA4`), CONCH ViT-B-16 features, five-fold cross-validation (517 WSIs total).
- **Checkpoints:** Saved five-fold Full PSM-MIL weights trained with the original three-description prototypes. No retraining or fine-tuning is performed when swapping text prototypes at inference time.
- **Perturbation Conditions:**
  1. `Original (3-desc avg, reference)`: Saved three-description averaged prototypes per class and magnification (`5x`, `10x`, `20x`).
  2. `Template-stripped (3-desc avg)`: Removes leading magnification and template prefixes (e.g., `"A 5x H&E..."`, `"At 10x medium power, ..."`, `"Low-power pathology field of..."`) from all three descriptions before encoding and averaging.
  3. `Paraphrased & reordered (3-desc avg)`: Strips template prefixes, reverses comma/colon-separated morphological clauses, and substitutes standard pathology synonyms (e.g., `architecture -> structural pattern`, `morphology -> histologic appearance`, `necrosis -> necrotic change`, `lymphocytes -> lymphocytic infiltrate`, `cellularity -> cell density`).
  4. `Single description #1 / #2 / #3 (no avg)`: Uses only one individual description per class and magnification without three-description averaging.
  5. `Morphology-only rewrite (no subtype name)`: Replaces the prompts with an independent morphology-only prompt set that omits explicit PAM50 molecular subtype names (`Luminal A/B`, `Basal-like`, `HER2-enriched`).

## 2. Summary Results (`Table R1`)

| Text Prototype Setting | Cosine Sim. | AUC (%) | ΔAUC (pp) | BACC (%) | ΔBACC (pp) | F1m (%) | ΔF1m (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original (3-desc avg, reference)** | **1.000** | **83.14 ± 2.67** | **0.00** | **57.67 ± 6.32** | **0.00** | **56.55 ± 7.73** | **0.00** |
| Template-stripped (3-desc avg) | 0.870 | 83.02 ± 2.87 | -0.12 | 56.88 ± 5.33 | -0.79 | 56.07 ± 6.97 | -0.48 |
| Paraphrased & reordered (3-desc avg) | 0.776 | 82.83 ± 3.08 | -0.30 | 57.11 ± 5.17 | -0.55 | 55.03 ± 6.28 | -1.52 |
| Single description #1 (no avg) | 0.795 | 81.39 ± 1.57 | -1.75 | 55.88 ± 4.59 | -1.79 | 55.30 ± 6.21 | -1.25 |
| Single description #2 (no avg) | 0.810 | 82.61 ± 2.84 | -0.53 | 55.49 ± 4.21 | -2.18 | 54.84 ± 4.92 | -1.70 |
| Single description #3 (no avg) | 0.810 | 82.40 ± 2.74 | -0.74 | 57.38 ± 5.60 | -0.29 | 56.34 ± 7.00 | -0.20 |
| Morphology-only rewrite (no subtype name) | 0.756 | 80.59 ± 2.40 | -2.54 | 54.29 ± 4.27 | -3.38 | 52.51 ± 6.24 | -4.04 |

## 3. Response Draft (English)

Thank you for raising this important question. Because PSM-MIL uses pathology text prototypes to guide both visual feature modulation and cosine-similarity classification, we conducted a zero-retraining wording and structure sensitivity experiment on BRCA4 (CONCH, five-fold cross-validation, 517 WSIs). Specifically, we kept the trained five-fold PSM-MIL weights fixed and replaced the stored text prototypes at inference time with four categories of perturbed descriptions: (i) removing leading magnification and sentence templates (`Template-stripped`), (ii) stripping templates, reversing clause order, and substituting standard pathology synonyms (`Paraphrased & reordered`), (iii) using only a single description per class and scale without three-description averaging (`Single description #1/#2/#3`), and (iv) replacing the prompts with an independent morphology-only rewrite that omits explicit PAM50 molecular subtype names (`Morphology-only rewrite`). The results are summarized in Table R1.

Three findings emerge from this sensitivity analysis:

1. **Robustness to surface phrasing and sentence structure.** Under zero-retraining inference, stripping template prefixes changes AUC by only `-0.12` percentage points (`83.14%` to `83.02%`), BACC by `-0.79` percentage points, and F1m by `-0.48` percentage points. Even after aggressive paraphrasing and clause reordering (which lowers mean prototype cosine similarity to `0.776`), AUC decreases by only `-0.30` percentage points (`82.83%`) and BACC by `-0.55` percentage points (`57.11%`). This confirms that PSM-MIL does not rely on memorized sentence templates.
2. **Stabilizing role of multi-description averaging.** Using any individual description alone consistently underperforms the three-description average across all three metrics (AUC drops by `-0.53` to `-1.75` percentage points; BACC drops by `-0.29` to `-2.18` percentage points). This directly validates our design choice to average three complementary descriptions per category and magnification to reduce single-sentence wording variance.
3. **Dependence on substantive clinical semantics rather than formatting.** When replacing the prompts with a morphology-only rewrite that removes explicit subtype terminology, zero-retraining AUC remains competitive at `80.59%` (`-2.54` percentage points), while BACC and F1m decrease by `-3.38` and `-4.04` percentage points. Together with the Table 2 semantic controls (where random or class-shuffled prototypes cause larger degradation), this gradient shows that PSM-MIL is resilient to reasonable phrasing variations while still depending on accurate diagnostic terminology and morphological content.

## 4. 中文对照

感谢审稿人提出这一重要问题。由于 PSM-MIL 的病理文本原型同时参与视觉特征调制和余弦相似度分类，我们在 BRCA4（CONCH，5 折交叉验证，共 517 张 WSI）上补充了一项零重训的病理文本措辞与结构敏感性实验。具体做法是固定已训练好的 5 折 PSM-MIL 权重不变，在推理阶段直接将原文本原型替换为四类扰动描述：(1) 去掉句首倍率与固定句式前缀（`Template-stripped`）；(2) 去前缀后反转分句语序并替换标准病理同义词（`Paraphrased & reordered`）；(3) 取消 3 条描述平均，仅使用每类每尺度中的单条描述（`Single description #1/#2/#3`）；(4) 使用另一套不包含 PAM50 分子亚型名称的纯形态学重写描述（`Morphology-only rewrite`）。结果汇总于 Table R1。

该敏感性分析得出三点明确结论：

1. **对表面措辞与句式结构具有较强稳健性。** 在不重训的严苛推理条件下，去除句式模板前缀后 AUC 仅变化 `-0.12` 个百分点（`83.14%` 变为 `83.02%`），BACC 和 F1m 分别仅变化 `-0.79` 和 `-0.48` 个百分点；即使进行同义词替换与分句倒序（原型平均余弦相似度降至 `0.776`），AUC 也仅下降 `-0.30` 个百分点（`82.83%`），BACC 仅下降 `-0.55` 个百分点（`57.11%`）。这说明模型并未过拟合到固定句式模板。
2. **多描述平均有效降低单句措辞方差。** 仅使用任意单条描述时，三项指标均一致低于 3 条描述平均（AUC 下降 `-0.53` 至 `-1.75` 个百分点，BACC 下降 `-0.29` 至 `-2.18` 个百分点）。这一结果直接验证了本文“每类每尺度融合 3 条互补描述取平均”设计的必要性。
3. **模型依赖实质性的临床语义而非表面格式。** 替换为去掉分子亚型名称的纯形态学重写后，零重训 AUC 仍保持在 `80.59%`（`-2.54` 个百分点），BACC 和 F1m 分别下降 `-3.38` 和 `-4.04` 个百分点。结合表 2 的语义对照消融（随机或错配原型导致更大幅度下降），这种逐级变化表明 PSM-MIL 对合理的措辞变动具备稳健性，同时仍依赖准确的诊断术语与形态学语义对齐。
