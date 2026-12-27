# Statistical Significance Testing Summary (Table 1: All 15 Baselines, 360 Paired Comparisons)

Addresses **Reviewer 5 (Comment 2)**, **Reviewer 3 (Comment 3)**, and **Reviewer 4 (Comment 4b)**.

## 1. Methodology & Supplementary Tables
- **Paired Design**: Five identical patient-grouped splits per task (`n = 5`, `df = 4`) across 4 tasks (BRACS7, BRACS3, BRCA4, TCGA-Lung), 2 encoders (CONCH, PLIP), 3 metrics (AUC, BACC, F1m), and all 15 Table 1 baselines (360 paired comparisons total).
- **Supplementary Table Bundle (`Table_Paired_TTest_SDMIL_Style.tex` / `.pdf`)**:
  - **Table S1**: Two-sided paired *t*-test `t(p)` matrix (`df = 4`) across all 15 Table 1 baselines (CONCH + PLIP merged).
  - **Table S2**: Strongest-baseline paired comparisons (24 cells) with mean difference, 95% *t*-CI, paired *t*(*p*), and exact two-sided Wilcoxon *p* (noting the `n = 5` minimum attainable two-sided exact Wilcoxon *p* = `0.0625`).
  - **Table S3**: Table 2 core semantic-prior ablation paired *t*-tests `t(p)` and 95% *t*-CIs on BRACS7, BRACS3, and BRCA4.
  - **Table S4**: Multi-seed ablation evaluation across three consecutive seeds `{2021, 2022, 2023}` on BRACS7 and BRACS3 (5 splits × 3 seeds = 120 runs).
- **Full Raw CSV**: `table1_all15_baselines_paired_t.csv` (360 rows; aggregate metrics only, no slide/patient IDs).

## 2. Summary Across All 15 Table 1 Baselines (Two-Sided Paired *t*-Test)

| Task | Encoder | AUC: Sig+ (*p* < 0.05 / < 0.01) | BACC: Sig+ (*p* < 0.05 / < 0.01) | F1m: Sig+ (*p* < 0.05 / < 0.01) | Sig− (*p* < 0.05) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BRACS7 | CONCH | 10/15 (6/15) | 8/15 (4/15) | 8/15 (4/15) | 0 |
| BRACS7 | PLIP | 10/15 (6/15) | 6/15 (2/15) | 6/15 (3/15) | 1 |
| BRACS3 | CONCH | 12/15 (6/15) | 10/15 (7/15) | 11/15 (3/15) | 0 |
| BRACS3 | PLIP | 6/15 (1/15) | 7/15 (4/15) | 8/15 (5/15) | 0 |
| BRCA4 | CONCH | 9/15 (2/15) | 11/15 (4/15) | 9/15 (3/15) | 0 |
| BRCA4 | PLIP | 1/15 (0/15) | 5/15 (1/15) | 3/15 (1/15) | 2 |
| TCGA-Lung | CONCH | 4/15 (2/15) | 3/15 (1/15) | 3/15 (1/15) | 0 |
| TCGA-Lung | PLIP | 14/15 (5/15) | 10/15 (6/15) | 10/15 (6/15) | 0 |
| **Total (360 pairs)** | — | **Win: 342/360 (95.0%)** | **Sig+ (*p* < 0.05): 184/360 (51.1%)** | **Sig+ (*p* < 0.01): 83/360 (23.1%)** | **3/360 (0.8%)** |

- **Against vision-language multi-scale baselines**: PSM-MIL outperforms **MGPATH** in 23/24 comparisons (18/24 at *p* < 0.05, 10/24 at *p* < 0.01, 0 significant losses) and **ViLa-MIL** in 22/24 comparisons (8/24 at *p* < 0.05, 2/24 at *p* < 0.01).

## 3. Strongest-Baseline Paired Tests (All 24 Cells Across All 15 Baselines, Including ViLa-MIL & MGPATH)

| Dataset | Encoder | Metric | Strongest Baseline | Mean Diff (pp) | 95% CI (pp) | *t* (df=4) | Paired *t* *p* | Exact Wilcoxon *p* |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| BRACS7 | CONCH | AUC | MAP-MIL | +0.78 | [-0.20, +1.77] | 2.21 | 0.0919 | 0.0625 |
| BRACS7 | CONCH | BACC | CLAM-SB | +4.30 | [-1.83, +10.43] | 1.95 | 0.1233 | 0.1250 |
| BRACS7 | CONCH | F1m | CLAM-SB | +4.21 | [-3.84, +12.26] | 1.45 | 0.2199 | 0.4375 |
| BRACS7 | PLIP | AUC | ViLa-MIL | -2.35 | [-3.97, -0.72] | -4.01 | 0.0160* | 0.0625 |
| BRACS7 | PLIP | BACC | AttriMIL | +0.57 | [-8.02, +9.17] | 0.18 | 0.8629 | 1.0000 |
| BRACS7 | PLIP | F1m | AttriMIL | -0.10 | [-5.56, +5.35] | -0.05 | 0.9609 | 1.0000 |
| BRACS3 | CONCH | AUC | CoD-MIL | +1.30 | [-1.91, +4.50] | 1.12 | 0.3242 | 0.3125 |
| BRACS3 | CONCH | BACC | ACMIL | +4.83 | [-0.36, +10.03] | 2.58 | 0.0612 | 0.1250 |
| BRACS3 | CONCH | F1m | Max-pooling | +4.83 | [+0.20, +9.46] | 2.89 | 0.0444* | 0.1250 |
| BRACS3 | PLIP | AUC | MAP-MIL | +0.07 | [-2.64, +2.78] | 0.07 | 0.9473 | 0.6250 |
| BRACS3 | PLIP | BACC | MAP-MIL | -0.75 | [-3.79, +2.29] | -0.69 | 0.5294 | 0.8750 |
| BRACS3 | PLIP | F1m | MAP-MIL | +0.19 | [-2.60, +2.97] | 0.19 | 0.8605 | 0.8125 |
| BRCA4 | CONCH | AUC | MAP-MIL | +0.72 | [+0.14, +1.29] | 3.47 | 0.0255* | 0.0625 |
| BRCA4 | CONCH | BACC | MHIM-MIL | +2.19 | [-4.20, +8.58] | 0.95 | 0.3957 | 0.6250 |
| BRCA4 | CONCH | F1m | MHIM-MIL | +1.63 | [-4.47, +7.73] | 0.74 | 0.4983 | 0.6250 |
| BRCA4 | PLIP | AUC | ViLa-MIL | -4.16 | [-7.61, -0.71] | -3.34 | 0.0287* | 0.0625 |
| BRCA4 | PLIP | BACC | CLAM-SB | +0.85 | [-4.12, +5.83] | 0.48 | 0.6584 | 0.8125 |
| BRCA4 | PLIP | F1m | RRT-MIL | +0.41 | [-8.10, +8.92] | 0.13 | 0.9003 | 0.8125 |
| TCGA-Lung | CONCH | AUC | AttriMIL | -0.18 | [-0.62, +0.25] | -1.17 | 0.3058 | 0.6250 |
| TCGA-Lung | CONCH | BACC | ACMIL | +0.28 | [-0.04, +0.60] | 2.45 | 0.0708 | 0.2500 |
| TCGA-Lung | CONCH | F1m | ACMIL | +0.30 | [-0.04, +0.63] | 2.45 | 0.0707 | 0.1250 |
| TCGA-Lung | PLIP | AUC | CoD-MIL | +0.43 | [+0.05, +0.80] | 3.12 | 0.0354* | 0.1250 |
| TCGA-Lung | PLIP | BACC | CoD-MIL | +0.95 | [-1.75, +3.66] | 0.98 | 0.3834 | 0.6250 |
| TCGA-Lung | PLIP | F1m | CoD-MIL | +1.04 | [-1.93, +4.01] | 0.97 | 0.3868 | 0.4375 |

*Note: Adding ViLa-MIL and MGPATH updates two PLIP AUC strongest-baseline comparators (BRACS7-PLIP AUC and BRCA4-PLIP AUC, where ViLa-MIL is the strongest baseline); all 12 CONCH cells and the remaining 10 PLIP cells are unchanged.*

## 4. Objective Draft Response (Reviewer 5 #2 / Reviewer 3 #3 / Reviewer 4 #4b)

### English
Thank you for this important suggestion. We have added paired statistical significance tests and 95% confidence intervals across the five paired splits for all 15 competing baselines in Table 1 (360 paired comparisons across 4 tasks, 2 encoders, and 3 metrics) as well as for the Table 2 ablations, together with patient-cluster bootstrap 95% confidence intervals where patient-level out-of-fold predictions are available (Supplementary Tables S1–S3).

Because the minimum attainable two-sided exact Wilcoxon signed-rank *p*-value with five splits is `2 × (1/2)^5 = 0.0625` (even when one method wins all 5 splits), we report two-sided paired *t*-tests (`df = 4`) and 95% *t*-confidence intervals as our primary split-level analysis alongside exact Wilcoxon *p*-values and Holm-adjusted *p*-values. Across all 360 paired comparisons in Table 1, PSM-MIL achieves higher 5-fold mean performance in 342/360 (95.0%) comparisons, with 184/360 (51.1%) statistically significant at *p* < 0.05 and 83/360 (23.1%) at *p* < 0.01 (and only 3/360 significant losses, concentrated in PLIP AUC). In particular, PSM-MIL significantly outperforms the competing vision-language multi-scale baseline MGPATH in 18/24 comparisons (*p* < 0.05) and ViLa-MIL in 8/24 comparisons (*p* < 0.05).

When restricting the comparison strictly to the single strongest baseline per task, encoder, and metric, several gains remain statistically significant under the paired *t*-test, including BRCA4-CONCH AUC over MAP-MIL (`+0.72 pp`, 95% CI `[+0.14, +1.29]`, *p* = `0.0255`, 5/5 splits), BRACS3-CONCH F1m over Max-pooling (`+4.83 pp`, 95% CI `[+0.20, +9.46]`, *p* = `0.0444`), and TCGA-Lung-PLIP AUC over CoD-MIL (`+0.43 pp`, 95% CI `[+0.05, +0.80]`, *p* = `0.0354`). Other narrow leads over the strongest baseline, such as BRACS7-CONCH AUC over MAP-MIL (`+0.78 pp`, 5/5 splits, *p* = `0.0919`) and BRACS3-PLIP AUC over MAP-MIL (`+0.07 pp`, *p* = `0.9473`), do not reach two-sided significance at *p* < 0.05, and none of the 24 strongest-baseline comparisons remain below 0.05 after family-wise Holm correction. We also repeated the core Table 2 ablations across two additional matched seeds on BRACS7 and BRACS3 (80 additional runs; Supplementary Table S4), which confirms that while Full PSM-MIL retains a consistent AUC edge on BRACS7, threshold-dependent BACC and F1m exhibit higher run-to-run variance across seeds. We have updated Section 4.4 and the Conclusions to reflect these statistical boundaries accurately.

### 中文对照
感谢审稿人的重要建议。我们已在 5 个配对划分上为 Table 1 的全部 15 个对比基线（4 个任务 × 2 个编码器 × 3 项指标，共 360 组配对比较）及 Table 2 消融实验补充了配对统计显著性检验与 95% 置信区间，并在具备患者级折外预测的数据集上补充了患者聚类 Bootstrap 95% 置信区间（见补充表 S1–S3）。

由于 5 折配对下双侧精确 Wilcoxon 符号秩检验的最小理论可达 *p* 值为 `2 × (1/2)^5 = 0.0625`（即使某方法 5 折全胜也无法低于 0.05），我们将双侧配对 *t* 检验（`df = 4`）及 95% 置信区间作为 5 折主分析，并同步报告精确 Wilcoxon *p* 值与 Holm 校正 *p* 值。在 Table 1 全部 360 组配对比较中，PSM-MIL 在 342/360（95.0%）组中均值领先，其中 184/360（51.1%）达到 *p* < 0.05 统计显著、83/360（23.1%）达到 *p* < 0.01 高度显著，仅 3/360 组显著落后（集中于 PLIP AUC）。特别是对比同类多尺度视觉-语言基线，PSM-MIL 在 18/24 组比较中显著优于 MGPATH（*p* < 0.05），在 8/24 组中显著优于 ViLa-MIL（*p* < 0.05）。

当严格限定为与每项均值最高的单一最强基线对比时，仍有若干提升在配对 *t* 检验下达到统计显著，包括 BRCA4-CONCH AUC 相对 MAP-MIL（`+0.72 pp`，95% CI `[+0.14, +1.29]`，*p* = `0.0255`，5 折全胜）、BRACS3-CONCH F1m 相对 Max-pooling（`+4.83 pp`，95% CI `[+0.20, +9.46]`，*p* = `0.0444`）以及 TCGA-Lung-PLIP AUC 相对 CoD-MIL（`+0.43 pp`，95% CI `[+0.05, +0.80]`，*p* = `0.0354`）。其余对最强基线的窄幅领先（如 BRACS7-CONCH AUC 相对 MAP-MIL `+0.78 pp`、5 折全胜但双侧 *p* = `0.0919`，以及 BRACS3-PLIP AUC 相对 MAP-MIL `+0.07 pp`、*p* = `0.9473`）未达到双侧 *p* < 0.05，且在 24 项最强基线族内 Holm 校正后均高于 0.05。此外，我们还在 BRACS7 和 BRACS3 上额外补充了 2 组匹配随机种子的核心消融重复实验（共 80 次训练，见补充表 S4），结果表明 Full PSM-MIL 在 BRACS7 的 AUC 上保持稳定优势，而阈值相关的 BACC 和 F1m 在不同随机种子间波动更大。我们已在修订稿 Section 4.4 与结论中据此如实界定了统计显著性边界。
