# Reviewer 3 Comment 4 & Reviewer 6 Comment 11: Independent External Validation on CPTAC-BRCA

## Experimental Protocol
- **External Cohort**: CPTAC-BRCA (115 patients, 382 diagnostic WSIs, four-class PAM50 subtyping: Luminal A, Luminal B, Basal-like, HER2-enriched).
- **Zero-Shot Evaluation**: Direct transfer of the five TCGA-BRCA CONCH fold checkpoints (no retraining, no target-domain fine-tuning, no threshold tuning).
- **Feature Space Alignment**: CPTAC-BRCA CONCH embeddings were aligned to the exact TCGA-BRCA CONCH `proj_contrast=True, normalize=False` feature space via `model.visual.proj_contrast` (verified `0.00e+00` max absolute numerical difference against direct `encode_image(..., proj_contrast=True, normalize=False)`).
- **Privacy Note**: Only aggregate cohort-level metrics are archived here. No patient IDs, slide IDs, raw features, or per-slide predictions are stored in this repository.

## Table S1: Zero-Shot External Validation on CPTAC-BRCA (Patient-Level 5-Fold Mean ± SD)

| Method | AUC (%) | BACC (%) | F1m (%) |
| :--- | :---: | :---: | :---: |
| MeanMIL | 82.60 ± 1.99 | 42.53 ± 3.23 | 39.34 ± 3.77 |
| MaxMIL | 80.32 ± 2.62 | 40.33 ± 1.95 | 38.70 ± 2.72 |
| ABMIL | 85.38 ± 2.55 | 50.52 ± 3.76 | **50.94 ± 4.53** |
| CLAM-SB | 86.50 ± 1.40 | 48.50 ± 4.63 | 48.92 ± 5.94 |
| TransMIL | 81.36 ± 2.94 | 44.38 ± 5.54 | 44.76 ± 5.75 |
| DFTD | 69.86 ± 3.42 | 33.91 ± 5.65 | 28.47 ± 6.08 |
| ACMIL | 83.70 ± 3.37 | 45.68 ± 2.24 | 44.77 ± 3.38 |
| MHIM | 81.23 ± 2.09 | 43.87 ± 5.87 | 44.18 ± 6.55 |
| RRT | 83.67 ± 2.95 | 49.39 ± 6.73 | 50.83 ± 5.53 |
| AttriMIL | 82.04 ± 1.07 | 46.33 ± 2.10 | 46.29 ± 2.98 |
| MAP-MIL | **86.92 ± 1.77** | **50.65 ± 3.08** | 50.21 ± 1.82 |
| CoD-MIL | 79.75 ± 2.09 | 43.39 ± 3.09 | 44.07 ± 3.59 |
| PSM-MIL (w/o Gate) | 84.21 ± 2.72 | 43.26 ± 5.91 | 43.59 ± 6.75 |
| **PSM-MIL (Full)** | 82.79 ± 1.82 | 45.96 ± 6.41 | 47.06 ± 7.44 |

*Note: Slide-level 5-fold mean ± SD for Full PSM-MIL: AUC 73.27 ± 2.62%, BACC 43.53 ± 4.40%, F1m 43.17 ± 5.29%.*

## Draft Response to Reviewer 3 (Comment 4) and Reviewer 6 (Comment 11)

### English
Thank you for this valuable suggestion. To directly evaluate cross-cohort generalization beyond BRACS7 and BRACS3, we conducted a zero-shot external validation on the independent CPTAC-BRCA cohort (115 patients, 382 diagnostic WSIs, four-class PAM50 subtyping) using the five TCGA-BRCA CONCH fold models without retraining or target-domain adaptation (Supplementary Table S1).

At the patient level, Full PSM-MIL achieves a 5-fold mean AUC of 82.79 ± 1.82%, BACC of 45.96 ± 6.41%, and F1m of 47.06 ± 7.44% (slide-level: AUC 73.27 ± 2.62%, BACC 43.53 ± 4.40%, F1m 43.17 ± 5.29%). It outperforms the competing multi-magnification vision-language baseline CoD-MIL across all three metrics (AUC 79.75%, BACC 43.39%, F1m 44.07%), as well as several single-scale baselines including TransMIL, MHIM, MeanMIL, MaxMIL, and DFTD, while retaining higher BACC and F1m than the no-gate ablation (43.26% and 43.59%).

At the same time, Table S1 shows that several single-scale 20× visual baselines, including MAP-MIL (AUC 86.92%, BACC 50.65%, F1m 50.21%), CLAM-SB (86.50%, 48.50%, 48.92%), and ABMIL (85.38%, 50.52%, 50.94%), achieve higher zero-shot external performance than both multi-magnification vision-language models. This gap reflects three concrete factors: (1) a marked shift in acquisition format and tissue density (median 20× patch count drops from 12,354 in TCGA-BRCA SVS slides to 2,391 in CPTAC-BRCA DICOM slides), which alters the balance across 5×, 10×, and 20× branches; (2) although the pathology descriptions encode general histopathological criteria, the text-visual projection, semantic gating, and static fusion weights are calibrated on the source cohort's staining and magnification distribution, making cross-modal alignment more sensitive to unadapted domain shift; and (3) input normalization such as MAP-MIL's per-patch LayerNorm directly mitigates cross-scanner scale shifts.

We have included Table S1 in the Supplementary Material and moderated our generalization claims in the revised manuscript to distinguish multi-task internal evaluation from zero-shot cross-institutional transfer, highlighting input normalization and domain-adaptive semantic alignment as key directions for future work.

### 中文对照
感谢审稿人的宝贵建议。为在同源的 BRACS7 和 BRACS3 之外直接评估跨队列泛化能力，我们在独立的 CPTAC-BRCA 队列（115 位患者，382 张诊断切片，4 类 PAM50 分子分型）上开展了零样本外部验证，直接复用 TCGA-BRCA CONCH 的 5 折模型，未进行重训练或目标域自适应（见补充表 S1）。

在患者级评估中，Full PSM-MIL 的 5 折均值 AUC 为 82.79 ± 1.82%、BACC 为 45.96 ± 6.41%、F1m 为 47.06 ± 7.44%（切片级：AUC 73.27 ± 2.62%、BACC 43.53 ± 4.40%、F1m 43.17 ± 5.29%）。它在三项指标上均优于同类多倍率视觉-语言基线 CoD-MIL（AUC 79.75%、BACC 43.39%、F1m 44.07%），并高于 TransMIL、MHIM、MeanMIL、MaxMIL 和 DFTD 等单尺度基线，同时相比无门控消融版本（BACC 43.26%、F1m 43.59%）仍保持更高的 BACC 和 F1m。

同时，Table S1 也表明，包括 MAP-MIL（AUC 86.92%、BACC 50.65%、F1m 50.21%）、CLAM-SB（86.50%、48.50%、48.92%）和 ABMIL（85.38%、50.52%、50.94%）在内的部分单尺度 20× 视觉基线在零样本外部验证上高于两个多倍率视觉-语言模型。这一差距源于三个具体因素：（1）采集格式与有效组织密度变化显著（20× 中位 patch 数从 TCGA-BRCA 的 12,354 降至 CPTAC-BRCA 的 2,391），改变了 5×、10× 与 20× 分支间的比例；（2）尽管病理文本描述依据通用组织病理学标准构建，但文本-视觉投影、语义门控与静态融合权重均在源域的染色和倍率分布上校准，使跨模态对齐在未做域自适应时对域偏移更敏感；（3）MAP-MIL 等基线的输入端逐 patch LayerNorm 可直接缓解跨扫描仪尺度偏移。

我们已将 Table S1 纳入补充材料，并在修订稿中审慎界定了泛化结论，区分多任务内部评测与零样本跨机构迁移，并将输入归一化与域自适应语义对齐列为后续研究方向。
