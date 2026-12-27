# Reviewer 3, Comment 2 — ViLa-MIL & MGPATH Comparisons and Benchmark Fairness

## Original Comment
> The experimental comparisons should be strengthened. Closely related vision-language MIL methods, particularly ViLa-MIL and MGPATH, are discussed in the literature review but are not included in the main comparisons. These approaches are directly relevant to the proposed semantic-guided multiscale framework. The authors should also clarify whether the competing methods use equivalent feature representations and magnification information to ensure fair comparisons.

## Response (English)
Thank you for this suggestion. We have added **ViLa-MIL** and **MGPATH** to Table 1 across all four tasks and both encoders (CONCH and PLIP). With CONCH features, PSM-MIL outperforms both methods across all four tasks and all three metrics. With PLIP features, PSM-MIL outperforms MGPATH on all tasks and outperforms ViLa-MIL in BACC and F1m on all tasks, while ViLa-MIL achieves higher AUC on BRACS7 (`84.06%` vs. `81.71%`) and BRCA4 (`79.13%` vs. `74.97%`).

For fair comparison, all 16 methods share the same preprocessed patches, CONCH/PLIP feature caches, and five-fold patient-level splits. Each baseline uses its native magnification protocol (20× for single-scale baselines; 10×/20× for CoD-MIL and ViLa-MIL; 5×/10×/20× for MGPATH and PSM-MIL), and our single-scale ablation in Section 4.5 isolates the gain of semantic modulation from multi-magnification input.

## 中文对照
感谢您的建议。我们已将 **ViLa-MIL** 和 **MGPATH** 补充纳入表 1，完成了全部四项任务与两种编码器（CONCH、PLIP）的对比。在 CONCH 特征下，PSM-MIL 在全部任务和三项指标上均优于这两种方法；在 PLIP 特征下，PSM-MIL 全面优于 MGPATH，并在全部任务的 BACC 和 F1m 上优于 ViLa-MIL，而 ViLa-MIL 在 BRACS7（`84.06%` 对比 `81.71%`）和 BRCA4（`79.13%` 对比 `74.97%`）的 AUC 上更高。

为保证公平对比，全部 16 种方法共享相同的切片预处理、CONCH/PLIP 特征缓存和五折病人级划分。各基线遵循其原生倍率协议（单尺度基线用 20×；CoD-MIL 和 ViLa-MIL 用 10×/20×；MGPATH 和 PSM-MIL 用 5×/10×/20×），且第 4.5 节的单倍率消融已将语义调制的增益与多倍率输入分离开来。
