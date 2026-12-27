# Reviewer 6, Comment 4 — Balanced Interpretation Across Datasets, Encoders, and Metrics

## Original Comment
> 4. The improvements achieved by PSM-MIL are not consistently reflected across all datasets, feature extractors, and evaluation metrics. For example, on BRCA4 with PLIP features, the proposed method improves BACC and F1m but does not outperform MAP-MIL in AUC. Similarly, on TCGA-Lung, several baseline methods already achieve very high performance. The authors should provide a more balanced interpretation of the results and avoid general claims of superiority that are not consistently supported by all evaluation metrics.

## Response (English)
Thank you for this constructive comment. We agree that the gains of PSM-MIL depend on task granularity, feature alignment quality, and evaluation metric, and should not be overstated as uniform superiority. Accordingly, we have revised the Abstract, Section 4.4, and Conclusions to reflect the exact scope of our findings, supported by paired statistical tests across all 15 baselines (Supplementary Tables S1 and S2).

Across all 360 baseline comparisons, PSM-MIL achieves a higher mean in 342 cases (95.0%) and statistically significant gains ($p < 0.05$) in 184 cases (51.1%), with its strongest improvements in BACC and F1m on fine-grained multiclass tasks (BRACS7, BRACS3, and BRCA4) using CONCH features. Where results are mixed or margins are small, the behavior reflects two clear factors. First, on BRCA4 with PLIP features, weaker vision-language alignment for molecular subtype descriptions limits probability-ranking AUC relative to ViLa-MIL and MAP-MIL, even though semantic modulation still improves BACC and F1m. Second, on binary TCGA-Lung, multiple baselines already approach saturation above 98% AUC under CONCH, leaving narrow headroom for AUC while PSM-MIL still improves BACC and F1m.

## 中文对照
感谢您的建设性意见。我们同意 PSM-MIL 的性能提升取决于任务细粒度、跨模态特征对齐质量以及评价指标，不应笼统表述为全面领先。据此，我们已修订摘要、第 4.4 节及结论部分，以准确界定研究结论的适用范围，并结合全部 15 个基线的配对统计检验结果（补充表 S1 和表 S2）加以佐证。

在全部 360 组基线对比中，PSM-MIL 在 342 组（95.0%）上取得更高均值，在 184 组（51.1%）上达到统计显著提升（$p < 0.05$），其最明显的优势集中在 CONCH 特征下的细粒度多分类任务（BRACS7、BRACS3 和 BRCA4）的 BACC 和 F1m 指标。在部分指标提升有限或表现不一的场景下，背后存在两个明确原因：其一，在基于 PLIP 特征的 BRCA4 任务上，分子亚型文本与图像的跨模态对齐相对较弱，限制了概率排序指标 AUC 相对 ViLa-MIL 和 MAP-MIL 的表现，尽管语义调制仍改善了类别均衡指标 BACC 和 F1m；其二，在二分类任务 TCGA-Lung 上，多个基线在 CONCH 特征下已达到 98% 以上的近饱和 AUC，AUC 提升空间有限，但 PSM-MIL 仍进一步提高了 BACC 和 F1m。
