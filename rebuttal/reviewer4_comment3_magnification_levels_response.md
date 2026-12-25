# Reviewer 4, Comment 3: Justification of the three magnification levels

**Status:** Draft response referencing analyses already reported in the manuscript.

## Reviewer comment (original)

> Justification of the three magnification levels: The authors employ 5×, 10×, and 20× magnifications. However, the manuscript does not sufficiently explain whether these three scales are necessary to achieve the reported improvements. Additional experiments considering individual magnifications and different combinations of magnification levels would help quantify their respective contributions.

## Chinese translation

三种放大倍率设置的依据：作者采用了 5×、10× 和 20× 三种放大倍率，但稿件尚未充分说明这三种尺度是否都是取得所报告性能提升所必需的。建议补充单独使用各倍率以及采用不同倍率组合的实验，以量化各倍率分别带来的贡献。

## Proposed response (English)

Thank you for this comment. The three magnifications were selected to capture complementary pathological features, ranging from overall tissue architecture at 5×, to regional growth patterns at 10×, and cellular and nuclear morphology at 20×. Their contributions are evaluated in two analyses reported in the manuscript. The section “Effect of Pathology Semantic Priors at Different Magnification Levels” compares the 5×, 10×, and 20× branches with and without pathology text guidance. The section “Analysis of Multi-Magnification Fusion Configurations” compares all three two-magnification combinations with the full three-magnification configuration.

Given the fine-grained multiclass setting, BACC and Macro-F1 are particularly informative for assessing recognition across classes. The three-magnification configuration achieves the highest mean scores on both metrics across BRACS7, BRACS3, and BRCA4. Compared with the best two-magnification configuration for each metric, BACC and Macro-F1 increase by 0.41 and 1.71 percentage points on BRACS7, 3.83 and 0.86 points on BRACS3, and 1.71 and 1.53 points on BRCA4, respectively. These results support the complementary contribution of the three magnifications to class-balanced recognition. AUC is also reported as a complementary metric.

## Chinese translation of the proposed response

感谢审稿人提出这一意见。选择这三个倍率，是为了覆盖互补的病理特征：5×观察整体组织结构，10×观察区域性生长模式，20×观察细胞及细胞核形态。稿件通过两项分析评估了各倍率的贡献。“Effect of Pathology Semantic Priors at Different Magnification Levels”小节比较了 5×、10× 和 20× 分支在有无病理文本引导时的表现；“Analysis of Multi-Magnification Fusion Configurations”小节则比较了三种两倍率组合与完整三倍率配置。

鉴于本研究属于细粒度多分类任务，BACC 和 Macro-F1 尤其适合评估模型对各类别的识别表现。三倍率配置在 BRACS7、BRACS3 和 BRCA4 的这两项指标上均取得最高平均值。与各项指标下表现最好的两倍率配置相比，BRACS7 上的 BACC 和 Macro-F1 分别提高了 0.41 和 1.71 个百分点；BRACS3 上分别提高了 3.83 和 0.86 个百分点；BRCA4 上分别提高了 1.71 和 1.53 个百分点。这些结果支持三种倍率对类别均衡识别具有互补贡献。AUC 也作为互补指标一并报告。
