# Reviewer 5 reproducibility response draft

## English

> Thank you for identifying the remaining interpretation and reproducibility issues. We revised the Figure 3 discussion to report the absolute class-wise results. PSM-MIL correctly classified 6/41 FEA slides (14.6%) and 26/70 UDH slides (37.1%). Although these counts exceed MAP-MIL for both classes, the UDH count is below CoD-MIL's 29/70. We now state that these results remain limited and are not evidence of application-ready classification.
>
> We also define the plotted score as the normalized expected ordinal rank, `s_i = (1/6) * sum_{c=1}^7 r_c * p_{ic}`, where `p_{ic}` is the fused Softmax probability for class `c`, and ranks 0–6 follow the order N, PB, UDH, FEA, ADH, DCIS, and IC. We explain that Spearman correlation was used to examine monotonic rank association without assuming equal clinical intervals between classes. As the score is derived from the classifier's own probabilities, this correlation is an internal descriptive consistency check rather than an independent severity endpoint. The score is not an independently annotated or clinically validated severity measure. The reported correlations are descriptive and were not compared using an inferential test.
>
> The Figure 3 confusion matrices pool the five BRACS7 test partitions. These partitions are disjoint and cover the 535 slides once. The five train/validation/test partitions were constructed for this study rather than adopted from an official BRACS split. We provide the split-membership CSVs and a hash manifest. BRACS3 test partitions overlap, so we explicitly distinguish these repeated partitions from mutually exclusive cross-validation folds. We also qualify patient-level split verification because mapped patient identifiers were unavailable for BRACS7.
>
> The public repository provides Algorithm 1, a recovered implementation snapshot, the archived retained pathology descriptions, and the split files. The original GPT conversation-level generation instructions and Figure 3 plotting script were not preserved, so the repository labels the workflow-based reconstruction separately and documents how the available outputs support the score calculation and matrix aggregation. The available historical records also do not establish byte-for-byte correspondence between the recovered source snapshot and every reported training run. These provenance limitations are stated explicitly.

## 中文译文

感谢您指出结果解读和可复现性方面仍需补充的问题。我们修订了图 3 的讨论，报告逐类绝对分类结果。PSM-MIL 正确分类了 41 张 FEA 切片中的 6 张（14.6%），以及 70 张 UDH 切片中的 26 张（37.1%）。虽然这两个类别上的正确数均高于 MAP-MIL，但 UDH 的正确数低于 CoD-MIL 的 29/70。修订稿明确说明这些结果仍然有限，不能作为已达到实际应用水平的证据。

我们将图中的分数定义为归一化期望类别秩，`s_i = (1/6) * sum_{c=1}^7 r_c * p_{ic}`。其中 `p_{ic}` 是融合 Softmax 输出对类别 `c` 的概率，0–6 的类别秩依次对应 N、PB、UDH、FEA、ADH、DCIS 和 IC。我们说明使用 Spearman 相关分析单调秩关联，不假设类别之间具有相等的临床间隔。由于该分数由分类器自身的概率计算得到，相关分析仅是相对于选定类别顺序的内部描述性一致性检查，并非独立的严重程度终点。该分数并非独立标注或经过临床验证的严重程度测量。报告的相关系数是描述性结果，没有进行方法间的推断性检验。

图 3 的混淆矩阵汇总了 BRACS7 五个测试划分的预测结果。这些测试划分互不重叠，合计覆盖 535 张切片各一次。五组训练、验证和测试划分是为本研究构建的，并非直接采用 BRACS 官方划分。我们提供了划分 CSV 文件及其哈希清单。BRACS3 的测试划分存在重叠，因此修订稿将其与互不重叠的交叉验证折明确区分。由于 BRACS7 缺少可映射的患者标识，我们也限定了患者级划分核验的表述。

公开仓库提供算法 1、恢复到的实现代码快照、归档的病理描述文本和数据划分文件。原始 GPT 对话级生成指令和图 3 绘图脚本未被保存，因此仓库将基于工作流程整理的重建版本单独标注，并说明现有输出记录如何支持分数计算和混淆矩阵汇总方式。现有历史记录也无法证明恢复代码与每次已报告训练在字节级完全一致。我们已明确说明这些溯源限制。

## Final verification note

This is a response draft. Before submission, verify that the response, split files, manuscript, and public repository commit are the exact versions intended for resubmission. The original generation prompt, Figure 3 plotting script, and exact historical source-to-run mapping remain unavailable in the local records.
