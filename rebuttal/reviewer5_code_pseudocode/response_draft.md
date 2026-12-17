# Reviewer 5 implementation-code response draft

## English

> Thank you for requesting implementation details. We have added Algorithm 1 to the revised manuscript to summarize semantic-guided feature modulation, attention-based slide aggregation, magnification-level logit fusion, and the training objective. A recovered PSM-MIL implementation snapshot is publicly available in the repository, together with the archived pathology-description records and the study's split-membership files. The historical records do not establish byte-for-byte correspondence between the recovered source snapshot and every reported training run. We have therefore described the available implementation and its provenance explicitly rather than claiming exact run-level identity.

## 中文译文

感谢您要求补充实现细节。我们已在修订稿中加入算法 1，概述语义引导的特征调制、注意力切片聚合、多倍率 logits 融合及训练目标。仓库公开了目前恢复到的 PSM-MIL 实现快照、归档的病理描述记录以及本研究使用的数据划分文件。现有历史记录无法证明该恢复代码与每一次已报告训练在字节级别完全一致，因此我们如实说明了可用实现及其溯源，不将其表述为已逐次验证的历史运行代码。

## Scope note

This draft addresses the implementation-code portion of the comment. The [reproducibility response](../reviewer5_final_reproducibility/response_draft.md) also addresses the category-wise results, score definition, Figure 3 aggregation, split construction, and prompt-record limitations. The original GPT conversation-level generation instructions were not recovered. The archived JSON files contain retained description texts, and the repository labels the workflow-based reconstruction separately.
