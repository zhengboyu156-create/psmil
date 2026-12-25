# Reviewer 6, Comment 1: Methodological novelty of PSM-MIL

**Status:** Draft response. The comparative schematic is planned for the revised manuscript; replace “Fig. X” with its final figure number after insertion.

## Reviewer comment (original)

> The methodological novelty of PSM-MIL should be more clearly established in relation to existing multi-instance learning and vision-language-based WSI classification approaches. The proposed framework combines several established components, including semantic similarity-based weighting, feature modulation, attention-based aggregation, and multi-magnification fusion. The authors should more explicitly explain what fundamentally distinguishes the proposed method from existing approaches and which specific methodological contribution represents the primary innovation of this work.

## Chinese translation

应结合现有多示例学习方法和基于视觉语言的 WSI 分类方法，更清楚地阐明 PSM-MIL 的方法创新性。该框架结合了若干已有组件，包括基于语义相似度的加权、特征调制、基于注意力的聚合以及多倍率融合。作者应更明确地解释，所提出的方法与现有方法的根本区别是什么，以及哪项具体的方法学贡献构成了本研究的主要创新。

## Proposed response (English)

Thank you for this comment. In a standard visual-only MIL pipeline, patch-level visual embeddings are aggregated to obtain a slide representation. PSM-MIL introduces magnification-specific pathology semantics into this process. At each magnification, the similarity between the slide-level visual representation and the corresponding pathology text prototypes is used to form a slide-specific semantic intent and gate. The gate modulates patch-level visual features before attention-based MIL aggregation, and the text prototypes are subsequently used for slide classification. This semantic modulation of visual features is the primary methodological contribution of PSM-MIL.

As illustrated in the comparative schematic we will include in the revised manuscript (Fig. X), this interaction differs from representative vision-language MIL methods: ViLa-MIL uses visual context to update textual representations, whereas CoD-MIL uses text–patch matching to guide patch selection. In PSM-MIL, pathology text directly modulates visual features before aggregation. Attention-based aggregation summarizes the modulated patch features, while learnable logit fusion integrates predictions across magnifications. We will use the schematic to make these distinctions clear.

## Chinese translation of the proposed response

感谢审稿人提出这一意见。在常规纯视觉 MIL 流程中，图像块级视觉嵌入被聚合为切片表征。PSM-MIL 则在这一过程中引入倍率特异性的病理语义。在每个倍率下，模型根据切片级视觉表征与对应病理文本原型之间的相似度，形成切片特异性的语义意图和门控。该门控在基于注意力的 MIL 聚合之前调制图像块级视觉特征，之后再利用文本原型进行切片分类。对视觉特征进行这种语义调制，是 PSM-MIL 的主要方法学贡献。

如我们将在修订稿中加入的对比示意图（图 X）所示，这种交互方式与现有代表性视觉语言 MIL 方法不同：ViLa-MIL 利用视觉上下文更新文本表征；CoD-MIL 则利用文本与图像块之间的匹配来引导图像块选择。在 PSM-MIL 中，病理文本直接调制聚合前的视觉特征。注意力聚合用于汇总经过调制的图像块特征，可学习的 logits 融合则用于整合不同倍率的预测结果。我们将通过该示意图清楚展示这些区别。
