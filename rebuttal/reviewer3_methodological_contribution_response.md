# Reviewer 3: Methodological contribution and cross-magnification modeling

**Status:** Draft response. The comparative schematic is intended for the revised manuscript; replace “Fig. X” with its final figure number after insertion.

## Reviewer comment (original)

> My main concern is the methodological contribution. The framework combines established techniques, including semantic representations, feature gating, attention-based MIL, and weighted prediction fusion. While their integration is reasonable, the authors should better distinguish the proposed method from existing approaches. In particular, the magnification branches are processed independently, with their predictions combined through learned weights. The manuscript should clarify how this design advances cross-magnification modeling beyond conventional decision-level fusion.

## Chinese translation

我主要关注的是该研究的方法学贡献。该框架结合了多种已有技术，包括语义表征、特征门控、基于注意力的多示例学习（MIL）以及加权预测融合。尽管这些技术的整合方式是合理的，作者仍应进一步阐明所提方法与现有方法之间的区别。特别是，各倍率分支独立处理，其预测结果再通过可学习权重进行融合。稿件应说明，与传统的决策层融合相比，这种设计如何推进跨倍率建模。

## Proposed response (English)

Thank you for this comment. As illustrated in the comparative schematic (Fig. X), PSM-MIL differs from representative vision-language MIL methods in how textual and visual representations interact. ViLa-MIL uses visual context to update textual representations, whereas CoD-MIL uses text–patch matching to guide patch selection. PSM-MIL uses the similarity between slide-level visual features and pathology text prototypes to derive a slide-specific semantic intent and gate. The gate modulates patch-level visual features before MIL aggregation, and the text prototypes are also used for slide classification. This semantic modulation of visual features is the primary methodological contribution of PSM-MIL.

The multi-magnification procedure is described in the manuscript sections “Pathology Semantic Guided Classification at Each Magnification Level” and “Learnable Multi-Magnification Logit Fusion.” Each branch uses pathology descriptions matched to its magnification to modulate its visual features before producing branch-level logits, which are then combined using learnable weights. Thus, cross-magnification integration takes place at the decision level. The distinction is that the branch predictions entering this fusion are based on visual features conditioned on magnification-specific pathology semantics. PSM-MIL therefore combines scale-specific semantic modulation with learnable decision-level fusion.

## Chinese translation of the proposed response

感谢审稿人提出这一意见。如对比示意图（图 X）所示，PSM-MIL 与现有代表性视觉语言 MIL 方法的区别在于文本表征与视觉表征之间的交互方式。ViLa-MIL 利用视觉上下文更新文本表征；CoD-MIL 则利用文本与图像块之间的匹配来引导图像块选择。PSM-MIL 根据切片级视觉特征与病理文本原型之间的相似度，生成切片特异性的语义意图和门控。该门控在 MIL 聚合之前调制图像块级视觉特征，病理文本原型也用于切片分类。对视觉特征进行这种语义调制，是 PSM-MIL 的主要方法学贡献。

稿件中的 “Pathology Semantic Guided Classification at Each Magnification Level” 和 “Learnable Multi-Magnification Logit Fusion” 两节介绍了多倍率处理流程。每个分支使用与其倍率相匹配的病理描述调制视觉特征，再生成分支级 logits，随后通过可学习权重进行融合。因此，跨倍率信息是在决策层面整合的。其区别在于，进入融合的分支预测基于已经结合倍率特异性病理语义进行条件化的视觉特征。因此，PSM-MIL 将倍率特异性的语义调制与可学习的决策层融合相结合。
