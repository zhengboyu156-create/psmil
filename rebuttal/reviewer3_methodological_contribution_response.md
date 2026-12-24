# Reviewer 3: Methodological contribution and cross-magnification modeling

**Status:** Draft response. The corresponding manuscript edits and final figure numbering are pending.

## Reviewer comment (original)

> My main concern is the methodological contribution. The framework combines established techniques, including semantic representations, feature gating, attention-based MIL, and weighted prediction fusion. While their integration is reasonable, the authors should better distinguish the proposed method from existing approaches. In particular, the magnification branches are processed independently, with their predictions combined through learned weights. The manuscript should clarify how this design advances cross-magnification modeling beyond conventional decision-level fusion.

## Chinese translation

我主要关注的是该研究的方法学贡献。该框架结合了多种已有技术，包括语义表征、特征门控、基于注意力的多示例学习（MIL）以及加权预测融合。尽管这些技术的整合方式是合理的，作者仍应进一步阐明所提方法与现有方法之间的区别。特别是，各倍率分支独立处理，其预测结果再通过可学习权重进行融合。稿件应说明，与传统的决策层融合相比，这种设计如何推进跨倍率建模。

## Proposed response (English)

Thank you for this comment. As shown in the comparative schematic (Fig. X), PSM-MIL differs from representative existing vision-language MIL methods in how textual and visual representations interact. ViLa-MIL uses visual context to update textual representations, whereas CoD-MIL uses text–patch matching to obtain region scores and guide patch selection. In PSM-MIL, visual–text similarity is used to derive a slide-specific semantic intent and feature gate. The gate modulates patch-level visual features before attention-based MIL aggregation, and the resulting slide representation is classified using text prototypes. This direct, magnification-specific modulation of visual features is the primary methodological contribution of PSM-MIL.

With respect to multi-magnification modeling, each branch processes its visual features independently and uses pathology descriptions specific to that magnification to modulate those features before producing branch-level logits. Learnable weights then combine the logits. Thus, cross-magnification information is integrated at the decision level. The distinguishing element is that, before fusion, each branch's visual evidence has been conditioned on the pathology semantics corresponding to its magnification. We will clarify that PSM-MIL combines magnification-specific semantic modulation with learnable decision-level fusion, and will describe the scope of its cross-magnification modeling accordingly.

## Chinese translation of the proposed response

感谢审稿人提出这一意见。如对比示意图（图 X）所示，PSM-MIL 与现有代表性视觉语言 MIL 方法的区别在于文本表征与视觉表征之间的交互方式。ViLa-MIL 利用视觉上下文更新文本表征；CoD-MIL 则通过文本与图像块的匹配获得区域分数，并据此引导图像块选择。在 PSM-MIL 中，视觉与文本之间的相似度用于生成切片特异性的语义意图和特征门控。该门控在基于注意力的 MIL 聚合之前调制图像块级视觉特征，随后利用文本原型对聚合得到的切片表征进行分类。这种倍率特异性的视觉特征直接调制，是 PSM-MIL 的主要方法学贡献。

关于多倍率建模，各分支独立处理其视觉特征，并使用与对应倍率相匹配的病理描述调制这些特征，再生成分支级 logits。随后，通过可学习权重融合各分支的 logits。因此，跨倍率信息是在决策层面整合的。其特点在于，融合之前，各分支的视觉证据已经结合了对应倍率的病理语义。我们将在修订稿中说明，PSM-MIL 将倍率特异性的语义调制与可学习的决策层融合相结合，并据此准确界定其跨倍率建模的范围。

## Figure linkage

The response refers to the comparative schematic of ViLa-MIL, CoD-MIL, and PSM-MIL. Replace “Fig. X” with the final figure number after insertion into the revised manuscript.
