# Reviewer 4, Comment 1: Methodological novelty relative to vision-language MIL

**Status:** Draft response. The comparative schematic is planned for the revised manuscript; the manuscript and figure have not yet been updated.

## Reviewer comment (original)

> Novelty with respect to existing vision-language MIL approaches: The manuscript should provide a more detailed comparison with recent methods, particularly ViLa-MIL, CoD-MIL, and other pathology vision-language approaches. The authors should clearly identify the methodological differences between PSM-MIL and these methods and explain what constitutes the main technical novelty beyond combining textual guidance with multi-magnification features.

## Chinese translation

相对于现有视觉语言 MIL 方法的创新性：稿件应与近期提出的方法进行更详细的比较，特别是 ViLa-MIL、CoD-MIL 以及其他病理视觉语言方法。作者应明确指出 PSM-MIL 与这些方法之间的方法学差异，并解释除了结合文本引导与多倍率特征之外，该方法的主要技术创新是什么。

## Proposed response (English)

Thank you for this insightful comment. As illustrated in the comparative schematic (Fig. X), the three methods differ in how textual and visual information interact. ViLa-MIL uses visual prototypes and a context-guided text decoder to update textual representations. CoD-MIL uses text–patch matching to obtain region scores and guide top-k spatial patch selection across magnifications. PSM-MIL instead derives a slide-specific semantic intent from the similarity between the slide’s visual representation and pathology text prototypes. This intent is converted into a feature gate that modulates the visual patch features before attention-based aggregation; the resulting slide representation is then classified with the text prototypes. Thus, the central distinction of PSM-MIL is that pathology semantics act directly on the visual feature representation, rather than being used primarily to update text representations or select patches. We will clarify this distinction in the revised manuscript and include the comparative schematic.

## Chinese translation of the proposed response

感谢审稿人提出这一重要意见。如对比示意图（图 X）所示，这三种方法的区别在于文本信息与视觉信息的交互方式。ViLa-MIL 利用视觉原型和上下文引导的文本解码器更新文本表征。CoD-MIL 通过文本与图像块的匹配得到区域分数，并据此在不同倍率间引导 Top-k 空间图像块选择。PSM-MIL 则根据切片视觉表征与病理文本原型之间的相似度，生成切片特异性的语义意图。该语义意图进一步转换为特征门控，在注意力聚合之前调制视觉图像块特征；随后，利用文本原型对聚合得到的切片表征进行分类。因此，PSM-MIL 的核心区别在于病理语义直接作用于视觉特征表征，而不是主要用于更新文本表征或筛选图像块。我们将在修订稿中阐明这一区别，并加入该对比示意图。

## Figure linkage

The response refers to the user's comparative schematic of ViLa-MIL, CoD-MIL, and PSM-MIL. Replace “Fig. X” with the final figure number after the figure is inserted into the revised manuscript.

