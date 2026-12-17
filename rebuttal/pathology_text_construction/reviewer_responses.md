# Draft responses on pathology text

These drafts use the workflow reported by the authors. Check the review records before submission. Replace bracketed notes with verified details and update the manuscript and supplementary file labels.

## R6, Comment 5 — construction and validation

> Thank you for requesting more detail about the construction and validation of the pathology descriptions. We provided GPT with batches of histopathology images for the corresponding categories and magnifications. GPT was asked to summarize visible morphological features and search online for relevant pathology literature and resources to support candidate description generation. The descriptions emphasized tissue architecture at 5×, regional growth patterns and tissue organization at 10×, and cellular and nuclear morphology at 20×.
>
> Three pathologists reviewed the candidates for consistency with category definitions, morphological accuracy, relevance to the magnification and clarity in distinguishing morphologically similar categories. Inaccurate or ambiguous descriptions were revised, and three descriptions were retained for each category and magnification.
>
> [Add the verified review arrangement, including whether reviews were independent and how disagreements were resolved.]
>
> For each dataset, CONCH and PLIP used the same pathology descriptions. The respective text encoders produced embeddings that were averaged and normalized to form the semantic prototypes. The archived descriptions are provided in `actual_run_prompts/`.

## R4, Comment 2 — prompts, review criteria and agreement

> Thank you for highlighting the need to document the expert review. We used image batches and online pathology searches to generate candidate descriptions with GPT. Three pathologists assessed category consistency, morphological accuracy, magnification relevance and clarity for distinguishing similar categories. Inaccurate or ambiguous descriptions were revised, and three were retained for each category and magnification. The complete archived descriptions and the reported generation workflow are provided in this supplementary directory.
>
> [State whether review was independent, how disagreements were resolved and the degree of agreement. If agreement was not measured, state this accurately and acknowledge the limitation.]

## R5, final reproducibility comment — text portion

> Thank you for requesting the pathology descriptions and generation prompts. We provide the archived descriptions for each category and magnification, with three descriptions per combination. We also document the image-based generation workflow, online search and expert review criteria. The manuscript templates and a clearly labeled reconstruction of the generation instruction are included. [Provide the original GPT instructions if available.] The code, split definitions and Figure 3 pooling procedure are addressed separately.

## R3, generalization comment — text portion

> Thank you for requesting the complete magnification-specific descriptions and further explanation of their construction and validation. We provide the archived descriptions and document the image-based generation and expert review workflow. The same descriptions were used with CONCH and PLIP within each dataset. The text materials do not provide independent external validation, which is addressed separately.

## Scope

R6 Comment 6 concerns sensitivity to wording. Identical CONCH and PLIP descriptions do not test wording sensitivity. No additional sensitivity result is asserted here.

## 中文对照

感谢审稿人要求进一步说明病理描述的构建和审核。我们将对应类别与倍率的病理组织学图像分批提供给 GPT，要求其总结可见形态特征，并联网检索相关病理文献和资料以辅助生成候选描述。5× 侧重整体组织结构，10× 侧重局部生长模式和组织排列，20× 侧重细胞及细胞核形态。

三位病理医师从类别定义一致性、形态学准确性、倍率适宜性和相似类别的描述区分度等方面审核候选描述，修订不准确或有歧义的内容。每个类别与倍率组合最终保留三条描述。

每个数据集的 CONCH 和 PLIP 使用相同的病理描述。两种模型分别用各自的文本编码器生成嵌入，再将嵌入平均并归一化，构建语义原型。

提交前需根据真实记录补充 R4 与 R6 所问的独立审核情况、意见分歧处理方式及一致程度。若没有一致性量化记录，应如实说明。重建的生成指令不能表述为原始逐字输入。
