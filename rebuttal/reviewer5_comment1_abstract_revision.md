# Reviewer 5, Comment 1 — Abstract revision

> **Status:** Applied on 2026-12-14 to the PDF-aligned TeXstudio copy. The manuscript file is now stored at the repository root as `Manuscript_BSPC(1).tex`.

## Reviewer comment

The abstract does not match Table 1. It states that PSM-MIL consistently improves performance over existing MIL methods and shows robust generalization across feature extraction networks, but with PLIP features on BRCA4 the reported AUC of 74.97 places the method near the bottom of the fourteen compared approaches and 3.33 points below MAP-MIL, on BRACS3 with PLIP the balanced accuracy of 70.15 is below MAP-MIL, and on TCGA-Lung with CONCH the AUC ranks seventh. Section 4.4 and the conclusions already describe these outcomes accurately, so the abstract should be revised to the same scope, for example by stating that gains are concentrated in balanced accuracy and macro F1 on the fine-grained tasks with CONCH features rather than claiming uniform improvement.

## Applied abstract text

> Experimental results on four WSI classification tasks demonstrate that PSM-MIL achieves competitive performance relative to existing MIL methods. Furthermore, PSM-MIL shows its clearest gains in balanced accuracy and macro F1 on fine-grained tasks using CONCH features.

## Wording changes

- Retain the opening: “Experimental results on four WSI classification tasks demonstrate that PSM-MIL”.
- Replace “consistently improves performance over existing MIL methods” with “achieves competitive performance relative to existing MIL methods”.
- Retain “Furthermore, PSM-MIL” as the opening of the second sentence.
- Replace “exhibits strong classification performance and robust generalization ability across various feature extraction networks” with “shows its clearest gains in balanced accuracy and macro F1 on fine-grained tasks using CONCH features”.
- The proposed wording removes the blanket claims of consistent superiority and robust generalization while identifying the settings and metrics where the gains are most evident. No numerical results are added to the abstract.

## Draft response to the reviewer

Thank you for pointing out the inconsistency between the abstract and Table 1. We agree that the original wording overstated the consistency of the performance improvements and the evidence for generalization across feature extraction networks. We have revised the abstract to describe PSM-MIL's performance as competitive and to specify that its clearest gains are observed in balanced accuracy and macro F1 on fine-grained tasks using CONCH features. The revised text reads as follows:

> Experimental results on four WSI classification tasks demonstrate that PSM-MIL achieves competitive performance relative to existing MIL methods. Furthermore, PSM-MIL shows its clearest gains in balanced accuracy and macro F1 on fine-grained tasks using CONCH features.

## 中文记录

审稿人指出摘要中的“始终优于现有 MIL 方法”和“在不同特征提取网络上具有稳健泛化能力”超出了表 1 支持的范围，并建议将摘要的结论限定在使用 CONCH 特征的细粒度任务以及平衡准确率和宏 F1 分数上。

已修改后的摘要中文含义如下：

> 四项 WSI 分类任务的实验结果表明，与现有 MIL 方法相比，PSM-MIL 取得了具有竞争力的表现。此外，使用 CONCH 特征时，PSM-MIL 在细粒度任务上的平衡准确率和宏 F1 分数提升最为明显。

## Change record — 2026-12-14

- Local manuscript source: `C:\Users\Administrator\Documents\Codex\2026-12-12\c-users-administrator-desktop-manuscript-bspc\outputs\PDF_aligned_tex\Manuscript_BSPC(1).tex`
- Repository path: `Manuscript_BSPC(1).tex`
- Manuscript commit: `7950562c47ea49ede9fa75c17c72f8d60ee7c453`
- Before:
  > Experimental results on four WSI classification tasks demonstrate that PSM-MIL consistently improves performance over existing MIL methods. Furthermore, PSM-MIL exhibits strong classification performance and robust generalization ability across various feature extraction networks.
- After:
  > Experimental results on four WSI classification tasks demonstrate that PSM-MIL achieves competitive performance relative to existing MIL methods. Furthermore, PSM-MIL shows its clearest gains in balanced accuracy and macro F1 on fine-grained tasks using CONCH features.
- Provenance note: the repository did not contain a manuscript TeX source before this change. The uploaded file is the local PDF-aligned copy already open in TeXstudio; this task changed only the two abstract sentences above in that local copy. Earlier PDF-alignment edits already present in the copy are included in the added file.
