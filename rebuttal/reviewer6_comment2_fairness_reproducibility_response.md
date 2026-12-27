# Reviewer 6, Comment 2 — Fairness and Reproducibility of Comparative Experiments

## Original Comment
> 2. The fairness and reproducibility of the comparative experiments require further clarification. It should be specified whether all baseline methods were evaluated using the same feature extractors, data splits, preprocessing procedures, and patch-level features. Furthermore, the authors should clarify whether official implementations were used and how hyperparameters were selected for the competing methods.

## Response (English)
Thank you for this comment. All 15 competing methods and PSM-MIL were evaluated under a unified experimental protocol. Specifically, all methods shared the exact same CLAM-based tissue segmentation and patch extraction pipeline, the same pre-extracted 512-dimensional CONCH or PLIP patch-level feature caches, and the exact same five predefined train, validation, and test splits for each task. Each method was evaluated under its native magnification setting, namely 20× for single-scale baselines, 10× and 20× for CoD-MIL and ViLa-MIL, and 5×, 10×, and 20× for MGPATH and PSM-MIL. All competing baselines were run using their official open-source implementations with their published default architectures and recommended hyperparameters. These protocol details have been clearly documented in Sections 4.1 and 4.3 of the revised manuscript.

## 中文对照
感谢您的意见。全部 15 种对比方法与 PSM-MIL 均在统一的实验协议下进行评估。具体而言，所有方法共享完全相同的基于 CLAM 的组织分割与切块预处理流程、同一套预先提取的 512 维 CONCH 或 PLIP patch 级特征缓存，以及各任务完全一致的五组预定义训练、验证与测试划分。各方法均按其原生倍率设置进行评估，即单尺度基线使用 20×，CoD-MIL 和 ViLa-MIL 使用 10× 与 20×，MGPATH 和 PSM-MIL 使用 5×、10× 与 20×。所有对比基线均采用其官方开源实现，并沿用公开推荐的默认网络结构与超参数。上述实验协议细节已在修订稿的第 4.1 节和第 4.3 节中明确说明。
