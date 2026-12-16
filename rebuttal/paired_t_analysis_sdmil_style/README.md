# PSM-MIL 配对 t 检验

## 数据与范围
- Table 1：24 项，4 个任务 × 2 个编码器 × 3 个指标。每项使用原始 5 个配对划分，与此前审计中按该指标均值选出的最强基线比较。
- Table 2：45 项，沿用此前消融对比的配对定义。
- 输入来自 psmil 仓库 main 的 rebuttal/reviewer5_comment2_analysis/table1_fold_differences.csv 和 table2_fold_differences.csv。
- Table 1 源 Git blob SHA 35a90152540dae2f7bf2990e517f25819dd327f9
- Table 2 源 Git blob SHA 67c85d0ed4dd4743c1210b73119fb2ccb20a8637

## 计算
运行 python paired_t_analysis.py（需要 scipy）。差值单位为百分点。输出包含 t、自由度、双侧原始 p、按 Table 1 和 Table 2 分别做的 Holm 校正 p、均值差及未校正的 95% t 置信区间。另列单侧 PSM/左侧优于对照的原始 p 供探索，未预先设定方向时不应将其作为主要显著性结论。

## 解释
这是对已保存五个划分的探索性计算。配对 t 检验要求差值独立，小样本时还依赖差值近似正态。BRACS3 测试病例跨划分重复，其他任务也可能因训练集重叠产生相关性。Table 1 基线按已观察到的均值选择，存在事后选择问题。Holm 校正按两个表分别进行，无法消除划分相关或事后选择的影响。SD-MIL 原文未明确配对数或单双侧，故本分析以双侧为主，并提供单侧数值供核对。未将额外训练种子作为独立测试样本。
