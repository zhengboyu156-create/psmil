# 本地 Codex 任务：CPTAC-BRCA 外部验证数据下载（2026-12-21）

## 目标与范围
为 PSM-MIL 的 BRCA4 → CPTAC-BRCA 独立外部验证准备公开数据。此次仅完成标签、数据清单、下载、文件检查与记录；不要启动训练/微调，不要修改论文或已有模型配置。先检查当前 checkout 的 remote 是否为 `zhengboyu156-create/psmil`，保留其他未提交修改。

## 官方来源
- TCIA 原始 SVS 数据：https://www.cancerimagingarchive.net/collection/cptac-brca/ （Data Access 中 Tissue Slide Images 的 Download；官方版本 1 列出 642 张/134 位受试者、约 113.29 GB）。
- 官方 Aspera CLI 实例：https://github.com/kirbyju/TCIA_Notebooks/blob/main/TCIA_Aspera_CLI_Downloads.ipynb
- IBM Aspera CLI：https://github.com/IBM/aspera-cli
- PAM50 标签的优先来源：Krug et al., Cell 2020, Table S1A，https://pmc.ncbi.nlm.nih.gov/articles/PMC8077737/ （从 Supplementary Materials 下载 Table S1；另核对 PDC https://pdc.cancer.gov/ 和原始队列说明）。
- 参考已有四分类研究：https://pmc.ncbi.nlm.nih.gov/articles/PMC11667687/ 。该文报告过 382 张有四类标签的 WSI（LumA 176、LumB 44、HER2 39、Basal-like 123），只是参考；不能假定本次官方版本筛选结果相同。

## 1. 用命令行列出 SVS
推荐 Windows 本机支持的 Ruby/Aspera CLI 或已有 WSL2/Linux。不要为这项任务修改现有训练 Python 环境；先确认 Ruby >= 3.2、可用空间（原始全量约 113 GB，另预留后续切块特征空间），选择独立数据盘目录。
 
在 TCIA 官方落地页复制 Tissue Slide Images 的 **Download** 链接（Faspex 公共包 URI，不是网页首页，也不是本地文件路径）；保存为本地 shell 变量。不将 URI 的 context/token 写进 Git。以下 Bash 示例适用于 WSL/Linux：

```bash
ruby -v
gem install aspera-cli -v 4.28.0
ascli --version
ascli conf ascp install
# 从上述 TCIA 页面复制当日有效的 Download 链接，输入后回车。
read -r -p "CPTAC-BRCA official public Faspex URL: " CPTAC_URL
# 使用用户选择且可用空间足够的绝对目录作为当前工作目录，例如独立数据盘。
# cd /path/to/CPTAC-BRCA
ascli faspex5 packages browse --url="$CPTAC_URL"
ascli --format=csv faspex5 packages browse --query=@json:'{"recursive":true}' --url="$CPTAC_URL" > package_inventory.csv
```

安装步骤来自官方 notebook 的固定版本 4.28.0；若 SDK 安装有变更，先依据本地 `ascli -h` 与 IBM 文档核对命令，不盲试未验证端点。可用浏览器/Aspera Connect 按官方页面下载作为备用，但不能绕过访问控制。原始 SVS 优先；不要把 IDC DICOM 误当 SVS。

## 2. 先核对标签与切片，不全量盲下
下载原始 Table S1A，检查表头及受试者/样本 ID、PAM50 列；保留原始四类（Basal-like/HER2-enriched/Luminal A/Luminal B）。排除 Normal-like、无可靠 PAM50 标签、非目标组织、非肿瘤或非研究所需 H&E 切片。不要把 IHC HER2 阳性或 TNBC 直接替代 PAM50 标签。将真实患者/标本 ID 与 package inventory 及官方 PathDB 元数据（TCIA 页面 Search）匹配；保留一对多关系和来源，根据明确的预设纳入规则使用所有合格切片。只在本地形成 `cptac_brca_manifest.csv`，记录 package_path,slide_id,patient_id,pam50_label,brca4_class_index,include,exclusion_reason,size_bytes,source。按 BRCA4 原代码确认类别索引，不能自行猜顺序；报告 WSI 数和独立患者数，并检查是否与 TCGA 训练患者重复。若文件名不能明确关联标本/患者，暂不纳入并查清官方元数据。

## 3. 自动下载指定路径
先选择每类一个已匹配、来源明确的小批量切片进行预检（如不具备某类先记录）。官方命令允许在 receive 后附加真实包内路径，一个或多个均可；下例 `$SVS_PATH` 必须来自实际 browse 清单，不是示例文件名。

```bash
ascli faspex5 packages receive --url="$CPTAC_URL" "$SVS_PATH"
```

预检通过后，用 Python csv 读取已冻结 manifest，逐个或小批量调用 subprocess.run(["ascli","faspex5","packages","receive","--url="+url,*paths],check=True)，工作目录为独立下载目录；去重路径、留存退出状态与重试记录（避免日志暴露 URI）。根据官方帮助核对已安装版本的续传选项；重复运行时跳过已经通过完整性检查的文件，未完成文件不得标记成功。不要删除未知文件，不要把所有患者数据上传 Git。完成以下验证：
- 实际文件数、字节数与包内记录匹配，记录 SHA-256；没有 HTML 错误页冒充 SVS。
- 使用现有 OpenSlide 环境读取每个文件的 dimensions、level_count、objective power 和 MPP；抽样读取图像区域确认可用。检查 5x/10x/20x 所需物理分辨率能否按论文预处理得到。
- 输出各类别已下载 WSI/患者数、缺失文件以及不纳入原因；检查标签列与图像对应，保留全部合格样本，不按后续性能挑选。
- 若下载失败，报告实际报错、已完成数量、待重试清单与是否需要人工下载；不虚构完成记录。

## 4. 本地留痕与 Git
在本地独立目录保存下载脚本、原标签表、完整清单和日志。Git 仅提交不含可识别患者 ID、切片、特征、权重、签名 URL/token 的下载脚本、聚合类别计数、下载状态（成功/失败/未开始）、数据版本/出处/纳入规则及脱敏审计说明：
`rebuttal/cptac_brca_external_download/README.md` 及相关脚本。提交后推送 `main`，核验远端实际提交和文件。注明这是回应要求独立外部验证的审稿意见；下载成功并不意味着外部验证已得出结果。

## 后续（本次不要启动）
下载和标签审计通过后，复用原 BRCA4/CONCH 的 5x、10x、20x 预处理、原有病理文本和五组验证集选定的 PSM-MIL checkpoint，在独立 CPTAC-BRCA 上直接推理，不训练、不调参；与原有对应基线模型（如 MAP-MIL）用同一外部队列比较。外部队列若多个 WSI 来自同一患者，保留患者级标识用于统计，预先确定报告层级。 
