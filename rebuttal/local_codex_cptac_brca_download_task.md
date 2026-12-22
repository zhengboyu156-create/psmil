# 本地 Codex 任务：CPTAC-BRCA 外部验证数据下载（2026-12-21）

## 2026-12-22 补充：官方高速下载途径与实际操作（当前优先）

用户要求按官方推荐的下载方式直接由本地 Codex 实施，目标目录仍为 E:\cptac。沿用下面的限时测速和已完成清单，勿重复抓取标签。**先实测 AWS、Google Cloud 和 Aspera；有可用渠道后用最快的候选渠道完成一张完整合格 WSI 的下载和读图预检，再反馈用户选择后续批量下载方式。** 不需要继续搜索未经证实的网盘链接。

### A. 优先执行 IDC 官方 s5cmd 云存储方案

官方 CPTAC-BRCA 页面：https://portal.imaging.datacommons.cancer.gov/collections/cptac_brca/
官方下载文档：https://learn.canceridc.dev/data/downloading-data/downloading-data-with-s5cmd
IDC 同时提供 AWS S3 与 Google Cloud Storage 的公开 DICOM WSI。两者无需账号/数据出站流量费；不要开通付费云主机或 BigQuery 付费项目。IDC 集合页的完整下载提示超过 1 TB，禁止使用整库 idc download cptac_brca 命令。

1. 复用已有 idc-index 索引、PathDB→IDC 一对一玻片匹配结果，选择同一合格 series 的同一个实际 VOLUME DICOM 实例测速。通过 IDC Portal cohort manifest（https://learn.canceridc.dev/portal/cohort-manifests）、公开元数据或现有索引取得两源真实对象地址及大小。若已有索引仅提供 AWS 地址，用官方 GCS 清单/官方 API 取得 GCS 对应地址，不凭名字猜桶或对象。保证两源对应同一 SOP InstanceUID；无法核实时记录，勿假装同一对象。
2. 用下节的 90 秒有界 HTTP Range 测速分别测试对应云端对象（如官方可验证的 HTTPS 地址）；之后完整文件/series 预检或正式批量下载使用 s5cmd。安装在独立工具环境，不更改论文训练环境。执行之前核对版本与帮助。

PowerShell：
```powershell
Set-Location E:\cptac
Get-PSDrive E
New-Item -ItemType Directory -Force E:\cptac\speedtest\aws,E:\cptac\speedtest\gcs,E:\cptac\idc_preflight | Out-Null
# 首选已有 s5cmd。没有时：在独立 Python 环境执行
python -m pip install --upgrade s5cmd
s5cmd version
s5cmd --help
# 以下 $AwsObject 和 $GcsObject 必须由同一真实对象的官方清单取得（s3://... 形式）。
# 仅在完成限时测速且有足够磁盘空间后，用单文件验证；由本地脚本限制进程时间并记录退出码。
s5cmd --no-sign-request --endpoint-url=https://s3.amazonaws.com cp "$AwsObject" 'E:\cptac\speedtest\aws\'
s5cmd --no-sign-request --endpoint-url=https://storage.googleapis.com cp "$GcsObject" 'E:\cptac\speedtest\gcs\'
```

上面 GCS 命令使用官方文档中的 GCS S3 兼容接口；若 GCS 清单使用 gs://，按 IDC 文档/导出工具生成 s5cmd 兼容地址，确认实际桶和对象路径，不猜造。若只能取得 idc-index series 下载入口，则按照已安装版本文档使用对应 source_bucket_location 选项。单文件测速优先用较小的范围请求，不将完整下载的不同大小当作相同测试。

完整 series 预检：先从选定的最快可用渠道导出**仅该 series**的逐对象 manifest，在本地 manifest 内用 cp 命令指定 E:\cptac\idc_preflight 下同一个独立 series 子目录，确保同一 WSI 全部金字塔文件齐全。保留对象大小清单，运行：
```powershell
# 仅选择实测更快的那个渠道；manifest 是已校验的 s5cmd 命令清单，不是普通 CSV
s5cmd --no-sign-request --endpoint-url=https://s3.amazonaws.com run 'E:\cptac\aws_one_series_manifest.txt'
# 或
s5cmd --no-sign-request --endpoint-url=https://storage.googleapis.com run 'E:\cptac\gcs_one_series_manifest.txt'
```

检查每个文件的完整长度、DICOM UID 和级别，按下文做 OpenSlide/5x、10x、20x 兼容性预检。不要把 .dcm 改名为 .svs。若选择 SVS，则使用已验证的原始 SVS 读图流程。

### B. TCIA 原始 SVS：Aspera Connect 官方诊断

官方数据页：https://www.cancerimagingarchive.net/collection/cptac-brca/ （Tissue Slide Images 的 Download）。
IBM 诊断入口：https://test-connect.asperasoft.com/
IBM Windows 连通性文档：https://www.ibm.com/docs/en/aspera-on-cloud?topic=troubleshooting-windows-os-connectivity-issues

上次 TLS EOF 仅说明连接失败，尚不能判定是防火墙、代理还是服务端。先使用已安装的 CLI 进行一次有界 TLS/Faspex browse 检查；如果可用则用官网实际包内路径下载单张 SVS。若 CLI 因 TLS 问题失败而官方浏览器连接可用，可尝试官方 Aspera Connect 插件并将下载目录设置到 E:\cptac\svs。按 IBM 诊断说明核查 TCP/UDP 33001（默认端口，服务器可能另配）；不得自动修改代理、系统防火墙、DNS、hosts 或关闭证书验证。需要人工连接诊断时反馈用户。90 秒无正文记失败，不盲目重试。

### C. 结果与留痕

历史 TCIA 页面曾提及 Box 分批下载（15 GB 限额），但目前未核实有效链接；不把历史 Box、百度网盘或第三方未验证分享作为可用渠道。PathDB 保留为备用，不重复尝试已记录长时间低速的同一任务，除非网络条件变化。报告每个渠道的实际 MiB/s、耗时、格式、失败原因、完整 WSI 数、预计目标数据量与耗时，**不要用连接成功代替下载成功**。等测速及完整 WSI 预检完成后提交脱敏记录到 psmil/main（transport_benchmark.md），注明选择建议并核验远端。保留数据本地，不上传 WSI、患者级 ID、下载 URL/token、权重。当前不启动论文训练或全量推理。

---

## 2026-12-22 优先任务：只测速，暂缓全量下载（用户最新要求）

当前只比较本机实际下载速度，不启动批量下载/特征提取/推理。使用同一台 Windows 电脑、同一网络、E:\cptac\speedtest 独立目录。现有的完整 654 条 PathDB 元数据、382 张候选和已有 .part 保留，不重复匹配或下载。选择一个已有 PAM50 标签并在 PathDB 和 IDC 中确认同一玻片的样本；若无法确认同一张，记录差异，只比较传输通道速度。不要把云端测试当成用户电脑的速度。

测试串行进行，单路单连接，先 2 次，每次 90 秒（达到 16 MiB 数据即结束亦可）。各次使用新的临时文件，避免缓存或旧文件影响统计。记录开始时间、首次收到正文耗时、实际成功接收的字节数、实际耗时、平均 MiB/s、返回状态、是否超时；失败也记录，不能只报告成功次数。测速非完整切片验证，不将测试文件命名为正式 .svs/.dcm。

1. PathDB HTTPS（SVS）：用已有 manifest 中真实官方 URL 测试范围请求。PowerShell 示例：
```powershell
New-Item -ItemType Directory -Force E:\cptac\speedtest | Out-Null
# $Url 是已验证的本地 manifest 中的同一张 SVS 下载 URL
curl.exe --location --fail --connect-timeout 15 --max-time 90 --range 0-16777215 --output 'E:\cptac\speedtest\pathdb_run1.part' --write-out 'http=%{http_code} bytes=%{size_download} elapsed=%{time_total} first_byte=%{time_starttransfer} Bps=%{speed_download}\n' "$Url"
```
核对响应为 206，Content-Range 起始为 0，计算实际检测字节；若服务器忽略 Range，停止该样本且不按完整文件处理。第二次使用不同的测速文件名。已有结果（90 秒仅 32168 字节）作为历史参考，不代替新结果。

2. IDC AWS 与 IDC GCS（DICOM）：从官方 idc-index 元数据/清单获得同一 series 的真实数据对象定位与大小。优先选择含 VOLUME 的同一大型 DICOM 实例，在两官方存储源对相同字节范围 0-16777215 各做上述相同时长的 Range GET（只用官方工具索引给出的 URL/下载命令，不猜地址）。若只能通过 IDC 下载整张 series，使用同一实际 UID、官方 idc/index API（source_bucket_location='aws' 或 'gcs'，先查已安装版本帮助），限定单路 90 秒，记录新增实际文件字节与时间；超时只安全停止当前测速进程/其子进程、保留临时文件、不要停其他进程。如果一张 series 能在 90 秒内完整下载，记录总大小、用时及完整性；注明这是一张 series 整体传输与其他范围测试的不同口径。不要下载整个 IDC collection。

3. TCIA Aspera：已报告 TLS EOF，先在同网络下做一次限时连接与 package browse；若能正常 browse，再按实际包内同一 SVS 做单文件限时传输 90 秒，使用新目录并按新增有效字节测速度。若 TLS 仍失败直接记连接失败（无正文、速度 0），不要无休止重试。禁止关 TLS 验证、改 hosts/防火墙、替换代理配置。

4. 结果汇总：在 rebuttal/cptac_brca_external_download/transport_benchmark.md 写明每路两次实际耗时、正文/有效传输字节、MiB/s、成功或失败、来源格式、测试时间和限制，以及中位速度；不上传 URL、患者 ID 或图像。若存在速度足够且稳定的通道，报告最快可用方式与按已核实文件总字节计算的粗略预计时间，说明不代表全量保证；如 IDC 更快仍须做后续一张完整 DICOM 读图/多倍率预检。没有通过验证的方式不要标为最快可用。提交并推送 main，先反馈测速结果，等用户选择后再批量下载。本节优先于下面所有“预检后自动批量下载”的旧指令。

---

## 最新接续任务：PathDB 已有完整索引，优先验证 IDC 整张 WSI 下载

本地报告已经取得 654 条唯一 PathDB 记录，完成 7 个数据页和空终止页；382 张四分类候选、115 位受试者（Basal 123/HER2 39/LumA 176/LumB 44）与已发表研究一致。保留 E:\cptac 的标签、索引、日志和 .part；不要重复抓取已完成清单。原始 Table S1A、正式纳入条件和 654/653/642 计数差异仍需核对。原 SVS 单文件 253687139 B；90 秒约 32168 B 的 range 测试（约 357 B/s）不能用于预计全量正常下载。该速度若持续，单文件约 8.2 天，所以不要仅增加超时或盲目开启高并发。尚无完整 SVS；未启动正式推理。

### 1. 直接用已有元数据做官方 IDC 下载预检

原始 SVS 不是模型的数学输入，模型读取的是 WSI 解码得到的多倍率 RGB patches。OpenSlide 官方 DICOM 后端支持 DICOM Slide Microscopy（https://openslide.org/formats/dicom/），包括多文件同 SeriesInstanceUID 组成的金字塔、MPP 和 objective-power 元数据。允许在独立目录 E:\cptac\idc_preflight 中下载一张已匹配的 IDC DICOM WSI，并验证读取，不必把 DICOM 改名为 SVS，不进行损失性重编码。不要改动原训练环境；若需要 OpenSlide 4.x／openslide-bin，使用隔离环境，记录版本。若现有下载预检仍有未结束进程，先确认状态，不要并发重复任务。

使用已有 idc-index 安装和已下载的索引缓存（不要重复安装或全量下载集合）。官方 index 的 sm_index 每个 SeriesInstanceUID 一行，包含 ContainerIdentifier 等玻片元数据；使用下列 Python 示例确认字段实际存在，并在本地导出索引，禁止上传逐例 ID：
```python
from idc_index import IDCClient
c = IDCClient()
c.fetch_index('sm_index')
q = '''SELECT i.PatientID, i.StudyInstanceUID, i.SeriesInstanceUID,
             i.series_size_MB, i.SeriesDescription, s.ContainerIdentifier
      FROM index i JOIN sm_index s ON i.SeriesInstanceUID=s.SeriesInstanceUID
      WHERE i.collection_id='cptac_brca' AND i.Modality='SM' '''
df = c.sql_query(q)
df.to_csv(r'E:\cptac\idc_inventory_local.csv', index=False)
```
索引 schema/CLI 参考：https://idc-index.readthedocs.io/en/latest/indices_reference.html 和 https://idc-index.readthedocs.io/en/stable/cli_tools.html 。IDC 转换代码 https://github.com/ImagingDataCommons/idc-wsi-conversion/blob/main/cptacsvstodcm.sh 记录原始 slide_id → ContainerIdentifier，case_id → PatientID，specimen_id → SpecimenIdentifier 的对应关系，并含组织类型字段。按官方映射和实际元数据匹配 _同一张玻片_，不能仅按患者匹配来替换多张不同切片。记录一对一/歧义/未匹配数量、患者/WSI 四类计数；核实肿瘤 H&E 条件，不能把同患者的正常组织或 IHC 切片按 PAM50 归为肿瘤亚型。对候选进行一致、预定义的纳入规则筛选，不用后续模型表现来选择。先选一张确认同一玻片的完整 series（优先文件量较小但满足完整金字塔，尽量与 SVS 已索引的目标切片匹配）。

Windows PowerShell（实际 Series UID 由已核验的本地匹配表取得，不使用示例 UID）：
```powershell
Set-Location E:\cptac
$SeriesUid = '<实际核验后的 SeriesInstanceUID>'
idc download $SeriesUid --download-dir 'E:\cptac\idc_preflight'
```
执行前检查 `idc download --help`，确认本地版本的选项。记录开始/结束时间、预计/实际字节、退出状态。如果 AWS 通道连接失败，使用官方 idc-index API 文档中当前版本支持的 source_bucket_location='gcs' 选项试同一 series 的 GCS 源；只使用官方索引地址，不更改 TLS 校验或系统安全配置。避免把 198 位 IDC 受试者的全量数据下载下来。

### 2. 验证 DICOM 可以复用原有 WSI pipeline

下载成功后，保持同一 series 的全部 DICOM 文件在同一个目录；用 pydicom 检查 SeriesInstanceUID、SOP InstanceUID、ImageType 的 VOLUME、ContainerIdentifier、SpecimenIdentifier / tissue/stain、分辨率属性、拼接和文件完整性；与官方索引的实例数核对。使用 OpenSlide 4.x 实际打开一个 VOLUME .dcm，OpenSlide 会检索同目录的同 series 文件并构建金字塔。只用此 series，不混合不同切片。读取 level_dimensions / level_downsamples / openslide.mpp-x / openslide.mpp-y / openslide.objective-power，抽样读取覆盖实质组织的视野，并与 PathDB 对应玻片尺寸与物理分辨率的元数据比较。若原 BRCA4 切块代码过滤 .svs 或依赖 Aperio 属性，则建立单独外部验证 adapter，不修改训练 baseline，按实际 MPP 和原有预处理规格提取 5x/10x/20x RGB patches；验证各倍率 patch shape、组织遮罩、物理视野、坐标转换和 CONCH 输入尺寸/归一化与原方案一致。无需重训练，不要启动全量特征提取或推理。原 SVS 未完整下载，所以不能声称已做逐像素 SVS/DICOM 一致性对照；明确这是官方转换版本的外部验证输入。

### 3. 放行条件与交付

只有实际下载完整 series 且能用原配置的 WSI 读取和 3 个倍率预处理进行小规模测试后，才可按已冻结、已审计的一对一匹配清单批量下载匹配的 IDC series 至 E:\cptac\dicom。若格式预检失败，保留文件并报告原因，请用户决定是否改用可正常访问 TCIA 原始 SVS 的网络/机器。继续核对原始 PAM50 标签及纳入规则；报告实际匹配计数，不强求 382，也不要将不同访问版本的文件合并成假定相同的 cohort。路径、患者映射、URL和实际 DICOM 数据仅留本地；提交及推送至 psmil/main 的是脚本、版本、脱敏计数、完整性/读图/多倍率预检日志、下载速度和事实限制。更新 rebuttal/cptac_brca_external_download/README.md。若成功下载一张也必须如实区分一张预检和全量下载。

补充：原 PathDB downloader 使用 1 MiB iter_content chunk，慢链路中可能因没有收足一块导致本次未写入缓冲的数据丢失，可在原 SVS 备用通道中用 64 KiB 或更小数据块配合有界读超时，记录实际进度并校验 Range；这只改善续传进度，不是带宽问题的根治方案。验证后才允许批量下载。继续使用原 BRCA4/CONCH 训练权重及源文本，禁止基于外部测试标签调参。

---

## 2026-12-22 最新执行要求：固定 E:\cptac，优先改走 PathDB HTTPS

**此更新优先于下面的旧版 Aspera 下载安排。** 用户指定所有下载均保存到 `E:\cptac`。保留已经存在的工具、标签表、日志和可用索引，不要从头重复下载或删除已有文件。建议子目录：`E:\cptac\metadata`、`E:\cptac\svs`、`E:\cptac\logs`。不得把数据写到 C 盘或上传 Git。先检查 E 盘可用空间。

已收到本地报告：Aspera CLI 4.29.1 已准备；cBioPortal 原表 122 个样本，其中 117 个目标 PAM50 亚型、5 个 Normal-like；仅一页 25 条中的 13 项已匹配；Aspera TLS EOF，未开始 SVS 下载。上述为本地报告，不是下载成功证明。继续任务，不重复安装 Aspera、不重复已完成的标签下载。

### A. 诊断并切换下载通道
198.18.0.21 属于 IANA 的 198.18.0.0/15 测试专用地址范围，不是全球可路由的公网地址。这提示本地 DNS/代理可能参与解析，但不能仅凭此确认原因。先在 PowerShell 有限次测试：

```powershell
Set-Location E:\cptac
Get-PSDrive E
Resolve-DnsName faspex.cancerimagingarchive.net
Resolve-DnsName pathdb.cancerimagingarchive.net
curl.exe --head --connect-timeout 15 --max-time 40 "https://faspex.cancerimagingarchive.net/"
curl.exe --head --connect-timeout 15 --max-time 40 "https://pathdb.cancerimagingarchive.net/"
```

无需改变系统 TLS 设置、关闭证书校验、改 hosts 或关闭防火墙。使用现有获准网络设置，若必须调整代理或更换网络则让用户决定。不要持续死循环重试失败的 Faspex 通道。

### B. 使用官方 PathDB API 完整列出 SVS

TCIA 的官方 notebook 提供无法使用 Aspera 时通过 PathDB 下载原始病理图像的替代方法：https://github.com/kirbyju/TCIA_Notebooks/blob/main/TCIA_PathDB_Queries.ipynb
已核实 Python 实现：https://github.com/kirbyju/tcia_utils/blob/master/src/tcia_utils/pathdb.py （若默认分支有变化，打开仓库当前源文件）；其中 getCollections / getImages / downloadImages 的定义可用于核对实际已安装版本。

先在独立 Python 环境进行一次有界 API 探测，**不必依赖 Aspera**：
- 官方 collection list: `GET https://pathdb.cancerimagingarchive.net/collections?_format=json`，从 name/value 精确匹配 CPTAC-BRCA，获取 tid/value（collectionId）。
- 官方分页: `GET https://pathdb.cancerimagingarchive.net/listofimages/<实际collectionId>?_format=json&page=0`；page 逐一递增，直到返回 HTTP 200 的有效空 JSON 数组。不要猜 ID，不要把非 JSON、截断 HTML、超时或 HTTP 错误作为空页。每页保存原始 JSON，重试失败页（连接/读取分别 20/120 秒，指数退避至多 3 次）。缓存仅使用可完整解析且属于同一 collection 的成功页；发现重复页、重复 slideId 或字段异常，记录并停止核查。全部完成后原子生成 pathdb_inventory.csv，再报告切片数、患者数，比较 TCIA 官方版本计数，解释差异。
- 从返回记录实际字段取 subjectId = clinicaltrialsubjectid[0].value、imageId = imageid[0].value、slideId = nid[0].value、collectionId = field_collection[0].target_id、imageUrl = field_wsiimage[0].url；仅保留已验证的官方下载 URL。记录 physical pixel size 等可用信息。
- 可参考官方简写 `from tcia_utils import pathdb; pathdb.getImages(query="CPTAC-BRCA", format="df")`。但其实现可能在请求错误后返回部分列表，且不带显式超时，因此本次优先自行按上述已核实端点逐页读取、记录终止空页，不把部分结果误作完整清单。不要重新查询已校验的分页文件。

### C. 匹配已下载 PAM50 标签并实际下载

将完整 PathDB 索引与已有 cBioPortal CPTAC-BRCA 样本表/原始 Table S1A 按官方编号精确匹配，不能直接把截断的一页当作全部。核查肿瘤组织及 H&E、FFPE 等与原 BRCA4 预处理一致的纳入条件，保存完整匹配/排除原因和四类数量。117 是候选样本数，不是 WSI 数。只纳入符合事先定义规则的切片；患者级标签不能随意给正常组织切片赋肿瘤亚型。

使用 PathDB 实际返回的 imageUrl（官方示例为直链原始 SVS）。若是 HTTP 链接，先尝试相同官方主机和路径的 HTTPS；必须确认响应有效且是 SVS，不可猜构造 URL 或关闭 TLS 校验。选择一个已匹配、标签明确的合格 SVS 做下载预检。PowerShell 示例（变量来自实际 manifest）：

```powershell
New-Item -ItemType Directory -Force E:\cptac\svs | Out-Null
# 从已核验清单读取 $Url 和 $SlideFile；文件名必须唯一、安全。
$Part = Join-Path 'E:\cptac\svs' ($SlideFile + '.part')
curl.exe --fail --location --retry 3 --retry-delay 5 --connect-timeout 20 --continue-at - --output "$Part" "$Url"
if ($LASTEXITCODE -ne 0) { throw "SVS transfer failed; keep partial file for retry" }
```

仅支持 Range 的服务器才能直接断点续传；若 Range 被拒绝，应保留已有部分文件并使用新的临时文件重新开始该条，不能无检查地拼接。检查返回状态、实际长度/Content-Length 或 Content-Range（可用时）、TIFF/SVS 标识、OpenSlide 可读取性和尺寸，验证后再把 .part 改为正式 .svs 文件。注意已存在 *.svs 也要校验，不能只凭名称跳过（官方 downloadImages 函数仅按文件名检查存在性，不足以保证完整性）。记录 SHA-256、失败原因，最多 2-3 并发，避免大量请求。

首张成功后自动下载全部纳入清单中的有效 SVS，按文件状态恢复，不再等用户逐张批准。若 PathDB HTTPS 也不通，实际记录 DNS/HTTP/TLS 错误；尝试官方 IDC DICOM 备用路线的元数据探测（`idc-index`；https://learn.canceridc.dev/data/downloading-data/downloading-data）。IDC 的 DICOM 与原始 SVS 不同，若需要更换格式，应先确认 WSI 读取、MPP、倍率、坐标和预处理能一致；不要未经验证启动全量 DICOM 下载或推理。不得宣称“下载完成”，直到切片下载验证成功。

### D. 最终反馈及 Git 留痕
本地直接执行以上操作，下载目录固定 E:\cptac；输出真实取得的分页数、完整索引数、已匹配类别及患者/WSI 计数、实际已验证 SVS 数/字节、失败清单和剩余进度。上传下载脚本和脱敏汇总到 psmil/main，禁止提交原始标签表、逐例 ID、WSI、权重、URL token 等内容。若仍有网络问题，汇报错误和必要的用户操作；不要声称完成轮次、训练或推理。此次仍仅准备外部验证数据。

---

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
