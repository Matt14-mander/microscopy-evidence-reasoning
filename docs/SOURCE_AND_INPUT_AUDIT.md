# 来源补核与 proposal 六条件输入审核

日期：2026-12-03。对应最终计划 A1/A2。**来源元数据补核与六条件技术审核已完成；人工清晰度定档尚未完成，正式实验未启动。** 本轮没有加载模型权重、没有新增模型预测、没有 API 费用。

## 1. 来源补核结果及适用范围

从固定 MicroVQA revision `744d656b41f2d9f9bf8f229283271bd67ee782fd` 的五个官方 test parquet 恢复 `images_source`。逐题对齐 ID、问题、选项和官方 key_image；历史 JSONL、划分与预测不重写。文件哈希、代码哈希、引用别名证据随报告保存。

合并依据为历史 key_image/精确 RGB 连通组，加上可识别的 DOI、Nature 文章标识和核实后的 PMC/JCI/MDPI 别名。9 条别名的原始证据链接保存在 [版本化别名表](../configs/sources/microvqa-aliases-v1.json)。例如 [PMC10972748 对应文献的 PubMed 记录](https://pubmed.ncbi.nlm.nih.gov/38418882/) 与 [JCI 173564 原文](https://www.jci.org/articles/view/173564/files/pdf)。同一论文的不同图也合并，使用传递闭包；不按相同授权声明或贡献者编号推断同一实验。

| 原 1042 题的去向 | 题数 | 来源组数 | 处理 |
| --- | ---: | ---: | --- |
| 历史开发分区 | 206 | 41 | 全部保留开发属性，不能回流正式集 |
| 严格正式候选分区 | 277 | 48 | 已有论文标识且不与开发来源组相连；尚未决定正式 N |
| 隔离分区 | 559 | 87 | 153 题与开发来源相连；另 406 题所在组来源未充分核实 |

全量由 226 个历史图像连通组归并为 164 个来源组件，其中 22 个组件合并了多个历史图像组。隔离分区可以与开发分区共享来源组件，因此表内组数不能直接相加。开发/正式候选的题目与已识别来源组交集均为零。

558 题有可识别论文标识；另外 484 题中，148 题仅有 Human Protein Atlas 级别说明，326 题为贡献者自有图片但实验身份不明确，5 题 GTEx 标本仍需核实，5 题缺失来源。484 包括开发题，故不同于隔离理由为来源不明的 406 题。

补查了来源清单中全部 3 个 bioRxiv 标识的正式发表关系，见 [补查映射与证据链接](../configs/sources/preprint-crosscheck-v1.json)。三篇正式版 DOI 未作为另一条来源出现在清单中；用这三条映射重新计算连通分组后，题目去向和来源组不变。关系依据为 [NanoPlex 作者机构记录](https://mbexc.uni-goettingen.de/literature/publications/924)、[细胞周期研究的 PubMed 更新关系](https://pubmed.ncbi.nlm.nih.gov/39209962/)及 [微孢子虫研究的 PubMed 更新关系](https://pubmed.ncbi.nlm.nih.gov/40067903/)。固定 v1 保留原始预印本来源标识，补查记录单独归档。

这是一轮**公开来源元数据补核**，不是 1042 题逐图与论文 figure 的真实性认证，也不是对跨论文共享实验的完整排查。候选池限制为论文来源可识别子集，正式报告须披露这种选择限制，不能代表全部 MicroVQA。没有依据时继续隔离，不因样本减少而把未知来源当成独立。

新版清单为 [microvqa-source-v1.json](../configs/splits/microvqa-source-v1.json)。原 50 题 ID 保持不变，重新绑定来源组形成 [proposal50-v1.json](../configs/samples/proposal50-v1.json)，覆盖全部 41 个开发来源组件；29 道单图、21 道多图，共 90 次图片引用。来源选择没有读取模型预测，也没有按正确与否筛题。

历史开发准确率仍是原记录；历史按 45 个图像组计算的区间不能改称按 41 个论文来源组计算。后续分析必须明确分组版本，不能直接沿用旧区间作为新版结果。

## 2. 与 proposal 对齐的六条件

配置：[proposal_inputs.json](../configs/experiments/proposal_inputs.json)。当前只用于输入审核；继承的 forced_choice v1.0 用于验证现有输入路径，不代表 A3 新信心协议已完成。当前 processor 为本机可用的 Qwen2.5-VL-3B processor，不冒充 proposal 拟用的 Qwen3-VL-8B/API 模型。

共同顺序：解码原始尺寸 RGB → 条件干预 → `LocalVLM.prepare_inputs` → 实际 packed tensor。无公共研究尺寸预缩放。各题全部图片按原顺序提交；不丢图、不截断。

| 条件 | 固定初始参数 |
| --- | --- |
| 原图 O / baseline | 原始 RGB |
| 无图 T / text_only | 同问题与选项，图片列表为空 |
| 弱模糊 Bw | σ = 原图短边 / 512 |
| 强模糊 Bs | σ = 3 × 原图短边 / 512 |
| 弱降采样 Dw | 宽高乘 1/2，恢复原宽高，缩小/恢复均 BICUBIC |
| 强降采样 Ds | 宽高乘 1/4，恢复原宽高，缩小/恢复均 BICUBIC |

缩小尺寸为 `max(1, round(dimension * scale))`，Python ties-to-even。模糊使用 Pillow GaussianBlur，radius 对应 σ，底层为扩展 box-filter 近似，不称精确光学模糊。历史 resolution 默认仍为 LANCZOS → BICUBIC，旧配置输出及元数据兼容，不能将旧四条件混作本次六条件。

冻结 processor 类型为 `Qwen2_5_VLProcessor` + `Qwen2VLImageProcessorFast`；像素预算 50,176–200,704/图，BICUBIC resize，完整归一化及 patch 参数继承 local_4070。实际 fingerprint 为 `f642d39431063c430bbea471f06aa25c66face8d969d7d8132b30f52c2c2b75e`，Pillow 12.3.0。更换模型/processor/预算/强度后必须重新审核。

## 3. 本机实际审核结果

| 检查 | 实测 |
| --- | --- |
| 同一清单完整配对 | 50 题 × 6 条件 = 300 个输入位置 |
| 多图顺序核对 | 450/450 通过：批量的各图张量与单独处理逐一相等 |
| 有图条件尺寸/网格 | 同题对应图提交尺寸相同，实际 grid_thw 相同 |
| 无图条件 | 50/50 无 pixel_values，视觉 token = 0 |
| 退化差异 | 540/540 张量不同，重建 uint8 RGB 也不同 |
| 实际视觉 token | 每图 64–256；每道有图题合计 72–1488 |
| CPU 输入处理耗时 | 300 次合计 7.38 秒，中位 0.0173 秒/次 |
| 审核循环耗时 | 73.65 秒；不含启动、全数据解码校验及 processor 加载 |
| 模型/GPU | 无权重加载、无模型推理、审核路径 GPU 分配为 0；不是推理显存基准 |

540 组比较包含每图 O 对四种退化的 360 组，以及 Bw–Bs、Dw–Ds 的 180 组。90 是图片引用数，含不同题共享图片；这里是工程检查计数，不是独立统计样本数。重建 PNG 从实际 pixel_values 逆归一化产生，预览 montage 为适应屏幕缩放，单张 PNG 保留实际像素尺寸。

| 比较 | 实际 RGB MAE 中位数（0–255） | MAE < 1 的引用数 / 90 |
| --- | ---: | ---: |
| O–Bw | 0.863 | 51 |
| O–Bs | 4.382 | 6 |
| O–Dw | 1.218 | 43 |
| O–Ds | 3.510 | 15 |
| Bw–Bs | 3.827 | 8 |
| Dw–Ds | 2.729 | 21 |

合计 144/540 比较的平均变化小于 1/255。这仅是数值诊断，**不是可见性阈值或组通过率**；暗背景、局部细节占比、processor 本身缩放都可能影响全图 MAE。结论是干预未被后续处理完全抵消，同时部分差异可能很弱，仍需人工看实际局部细节。不能据此提前解释模型是否依赖细节，更不能声称课题没有意义。

![实际输入差异分布](reports/proposal-alignment-2026-12-03/actual_input_differences.png)

完整机器数据见 [摘要](reports/proposal-alignment-2026-12-03/summary.json)、[逐图比较](reports/proposal-alignment-2026-12-03/comparisons.csv)、[逐题来源决策](reports/proposal-alignment-2026-12-03/source_decisions.csv)。技术预览位于本地 `outputs/input-audit/proposal50-v1/index.html`。

## 4. 人工定档：已准备材料，尚未验收

审核包位于 `outputs/input-audit/proposal50-v1/review/`，含 180 组三联图（90 图 × 模糊/降采样两类）、HTML、空白 ratings.csv 和规则说明，覆盖 41 个来源组。A/B/C 排序由固定种子随机打乱，图名不含条件名；题目答案不进入审核包。两名审核者分别填写自己的副本，分歧交第三人裁决。映射表 `review-answer-key.json` 留给协调者，**不要将整个技术输出目录交给盲审者**。

当前提供完整实际输入，尚未有人标注和冻结局部关键面板。正式盲审前需统一标出要检查的局部面板/ROI（归一化坐标），在三幅图的相同位置比较；全部关键面板须检查。没有专家支持时，只记录清晰度与形状可辨性，不认定它们是经专家确认的答题证据。盲审者不能先看技术预览或映射表。

规则为：原图不劣于弱档、弱档优于强档；弱档细节仍可辨，强档轮廓保留。每类退化按来源组聚合，组内本次审核的所有题、图和面板通过才记组通过；41 组至少 33 组通过才达到 80%。空白、无法判断或未处理分歧不能算通过。当前全部人工栏为空，**没有已测通过率**。人工记录的汇总、裁决校验与冻结版本仍需在真实记录产生后完成。

审计状态明确为 `technical_status=passed`、`status=human_review_pending`。现有实验 runner 会在模型加载前拒绝此状态，不能将 technical passed 当成允许正式推理。若可辨性未达标，只在开发集调整强度并新建审核版本；先登记变更再重审，不用正式正确率挑选参数。

## 5. 复现与后续入口

本地环境已完成 82 项测试。新增覆盖来源别名、传递合并、未知授权不误合并、划分完整性、固定 50 题重绑定、BICUBIC 双向采样、历史兼容性、原始尺寸 σ、盲审文件不泄露条件名与 pending 状态；runner 的待人工审核阻断测试已通过。

以下输出目录必须不存在。首次构建可用正式名称；复跑请使用新目录，保留已审计版本。

```powershell
.\scripts\python.ps1 -m src.data.source_audit --snapshot .cache/huggingface/hub/datasets--jmhb--microvqa/snapshots/744d656b41f2d9f9bf8f229283271bd67ee782fd --output outputs/source-audit/recheck
.\scripts\python.ps1 -m src.evaluation.proposal_input_audit --config configs/experiments/proposal_inputs.json --output outputs/input-audit/proposal50-recheck
.\scripts\python.ps1 -m experiments.report_input_alignment --source outputs/source-audit/recheck --inputs outputs/input-audit/proposal50-recheck --output outputs/reports/proposal-alignment-recheck
.\scripts\python.ps1 -m unittest discover -s tests -q
```

源码、原始数据、别名表与环境相同，来源分组/选题/实际图像张量应可重现；计时字段与由此派生的文件哈希不要求相同。报告命令会校验原始审核包 build 哈希、数据哈希和来源边界一致。固定新版 split 是首次 `source_audit` 的 split.json；50 题清单通过 `rebase_selection(old_selection, new_split)` 生成，不能重新挑选。

下一步：先完成局部面板定义和两人可辨性审核，同时实现 A3 显式正确率信心语义与轮次/重试身份；再进行新协议开发 smoke。A4 冻结时决定正式题数（最多当前 277 题候选）、模型、预算、退化与阈值。此次工作未替代 Qwen3/API 可用性验证、第二模型输入审核、三轮请求机制或正式结果计算。
