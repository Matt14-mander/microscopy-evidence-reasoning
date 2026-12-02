# P0-7 开发预实验报告与离线重建

更新：2026-12-02。最终交付为 2026-12-17 的 Poster 与 PPT。

本阶段完成强制作答开发 pilot 的结果整理，不新增模型调用，不接触锁定测试集推理。报告输入是 2026-10-29 已完成的 50 题 × 四条件预测，不能写作 12 月新跑的实验。

## 已交付

[结果报告](reports/p0-7-2026-12-02/report.md)包含：

- 主表：样本/组数、正确数、准确率、信心有效数、无效输出、弃答、耗时和显存。
- 配对表：统一使用“基线减条件”的百分点差，按共享图像组重采样的 95% 区间；同时保留两方向对错转移。
- 逐题转移表：三个对照各 50 条，包含样本 ID、组 ID、两个预测选项、对错和答案是否改变。
- 三张 PNG 和同名矢量 PDF：准确率/平均信心、配对差值、正确性转移。每图标明开发集、样本/组数、模型和协议。
- 机器可读 report.json：完整统计、配置、输入文件 SHA256、推理代码摘要与当前分析代码摘要。
- build.json：报告构建完成状态和全部交付文件的 SHA256；中断或绘图失败不标记 complete。

结果为基线 24/50、无图 22/50、模糊 23/50、降采样 24/50。无图/模糊/降采样相对基线分别有 3/2/1 个答案改变；其中分别有 2/1/0 个对错转移。错误选项之间的变化也属于答案改变。

## 重建命令

在项目根目录执行，选择尚不存在的输出目录：

```powershell
.\scripts\python.ps1 -m src.evaluation.pilot_report --output outputs/reports/p0-7-rebuild
```

跨平台等价命令：

```bash
python -m src.evaluation.pilot_report --output outputs/reports/p0-7-rebuild
```

默认读取 `outputs/pilot50-v1/forced_choice`，可通过 `--run-dir` 指定另一份符合该报告约束的开发运行；`--root` 指定其配置相对路径所在的根目录。默认分析 bootstrap 为 5,000 次、seed 42，分别可由 `--bootstrap-samples` 和 `--bootstrap-seed` 指定；这些是分析参数，不改推理或干预种子。

仅重建统计、CSV 和中文文字，不加载 matplotlib：

```powershell
.\scripts\python.ps1 -m src.evaluation.pilot_report --output outputs/reports/p0-7-tables --tables-only
```

完整图表使用 `plots` 可选依赖。报告目录已存在就拒绝覆盖；原始运行目录的 manifest、预测、旧 metrics/paired 文件不改写。普通 `src.evaluation.report` 仍保留用于通用演示，P0-7 的严格审计与配对图使用本页的新命令。

## 离线输入包

重建不需要模型权重、CUDA、原图、完整数据 JSONL 或网络；需要以下五个已保存文件及分析代码环境：

1. `outputs/pilot50-v1/forced_choice/manifest.json`
2. `outputs/pilot50-v1/forced_choice/predictions.jsonl`
3. `outputs/input-audit/pilot50-v1/audit.json`
4. `configs/samples/pilot50-v1.json`
5. `configs/splits/microvqa-v1.json`

前三项仍为 Git 忽略的本地产物，需单独备份。仓库中的结果报告和小型图表可直接阅读，但新 checkout 不能凭空恢复原始预测。移动输入包时保留相对目录，并用 `--root` 指定根目录。来源 SHA256 记录的是输入文件本身；它是完整性核对依据，不是外部数字签名。

## 校验与统计口径

- 拒绝 mock、合成样本、非 dev、未完成运行、缺失/重复配对、混合协议、错误选择清单和划分摘要。
- 核对输入审计与运行配置、处理器 fingerprint、逐图张量和图片顺序哈希、各条件 prompt hash 与共享组 ID。
- 由保存的预测重新计算准确率和校准指标，不读取旧 metrics.json / paired.json 作为答案。
- 验证预测的正确标记与保存标签一致、原始回答与解析字段一致，并要求各条件标签一致。离线包不含原始选项列表；选项范围及标签真值的初次校验沿用原始推理审计，不在此重新证明。
- 配对 bootstrap 按整组抽样，每次按抽中问题总数加权，估计问题加权准确率差。未添加基于独立题目假设的显著性星号。
- bootstrap 区间塌缩为单点时，报告保留原始边界并标记退化；主图不画成精确区间。尤其 `[0,0]` 不能解释为总体等效。
- 主表总题数包含无效输出；有效主动弃答和格式/协议失败分别统计。答案改变率只在双方均有效作答的题目中计算并显示分母。
- 耗时来自原始推理遥测；缓存重放与报告重建都不能算作新的模型调用。显存为推理阶段 PyTorch allocated/reserved 峰值。

## 验收与后续

新增 7 项离线测试覆盖分母、对错/选项转移区别、区间符号和退化、输入完整性、协议/数据边界、重复重建和源文件不变、构建失败状态。完整测试集共 62 项通过；三张图已检查布局。

P0-7 已完成。以下仍未完成：50 题允许弃答 pilot、六条件正式协议冻结、836 题锁定测试实验、风险–覆盖率及高信心错误分析。平均信心与准确率的差异不代替错误筛选能力分析；本报告没有在开发或测试集选择阈值。
