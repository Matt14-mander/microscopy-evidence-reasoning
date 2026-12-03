# 全部 206 道开发题的四条件扩展

日期：2026-12-02。P0-7 开发结果已提交并推送为 `80f9bc7`，本轮在其后扩大开发题覆盖。最终交付截止仍为 2026-12-17（Poster 与 PPT）。

## 完成结果

本机 RTX 4070 Laptop 已完成 206 × 4 = **824 次真实推理**，缓存命中 0，824/824 输出有效，零生成截断、零 OOM。推理阶段峰值 allocated 2.897 GiB、reserved 3.021 GiB；模型加载 24.07 秒，manifest 总计时 68.14 分钟（不含前置数据/干预检查和输入审计）。未对测试分区进行模型推理。

原 50 题的 200 条预测与 10 月历史记录完全一致，包括原始文本、选项、对错和信心。结果与图表见 [扩展对照报告](reports/development206-2026-12-02/report.md)。

| 范围 | 基线 | 无图 | 模糊 | 降采样 |
| --- | ---: | ---: | ---: | ---: |
| 原 50 题（重跑） | 48.00% | 44.00% | 46.00% | 48.00% |
| 新增 156 题 | 50.64% | 48.72% | 47.44% | 49.36% |
| 全部 206 题 | 50.00% | 47.57% | 47.09% | 49.03% |

全集基线相对无图净增 5 道正确题，即 2.43 个百分点，组级 95% 区间为 [-0.48, 5.58]；从基线到无图有 8 题由对变错、3 题由错变对。降采样在扩展后出现 3 题对→错、1 题错→对，不再是原 50 题的零对错转移。四条件平均自报信心仍为 82.0–83.9/100，高于约 47–50% 的准确率。

这轮扩展没有推翻“图像净收益较小、总体信心偏高”的开发观察，但揭示了原小子集中未出现的双向对错变化。区间包含或触及零，不能声称效果已获确认；全部范围仍共享同一批 45 个图像组，不能把扩大题目数当作独立图像复现。风险–覆盖率与主动弃答仍待单独验证。

## 冻结范围与分析约定

- 使用原锁定 dev 分区全部 206 题，45 个图像组；不重新划分，不使用测试题推理。
- 清单：`configs/samples/development206-v1.json`；selection ID 为 `af6c98f87e38dd36ba9d0cb54d9c62cd355c8ee1322f2e37f78e10ab6f3be859`。
- 120 单图题、86 多图题，377 个图片引用；perception 80、hypothesis_gen 80、experiment_proposal 46。
- 模型、NF4/BF16、processor、图像顺序、像素预算、提示词和生成设置与原 50 题 pilot 相同。
- 四条件仍是 baseline、text_only、blur（短边 × 0.02）、resolution（宽高 × 0.25 后恢复），只改变样本范围和输出目录。
- 本轮重跑全部 206 × 4 = 824 个位置，使用独立缓存目录，不把旧 50 题结果直接拼入全集。当前缓存代码摘要涵盖分析代码，旧缓存不会因“研究参数相同”而绕过版本检查。`reference_input_audit` 在审计阶段和推理前核对历史处理器 fingerprint 与共享样本的实际输入，拒绝跨版本像素漂移。
- 报告固定三个范围：原 50 题（本轮重跑）、新增 156 题、全部 206 题。原子集和新增子集均覆盖 45 个图像组，全部组共享；它们不是独立复现。
- 对照历史 50 题时，先核对相同问题、协议、prompt 和实际张量，再统计答案/状态、对错、信心与原始文本的变化。保留全部差异，不用历史输出覆盖本轮输出。
- 配对差统一为“基线 − 条件”，按图像组 bootstrap 5,000 次、分析 seed 42；不对三个相互重叠范围做独立样本显著性比较。
- 不以出现显著差异作为退出条件，不在本轮调整退化强度或信心阈值。结果仅用于开发稳定性和后续冻结方案。

## 复现

首次生成全开发清单（仓库已保存；已有文件禁止覆盖）：

```powershell
.\scripts\python.ps1 -m src.data.pilot --output configs/samples/development206-v1.json --samples 206 --seed 42
```

实际输入审计、可视化与模型推理：

```powershell
.\scripts\python.ps1 -m src.evaluation.input_audit --config configs/experiments/development206.json --output outputs/input-audit/development206-v1-pillow123
.\scripts\python.ps1 scripts/plot_input_diagnostics.py --directory outputs/input-audit/development206-v1-pillow123
.\scripts\python.ps1 scripts/build_input_gallery.py --directory outputs/input-audit/development206-v1-pillow123
.\scripts\python.ps1 -m experiments.run --config configs/experiments/development206.json
```

输入审计已通过：206 题、824 个完整配对位置、377 个图片引用、754 次退化检查；反向重建与干预输入逐像素一致，没有后续缩放抵消。原 50 题的 200 个输入组合与历史审计一致，处理器 fingerprint 为 `f642d39431063c430bbea471f06aa25c66face8d969d7d8132b30f52c2c2b75e`。预览在 `outputs/input-audit/development206-v1-pillow123/index.html`。

从两轮已保存预测生成三个范围的报告，无需 GPU、模型或原始图像：

```powershell
.\scripts\python.ps1 -m src.evaluation.development_report --output outputs/reports/development206-v1
```

可追加 `--tables-only` 只生成文字、CSV 和 JSON。完整图表需 `plots` 依赖。输出目录必须是新目录；重跑推理或审计时应更换输出目录及配置引用，保留旧运行。

报告包含 `expansion.json`、三个范围的 `cohort_summary.csv` / `cohort_effects.csv`、历史逐题重复对照 `rerun_comparison.csv`、对照图 PNG/PDF，以及 `full/` 下的全集结果、资源统计和逐题转移。最终图表布局检查调整仅发生在推理结束后，分析代码与推理代码摘要分别记录，未重跑或替换预测。

## 验证与未完成范围

本轮新增 6 项测试覆盖集合划分、问题加权计数、共享组、重复运行差异保留、设置/输入一致性、禁止部分开发集伪装为全集、离线重建和历史处理器/实际输入漂移拒绝。完整 68 项测试通过。

本次不包括允许弃答扩展、正式六条件测试、信心阈值选择、第二模型或像素预算调整。模型输出和大型输入预览默认留在本机，需要另外备份。

## 环境漂移记录

初次尝试继承了系统运行时新版本 Pillow 13.0.0，历史实验使用 12.3.0。虽然同轮输入审计通过且网格一致，历史交叉核对发现 5 道原开发题的部分条件像素/张量变化，处理器 fingerprint 也不同。初次推理在 40 条预测后被停止，`outputs/development206-v1/forced_choice/manifest.json` 已标记 interrupted；这些输出及其缓存不纳入正式开发扩展结果。

已在项目 `.venv` 内安装 Pillow 12.3.0，并加入 `requirements/local-4070.txt`；不修改全局运行时的 Pillow。新审计、输出和缓存均使用 `development206-v1-pillow123` 路径，并新增历史输入对照门槛。重新审计通过后再进行完整推理，不复用被排除的 40 条输出。
