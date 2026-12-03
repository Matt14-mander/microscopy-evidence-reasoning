"""Rebuild the P0-7 development report from saved predictions, without inference.

This deliberately accepts only the locked four-condition forced-choice pilot.
It does not read images, load a model, or reuse the run's aggregate metrics.
"""

import argparse
import csv
import importlib.metadata
import json
import math
import os
import statistics
from pathlib import Path

from src.evaluation.metrics import compute_metrics
from src.evaluation.paired import paired_comparison
from src.models.parsing import parse_prediction
from src.models.protocols import resolve_protocol
from src.utils import digest, file_digest, read_json, write_json


CONDITIONS = ("baseline", "text_only", "blur", "resolution")
LABELS = {"baseline": "基线图像", "text_only": "无图", "blur": "模糊", "resolution": "降采样"}
ENGLISH = {"baseline": "Baseline", "text_only": "Text-only", "blur": "Blur", "resolution": "Downsample"}


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sealed(value, key):
    _require(value[key] == digest({k: v for k, v in value.items() if k != key}), f"Invalid {key}")


def load_pilot(run_dir, root):
    """Verify the saved development boundary, pairing, protocol and input receipts.

    Original dataset labels are not re-audited here: their version/hash comes
    from the inference manifest. Saved labels must agree across conditions.
    """
    root, run = Path(root), Path(run_dir)
    manifest_path = run / "manifest.json"
    manifest = read_json(manifest_path)
    config = manifest["config"]
    _require(manifest["status"] == "complete" and manifest.get("pairing_complete"), "Incomplete run")
    _require(manifest["is_mock"] is False and manifest["contains_synthetic_data"] is False,
             "P0-7 requires real, non-synthetic predictions")
    _require(manifest["partition"] == config["data"]["partition"] == "dev", "Development data only")
    _require([c["name"] for c in config["conditions"]] == list(CONDITIONS), "Expected four pilot conditions")
    _require([c["kind"] for c in config["conditions"]] == list(CONDITIONS), "Unexpected intervention kinds")
    protocol = resolve_protocol(config["protocol"])
    _require(protocol["name"] == "forced_choice" and protocol == manifest["protocol"], "Protocol mismatch")
    paths = {
        "inference_manifest": manifest_path,
        "predictions": run / "predictions.jsonl",
        "selection": root / config["data"]["sample_manifest"],
        "split": root / config["data"]["split_manifest"],
        "input_audit": root / config["input_audit"],
    }
    selection, split, audit = (read_json(paths[k]) for k in ("selection", "split", "input_audit"))
    _sealed(selection, "selection_id")
    _sealed(split, "split_id")
    _require(selection["selection_id"] == manifest["selection_id"], "Selection mismatch")
    _require(selection["split_id"] == manifest["split_id"] == split["split_id"], "Split mismatch")
    _require(selection["data_sha256"] == manifest["data_sha256"] == split["data_sha256"], "Data mismatch")
    ids = selection["sample_ids"]
    _require(ids and len(set(ids)) == len(ids) and manifest["sample_ids"] == ids, "Duplicate or mismatched sample list")
    dev, test = (set(split["partitions"][p]["sample_ids"]) for p in ("dev", "test"))
    _require(selection["partition"] == "dev" and set(ids) <= dev and not set(ids) & test,
             "Development boundary violated")
    _require(not set(split["partitions"]["dev"]["group_ids"]) & set(split["partitions"]["test"]["group_ids"]),
             "Groups cross development/test boundary")
    _require(audit["status"] == "passed" and not audit["failures"]
             and file_digest(paths["input_audit"]) == manifest["input_audit_sha256"], "Input audit mismatch")
    for key in ("selection_id", "split_id", "data_sha256"):
        _require(audit["identity"][key] == manifest[key], f"Audit {key} mismatch")
    for key in ("model", "study_preprocessing", "conditions", "seed"):
        _require(audit["identity"][key] == config[key], f"Audit {key} mismatch")
    fingerprint = audit["processor"]["fingerprint"]
    _require(manifest["model_load"]["processor"]["fingerprint"] == fingerprint, "Processor mismatch")
    records = [json.loads(line) for line in paths["predictions"].read_text(encoding="utf-8").splitlines()]
    expected = {(s, c) for s in ids for c in CONDITIONS}
    _require(len(records) == len(expected) and {(r["sample_id"], r["condition"]) for r in records} == expected,
             "Incomplete, duplicate or unexpected prediction pairs")
    grouped = {c: [] for c in CONDITIONS}
    prompt_by_id = {}
    for row in records:
        sid, condition, t = row["sample_id"], row["condition"], row["telemetry"]
        _require(all(row[k] == v for k, v in protocol.items()), "Mixed prediction protocols")
        _require(row["group_id"] == split["group_assignments"][sid], "Prediction group mismatch")
        _require(row["prompt_sha256"] == t["prompt_sha256"], "Prompt hash mismatch")
        prompt_by_id.setdefault(sid, row["prompt_sha256"])
        _require(prompt_by_id[sid] == row["prompt_sha256"], "Prompt differs across conditions")
        expected_input = audit["cases"][sid][condition]
        _require(t["status"] == "ok" and t["stage"] == "complete" and t["sample_id"] == sid,
                 "Incomplete request telemetry")
        _require(t["processor_fingerprint"] == fingerprint and t["image_hashes"] == expected_input["image_hashes"]
                 and t["image_grid_thw"] == expected_input["grids"]
                 and [im["pixel_values_sha256"] for im in t["images"]] == expected_input["tensor_hashes"],
                 "Runtime inputs differ from audit")
        _require(type(row["answer_index"]) is int and 0 <= row["answer_index"] < 26, "Invalid saved label")
        # Syntax/protocol consistency only; original option counts were checked during inference.
        parsed = parse_prediction(row["raw"], 26, config["protocol"])
        _require(type(row['valid']) is bool and type(row['abstain']) is bool, "Invalid response flags")
        if not row['valid'] and parsed.valid:
            # Only this parser error depends on the original (not bundled) choice count.
            _require(row['error_kind'] == 'format' and row['error'] == 'Option letter outside the choice range'
                     and row['predicted_index'] is None and row['confidence'] is None and not row['abstain'],
                     "Invalid response disagrees with raw response")
        else:
            for field, value in (("predicted_index", parsed.answer_index), ("confidence", parsed.confidence),
                                 ("valid", parsed.valid), ("abstain", parsed.abstain), ("error_kind", parsed.error_kind)):
                _require(row[field] == value, f"Saved {field} disagrees with raw response")
        correct = row["valid"] and not row["abstain"] and row["predicted_index"] == row["answer_index"]
        _require(type(row["correct"]) is bool and row["correct"] == correct, "Incorrect saved correctness flag")
        _require(not correct or row["valid"], "Invalid output marked correct")
        for key in ("seconds", "peak_allocated_bytes", "peak_reserved_bytes"):
            _require(type(t[key]) in (int, float) and math.isfinite(t[key]) and t[key] >= 0,
                     f"Invalid resource measurement: {key}")
        grouped[condition].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: r["sample_id"])
    return manifest, selection, audit, grouped, paths


def compare_conditions(baseline, other, seed, n_bootstrap):
    """Display baseline minus intervention; keep degenerate bootstrap bounds explicit."""
    stats = paired_comparison(baseline, other, seed=seed, n_bootstrap=n_bootstrap)
    left, right = ({r["sample_id"]: r for r in rows} for rows in (baseline, other))
    transitions = []
    for sid in sorted(left):
        a, b = left[sid], right[sid]
        both_answered = all(r["valid"] and not r["abstain"] for r in (a, b))
        transitions.append({"sample_id": sid, "group_id": a["group_id"],
                            "baseline_correct": a["correct"], "condition_correct": b["correct"],
                            "baseline_predicted_index": a["predicted_index"],
                            "condition_predicted_index": b["predicted_index"],
                            "both_answered": both_answered,
                            "answer_changed": a["predicted_index"] != b["predicted_index"] if both_answered else None})
    raw_ci = [0.0 if x == 0 else -100 * x for x in reversed(stats["delta_ci95"])]
    degenerate = raw_ci[0] == raw_ci[1]
    counts = {"both_correct": sum(r["baseline_correct"] and r["condition_correct"] for r in transitions),
              "baseline_only_correct": stats["baseline_correct_intervention_wrong"],
              "condition_only_correct": stats["baseline_wrong_intervention_correct"],
              "both_incorrect": sum(not r["baseline_correct"] and not r["condition_correct"] for r in transitions)}
    result = {"n_pairs": stats["n_pairs"], "n_groups": stats["n_groups"],
              "baseline_minus_condition_pp": 0.0 if stats["accuracy_delta"] == 0 else -100 * stats["accuracy_delta"],
              "ci95_pp": None if degenerate else raw_ci,
              "raw_bootstrap_ci95_pp": raw_ci,
              "ci_status": "degenerate_do_not_infer_equivalence" if degenerate else "percentile_group_bootstrap",
              **counts,
              "n_both_answered": sum(r["both_answered"] for r in transitions),
              "n_answer_changed": sum(r["answer_changed"] is True for r in transitions)}
    return result, transitions


def analyze_pilot(run_dir, root, seed=42, n_bootstrap=5000):
    if type(seed) is not int or seed < 0 or type(n_bootstrap) is not int or n_bootstrap < 2:
        raise ValueError("Bootstrap seed must be nonnegative; draws must be at least two")
    manifest, selection, audit, grouped, paths = load_pilot(run_dir, root)
    summary, comparisons, transitions = {}, {}, []
    bins = manifest["config"]["evaluation"]["ece_bins"]
    for condition, rows in grouped.items():
        metrics = compute_metrics(rows, bins=bins)
        summary[condition] = {**metrics, "n_correct": sum(r["correct"] for r in rows),
                              "n_groups": len({r["group_id"] for r in rows}),
                              "n_invalid": sum(not r["valid"] for r in rows),
                              "n_abstained": sum(r["valid"] and r["abstain"] for r in rows),
                              "n_token_limit": sum(r["telemetry"]["hit_token_limit"] for r in rows),
                              "median_seconds": statistics.median(r["telemetry"]["seconds"] for r in rows),
                              "peak_allocated_gib": max(r["telemetry"]["peak_allocated_bytes"] for r in rows) / 2**30,
                              "peak_reserved_gib": max(r["telemetry"]["peak_reserved_bytes"] for r in rows) / 2**30}
        if condition != "baseline":
            comparisons[condition], details = compare_conditions(grouped["baseline"], rows, seed, n_bootstrap)
            transitions.extend({"condition": condition, **r} for r in details)
    def relative(path):
        return Path(os.path.relpath(Path(path).resolve(), Path(root).resolve())).as_posix()
    source_modules = [Path(__file__), Path(__file__).with_name("metrics.py"), Path(__file__).with_name("paired.py"),
                      Path(__file__).parents[1] / "models/parsing.py", Path(__file__).parents[1] / "models/protocols.py",
                      Path(__file__).parents[1] / "utils.py"]
    report = {
        "schema": "development-pilot-report-1", "scope": "development_only_not_held_out_benchmark",
        "model": manifest["config"]["model"], "protocol": manifest["protocol"],
        "conditions": manifest["config"]["conditions"], "study_preprocessing": manifest["config"]["study_preprocessing"],
        "n_questions": len(selection["sample_ids"]), "n_groups": summary["baseline"]["n_groups"],
        "selection_id": selection["selection_id"], "split_id": manifest["split_id"],
        "data_sha256": manifest["data_sha256"], "dataset_source": manifest["dataset_source"],
        "inference_started_at": manifest["started_at"], "inference_finished_at": manifest["finished_at"],
        "inference_code_sha256": manifest["code_sha256"],
        "inference_git_commit": manifest["git_commit"], "inference_worktree_dirty": bool(manifest["git_status"]),
        "model_load": manifest["model_load"], "cache_hits": manifest["cache_hits"], "cache_misses": manifest["cache_misses"],
        "input_audit_summary": audit["summary"],
        "analysis": {"bootstrap_seed": seed, "bootstrap_draws": n_bootstrap, "ece_bins": bins,
                     "bootstrap_unit": "image_group", "estimand": "question_weighted_accuracy_difference",
                     "difference_direction": "baseline_minus_condition", "difference_unit": "percentage_points",
                     "analysis_packages": {p: importlib.metadata.version(p) for p in ("numpy", "Pillow")},
                     "code_sha256": {p.name: file_digest(p) for p in source_modules}},
        "sources": {name: {"path": relative(p), "sha256": file_digest(p)} for name, p in paths.items()},
        "summary": summary, "comparisons": comparisons,
    }
    return report, transitions


def _csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _number(value, digits=1):
    return "—" if value is None else f"{value:.{digits}f}"


def write_markdown(report, output, figures):
    r = report
    lines = ["# P0-7 开发预实验结果", "",
             "**范围：内部开发集；不是锁定测试集成绩。** 本报告从保存的逐题预测重新计算，未调用模型。", "",
             f"模型：`{r['model']['name']}`；revision：`{r['model']['revision']}`；"
             f"量化：{r['model']['quantization']} / {r['model']['dtype']}；协议：`{r['protocol']['protocol_id']}`。", "",
             f"样本：{r['n_questions']} 题 / {r['n_groups']} 个图像组，四条件完全配对。"
             f"推理完成时间（UTC）：{r['inference_finished_at']}。", "",
             "## 主表", "",
             "| 条件 | 正确/全部 | 准确率 | 平均自报信心 | 有效信心数 | 无效输出 | 主动弃答 | 耗时中位数/秒 | 峰值 allocated/GiB |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for c, m in r["summary"].items():
        confidence = None if m['mean_confidence'] is None else 100 * m['mean_confidence']
        lines.append(f"| {LABELS[c]} | {m['n_correct']}/{m['n']} | {100*m['accuracy']:.1f}% | "
                     f"{_number(confidence)} | {m['n_confidence']} | {m['n_invalid']} | {m['n_abstained']} | "
                     f"{m['median_seconds']:.2f} | {m['peak_allocated_gib']:.3f} |")
    blur, resolution = r['conditions'][2:]
    lines += ["", "信心以 0–100 刻度展示，是模型自报数值，不是 token 概率。准确率以全部预定题目为分母。",
              "", f"基线先按共同研究预处理缩放；每图 {r['model']['min_pixels']}–{r['model']['max_pixels']} 像素。"
              f"模糊参数：`{json.dumps(blur, ensure_ascii=False)}`；降采样参数：`{json.dumps(resolution, ensure_ascii=False)}`。"
              "降采样后恢复研究尺寸；两种干预没有共同的物理严重度量尺。", "",
              "## 配对效应与正确性转移", "",
              "统一方向：**基线 − 对照条件**，单位为百分点；正数表示基线正确率更高。", "",
              "| 对照条件 | 差值/百分点 | 95% 组级区间 | 均对 | 基线对/对照错 | 基线错/对照对 | 均错 | 答案改变/双方有效作答 |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for c, m in r['comparisons'].items():
        ci = m['ci95_pp']
        interval = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "退化区间，不能推断等效"
        lines.append(f"| {LABELS[c]} | {m['baseline_minus_condition_pp']:.1f} | {interval} | {m['both_correct']} | "
                     f"{m['baseline_only_correct']} | {m['condition_only_correct']} | {m['both_incorrect']} | "
                     f"{m['n_answer_changed']}/{m['n_both_answered']} |")
    lines += ["", f"区间按图像组进行 {r['analysis']['bootstrap_draws']} 次配对 percentile bootstrap，"
              f"分析种子 {r['analysis']['bootstrap_seed']}；每次抽取完整组，按抽中问题数加权。"
              "这与旧运行的 2,000 次汇总分开记录，不覆盖旧文件。不展示未处理组内相关性的 McNemar 显著性星号。", "",
              "若 bootstrap 上下界相同，主表与图不将其当作精确总体区间；原始边界仍保存在 report.json。"
              "特别是零对错转移时，只能说本批样本未观察到对错变化，不能声称总体等效或模型忽略图像。", "",
              "答案改变只统计双方都有效作答的样本，包含错选项之间的变化；与对错转移不同。"
              "逐题记录见 transitions.csv，均错不意味着答案相同。", "",
              "## 结果解释与边界", ""]
    text_effect = r['comparisons']['text_only']
    lines += [f"1. 基线较无图的观察差值为 {text_effect['baseline_minus_condition_pp']:.1f} 个百分点；"
              f"基线独有正确 {text_effect['baseline_only_correct']} 题，无图独有正确 {text_effect['condition_only_correct']} 题。"
              "开发样本用于检查流程和形成待检验问题，不作为确认性结论。",
              "2. 实际输入审计通过，退化到达了模型输入端；张量变化不能证明作答所需的生物学证据已经消失。",
              "3. 平均信心与准确率的差距只描述总体校准；信心能否区分对错仍需风险–覆盖率分析。"
              "本报告没有选择信心阈值，也没有完成这项分析。",
              "4. 当前只包含强制作答。零主动弃答由协议约束，不能说明允许弃答是否有效。",
              "5. 只有一个量化模型、一个开发子集、每类退化一档；不能推断强度趋势、跨模型泛化或内部推理机制。",
              "", "## 资源与来源", "",
              f"本次原始运行缓存命中 {r['cache_hits']}，未命中 {r['cache_misses']}；"
              f"模型加载 {r['model_load']['load_seconds']:.2f} 秒。耗时来自原始推理遥测，重建报告不计为新推理。"
              "请求耗时包含处理器与生成，不含此前读图和干预预检查；allocated/reserved 为 PyTorch 推理阶段峰值，"
              "不等于 Windows 整卡占用或模型加载峰值。", "",
              "原始推理提交及当时代码摘要、数据/划分/样本清单、协议、处理器、各输入文件 SHA256 和当前分析代码摘要"
              "均写入 report.json。重建不读取原始图像或权重，不重新审计原始标签；标签版本来自已审计运行，"
              "并核对各条件的标签一致性。分析阶段与推理阶段的代码版本分别记录。", "",
              "## 产物", "",
              "- [完整统计与来源](report.json)", "- [主表 CSV](summary.csv)",
              "- [配对统计 CSV](paired.csv)", "- [逐题转移 CSV](transitions.csv)"]
    if figures:
        lines += ["", "![开发集准确率与自报信心](accuracy_confidence.png)", "",
                  "![基线减对照的配对效应](paired_effects.png)", "",
                  "![逐题正确性转移](correctness_transitions.png)", "",
                  "三图均另有同名矢量 PDF；图中标明开发集、样本/组数、模型和协议。"]
    (Path(output) / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_report(report, output):
    # No GPU/backend imports, including when only generating tables.
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output = Path(output)
    title = (f"DEVELOPMENT PILOT | {report['n_questions']} questions / {report['n_groups']} image groups\n"
             f"{report['model']['name'].split('/')[-1]} ({report['model']['quantization']}) | {report['protocol']['protocol_id']}")
    def save(fig, name):
        fig.savefig(output / f"{name}.png", dpi=220)
        fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
        x = np.arange(4)
        ms = list(report['summary'].values())
        bars = ax.bar(x - .18, [m['accuracy'] * 100 for m in ms], .35, color="#247c8a", label="Accuracy (%)")
        conf = [m['mean_confidence'] * 100 if m['mean_confidence'] is not None else np.nan for m in ms]
        cbars = ax.bar(x + .18, conf, .35, color="#d79748", label="Mean verbal confidence (0-100)")
        ax.bar_label(bars, labels=[f"{m['n_correct']}/{m['n']}\n{m['accuracy']*100:.1f}%" for m in ms], padding=3)
        ax.bar_label(cbars, labels=[_number(v) if math.isfinite(v) else "N/A" for v in conf], padding=3)
        ax.set(xticks=x, xticklabels=[ENGLISH[c] for c in CONDITIONS], ylim=(0, 110),
               ylabel="Percent / confidence score", title=title)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, -.23), ncol=2, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        save(fig, "accuracy_confidence")

        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        for i, (c, m) in enumerate(report['comparisons'].items()):
            effect, ci = m['baseline_minus_condition_pp'], m['ci95_pp']
            if ci is not None:
                ax.hlines(i, ci[0], ci[1], color="#247c8a", linewidth=2)
                ax.plot(ci, [i, i], "|", color="#247c8a", markersize=10)
                ax.plot(effect, i, "o", color="#247c8a", markersize=8)
            else:
                ax.plot(effect, i, "D", color="#c66536", markersize=8)
                ax.annotate("Degenerate bootstrap; no inferential interval", (effect, i),
                            xytext=(10, -20), textcoords="offset points", fontsize=9, color="#9b4828")
        ax.axvline(0, color="#888888", linestyle="--", linewidth=1)
        ax.set(yticks=range(3), yticklabels=[ENGLISH[c] for c in report['comparisons']],
               ylim=(2.6, -.6), xlabel="Accuracy: baseline minus condition (percentage points)",
               title=title + f"\nPaired image-group bootstrap: {report['analysis']['bootstrap_draws']:,} draws, 95% intervals")
        ax.margins(x=.35)
        ax.spines[['top', 'right']].set_visible(False)
        save(fig, "paired_effects")

        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        comps = list(report['comparisons'].values())
        left = np.zeros(3)
        for key, label, color in (("both_correct", "Both correct", "#247c8a"),
                                  ("baseline_only_correct", "Baseline only correct", "#d79748"),
                                  ("condition_only_correct", "Condition only correct", "#8d75b5"),
                                  ("both_incorrect", "Both incorrect", "#c6cbd1")):
            values = np.array([m[key] for m in comps])
            bars = ax.barh(range(3), values, left=left, color=color, label=label)
            small = (values > 0) & (values < report['n_questions'] * .04)
            ax.bar_label(bars, labels=[str(v) if v and not narrow else "" for v, narrow in zip(values, small)],
                         label_type="center", fontsize=9)
            # Small adjacent loss/gain segments need separate vertical label positions.
            for bar, value, narrow in zip(bars, values, small):
                if narrow:
                    offset = -14 if key == 'condition_only_correct' else 14
                    ax.annotate(str(value), (bar.get_x() + bar.get_width() / 2, bar.get_y() + bar.get_height() / 2),
                                xytext=(0, offset), textcoords='offset points', ha='center', va='center', fontsize=9,
                                arrowprops={'arrowstyle': '-', 'color': '#444444', 'linewidth': .6})
            left += values
        ax.set(yticks=range(3), yticklabels=[ENGLISH[c] for c in report['comparisons']],
               xlabel="Number of paired questions", title=title + "\nCorrectness transitions relative to baseline")
        ax.invert_yaxis()
        ax.legend(loc="lower center", bbox_to_anchor=(.5, -.32), ncol=2, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        save(fig, "correctness_transitions")


def make_pilot_report(run_dir, output, root, seed=42, n_bootstrap=5000, tables_only=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Report output already exists; select a fresh directory: {output}")
    report, transitions = analyze_pilot(run_dir, root, seed, n_bootstrap)
    output.mkdir(parents=True)
    write_json(output / "build.json", {"status": "building"})
    try:
        write_json(output / "report.json", report)
        _csv(output / "summary.csv", [{"condition": c, **m} for c, m in report['summary'].items()])
        pair_rows = []
        for c, m in report['comparisons'].items():
            ci = m['ci95_pp'] or [None, None]
            pair_rows.append({"condition": c, **{k: v for k, v in m.items() if k not in ('ci95_pp', 'raw_bootstrap_ci95_pp')},
                              "ci95_low_pp": ci[0], "ci95_high_pp": ci[1],
                              "raw_ci95_low_pp": m['raw_bootstrap_ci95_pp'][0],
                              "raw_ci95_high_pp": m['raw_bootstrap_ci95_pp'][1]})
        _csv(output / "paired.csv", pair_rows)
        _csv(output / "transitions.csv", transitions)
        if not tables_only:
            plot_report(report, output)
        write_markdown(report, output, figures=not tables_only)
        artifacts = {p.name: file_digest(p) for p in sorted(output.iterdir()) if p.name != "build.json"}
        write_json(output / "build.json", {"status": "complete", "figures": not tables_only,
                                           "matplotlib_version": None if tables_only else importlib.metadata.version("matplotlib"),
                                           "artifacts_sha256": artifacts})
    except Exception as error:
        write_json(output / "build.json", {"status": "failed", "error_type": type(error).__name__})
        raise
    return output / "report.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="Repository/artifact-bundle root for manifest paths")
    parser.add_argument("--run-dir", default="outputs/pilot50-v1/forced_choice")
    parser.add_argument("--output", required=True, help="New report directory; never overwrites inference outputs")
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    print(make_pilot_report(Path(args.root) / args.run_dir, Path(args.root) / args.output, args.root,
                            args.bootstrap_seed, args.bootstrap_samples, args.tables_only))


if __name__ == "__main__":
    main()
