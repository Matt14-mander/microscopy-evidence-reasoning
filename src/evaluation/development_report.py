"""Compare original, added, and full development cohorts without test inference."""

import argparse
from collections import Counter
import importlib.metadata
from pathlib import Path

from src.evaluation.metrics import compute_metrics
from src.evaluation.pilot_report import (
    CONDITIONS, ENGLISH, LABELS, _csv, _require, compare_conditions, load_pilot, make_pilot_report,
)
from src.utils import file_digest, read_json, write_json


COHORTS = {'original': '原开发子集（本轮重跑）', 'added': '新增开发题', 'full': '全部开发题'}


def summarize_cohort(grouped, ids, metadata, seed=42, n_bootstrap=5000, bins=10):
    ids = set(ids)
    _require(ids and ids <= metadata.keys(), 'Empty or unknown cohort')
    rows = {c: [r for r in grouped[c] if r['sample_id'] in ids] for c in CONDITIONS}
    _require(all(len(r) == len(ids) for r in rows.values()), 'Incomplete cohort')
    result = {
        'sample_ids': sorted(ids), 'n_questions': len(ids),
        'n_groups': len({metadata[s]['group_id'] for s in ids}),
        'task_counts': dict(sorted(Counter(metadata[s]['task'] for s in ids).items())),
        'single_image': sum(metadata[s]['n_images'] == 1 for s in ids),
        'multi_image': sum(metadata[s]['n_images'] > 1 for s in ids),
        'summary': {c: {**compute_metrics(r, bins=bins), 'n_correct': sum(x['correct'] for x in r)} for c, r in rows.items()},
        'comparisons': {c: compare_conditions(rows['baseline'], rows[c], seed, n_bootstrap)[0] for c in CONDITIONS[1:]},
    }
    return result


def compare_repeated_predictions(previous, current, ids):
    """Same-request rerun audit; changes are retained, not silently replaced by old answers."""
    details = []
    for c in CONDITIONS:
        left = {r['sample_id']: r for r in previous[c]}
        right = {r['sample_id']: r for r in current[c]}
        for sid in sorted(ids):
            a, b = left[sid], right[sid]
            for key in ('answer_index', 'group_id', 'protocol_id', 'parser_version', 'template_sha256', 'prompt_sha256'):
                _require(a[key] == b[key], f'Repeated request {key} mismatch')
            for key in ('processor_fingerprint', 'image_hashes', 'image_grid_thw'):
                _require(a['telemetry'][key] == b['telemetry'][key], f'Repeated input {key} mismatch')
            _require([x['pixel_values_sha256'] for x in a['telemetry']['images']]
                     == [x['pixel_values_sha256'] for x in b['telemetry']['images']], 'Repeated tensor mismatch')
            details.append({'condition': c, 'sample_id': sid, 'group_id': a['group_id'],
                            'previous_prediction': a['predicted_index'], 'current_prediction': b['predicted_index'],
                            'previous_correct': a['correct'], 'current_correct': b['correct'],
                            'previous_confidence': a['confidence'], 'current_confidence': b['confidence'],
                            'answer_or_status_changed': any(a[k] != b[k] for k in ('predicted_index', 'valid', 'abstain')),
                            'correctness_changed': a['correct'] != b['correct'],
                            'confidence_changed': a['confidence'] != b['confidence'], 'raw_changed': a['raw'] != b['raw']})
    summary = {}
    for c in CONDITIONS:
        rows = [r for r in details if r['condition'] == c]
        summary[c] = {'n_pairs': len(rows),
                      'previous_correct': sum(r['previous_correct'] for r in rows),
                      'current_correct': sum(r['current_correct'] for r in rows),
                      **{k: sum(r[k] for r in rows) for k in (
                          'answer_or_status_changed', 'correctness_changed', 'confidence_changed', 'raw_changed')}}
    return summary, details


def analyze_expansion(run_dir, previous_run, root, seed=42, n_bootstrap=5000):
    _require(type(seed) is int and seed >= 0 and type(n_bootstrap) is int and n_bootstrap >= 2,
             'Invalid bootstrap settings')
    current, selection, audit, grouped, paths = load_pilot(run_dir, root)
    old, original, _, previous, old_paths = load_pilot(previous_run, root)
    _require(current['split_id'] == old['split_id'] and current['data_sha256'] == old['data_sha256'],
             'Expanded and original runs must use the same data and split')
    for key in ('model', 'protocol', 'inference', 'study_preprocessing', 'conditions', 'seed'):
        _require(current['config'][key] == old['config'][key], f'Experiment setting changed: {key}')
    split = read_json(paths['split'])
    all_ids, original_ids = set(selection['sample_ids']), set(original['sample_ids'])
    _require(all_ids == set(split['partitions']['dev']['sample_ids']), 'Expansion must include the complete locked dev partition')
    _require(original_ids < all_ids, 'Original cohort must be a proper subset of full development data')
    metadata = {r['sample_id']: r for r in selection['samples']}
    _require(len(metadata) == len(selection['samples']) and set(metadata) == all_ids, 'Cohort metadata mismatch')
    _require(all(r['group_id'] == split['group_assignments'][sid] for sid, r in metadata.items()), 'Metadata group mismatch')
    ids_by_cohort = {'original': original_ids, 'added': all_ids - original_ids, 'full': all_ids}
    cohorts = {name: summarize_cohort(grouped, ids, metadata, seed, n_bootstrap,
                                      current['config']['evaluation']['ece_bins']) for name, ids in ids_by_cohort.items()}
    repeated, details = compare_repeated_predictions(previous, grouped, original_ids)
    report = {
        'schema': 'development-expansion-report-1', 'scope': 'development_only_not_confirmatory',
        'model': current['config']['model'], 'protocol': current['protocol'],
        'split_id': current['split_id'], 'selection_id': current['selection_id'],
        'original_selection_id': old['selection_id'], 'conditions': current['config']['conditions'],
        'analysis': {'bootstrap_seed': seed, 'bootstrap_draws': n_bootstrap, 'bootstrap_unit': 'image_group',
                     'difference_direction': 'baseline_minus_condition', 'unit': 'percentage_points'},
        'cohorts': cohorts, 'rerun_comparison': repeated,
        'shared_groups_original_added': len({metadata[s]['group_id'] for s in original_ids}
                                            & {metadata[s]['group_id'] for s in all_ids - original_ids}),
        'input_audit_summary': audit['summary'],
        'provenance': {'expanded_inputs_sha256': {k: file_digest(p) for k, p in paths.items()},
                       'previous_inputs_sha256': {k: file_digest(p) for k, p in old_paths.items()},
                       'expansion_analysis_code_sha256': file_digest(__file__),
                       'numpy_version': importlib.metadata.version('numpy')},
    }
    return report, details


def plot_expansion(report, output):
    import os
    os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[2] / '.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    names = list(COHORTS)
    colors = ['#247c8a', '#cb8540', '#7863a0']
    legends = [f"{name.title()}: {report['cohorts'][name]['n_questions']} Q / {report['cohorts'][name]['n_groups']} groups" for name in names]
    with plt.rc_context({'font.size': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout='constrained')
        for j, (name, color) in enumerate(zip(names, colors)):
            cohort = report['cohorts'][name]
            values = [100 * cohort['summary'][c]['accuracy'] for c in CONDITIONS]
            bars = axes[0].bar(np.arange(4) + (j - 1) * .25, values, .24, color=color, label=legends[j])
            axes[0].bar_label(bars, fmt='%.1f', fontsize=8, padding=3)
            for i, c in enumerate(CONDITIONS[1:]):
                effect = cohort['comparisons'][c]
                y = i + (j - 1) * .21
                ci = effect['ci95_pp']
                if ci is not None:
                    axes[1].hlines(y, ci[0], ci[1], color=color)
                axes[1].plot(effect['baseline_minus_condition_pp'], y, 'o' if ci else 'D', color=color)
        axes[0].set(xticks=range(4), xticklabels=[ENGLISH[c] for c in CONDITIONS], ylim=(0, 100), ylabel='Accuracy (%)')
        axes[0].tick_params(axis='x', labelrotation=15)
        axes[1].set(yticks=range(3), yticklabels=[ENGLISH[c] for c in CONDITIONS[1:]], ylim=(2.5, -.5),
                    xlabel='Baseline minus condition (percentage points)')
        axes[1].axvline(0, color='#888888', linestyle='--', linewidth=1)
        for ax in axes:
            ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f"DEVELOPMENT EXPANSION | {report['model']['name'].split('/')[-1]} | {report['protocol']['protocol_id']}\n"
                     'Cohorts share image groups; full includes both subsets (not independent replication)', fontsize=11)
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=3, frameon=False, fontsize=9)
        axes[1].set_title(f"95% group bootstrap ({report['analysis']['bootstrap_draws']:,} draws)\nDiamonds: degenerate interval, not equivalence", fontsize=9)
        fig.savefig(Path(output) / 'cohort_comparison.png', dpi=220)
        fig.savefig(Path(output) / 'cohort_comparison.pdf', metadata={'CreationDate': None, 'ModDate': None})
        plt.close(fig)


def write_expansion_markdown(report, output, figures):
    r = report
    lines = ['# 全开发集扩展实验', '',
             '**范围：原有开发分区；不是测试集结果。** 四条件参数保持不变，原开发子集也在本轮重跑。', '',
             '扩展目的：检查原开发子集的现象是否随题目覆盖改变，不以显著差异作为成功标准。', '',
             '## 样本构成', '', '| 范围 | 题数 | 图像组数 | 单图/多图 | 任务分布 |', '| --- | ---: | ---: | --- | --- |']
    for name, cohort in r['cohorts'].items():
        tasks = '；'.join(f'{k}: {v}' for k, v in cohort['task_counts'].items())
        lines.append(f"| {COHORTS[name]} | {cohort['n_questions']} | {cohort['n_groups']} | {cohort['single_image']}/{cohort['multi_image']} | {tasks} |")
    lines += ['', f"原子集与新增题共享 {r['shared_groups_original_added']} 个图像组；全集包含两个子集。"
              '扩大问题数不等于增加同等数量的独立证据，不将三个范围视为独立实验。', '',
              '## 准确率与自报信心', '', '| 范围 | 条件 | 正确/全部 | 准确率 | 平均信心/0–100 | 有效信心数 | 无效输出数 |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for name, cohort in r['cohorts'].items():
        for c, m in cohort['summary'].items():
            confidence = '—' if m['mean_confidence'] is None else f"{m['mean_confidence']*100:.1f}"
            lines.append(f"| {COHORTS[name]} | {LABELS[c]} | {m['n_correct']}/{m['n']} | {m['accuracy']*100:.2f}% | {confidence} | {m['n_confidence']} | {m['n']-m['n_answered']-round(m['abstention_rate']*m['n'])} |")
    lines += ['', '## 基线减对照的配对差值', '',
              '| 范围 | 对照 | 差值/百分点 | 95% 组级区间 | 对→错 | 错→对 | 选项改变/双方有效作答 |',
              '| --- | --- | ---: | --- | ---: | ---: | ---: |']
    for name, cohort in r['cohorts'].items():
        for c, m in cohort['comparisons'].items():
            ci = m['ci95_pp']
            interval = f'[{ci[0]:.2f}, {ci[1]:.2f}]' if ci else '退化区间，不推断等效'
            lines.append(f"| {COHORTS[name]} | {LABELS[c]} | {m['baseline_minus_condition_pp']:.2f} | {interval} | {m['baseline_only_correct']} | {m['condition_only_correct']} | {m['n_answer_changed']}/{m['n_both_answered']} |")
    lines += ['', '以上为开发集描述性比较；各组按问题数加权，按图像组重采样。没有对子集差异进行独立样本显著性检验。', '',
              '## 原开发子集的重复运行核对', '',
              '| 条件 | 历史正确数 | 本轮正确数 | 答案/状态变化 | 对错变化 | 信心变化 | 原始文本变化 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for c, m in r['rerun_comparison'].items():
        lines.append(f"| {LABELS[c]} | {m['previous_correct']} | {m['current_correct']} | {m['answer_or_status_changed']} | {m['correctness_changed']} | {m['confidence_changed']} | {m['raw_changed']} |")
    lines += ['', '已核对历史与本轮的模型/协议/推理/干预参数、原子集题目标签、提示词哈希及实际输入张量。'
              '原始输出有变化时保留两次记录，不用旧答案替换本轮结果。', '',
              '## 解释边界与后续', '',
              '- 与原开发子集的差异可能来自任务构成、组内问题覆盖；不能归因于样本数本身。',
              '- 没有调整退化强度或选择信心阈值；仍只有一个模型、每类退化一档。',
              '- 允许弃答、风险–覆盖率和正式六条件测试不属于本次运行。',
              '- 最终确认性结论仍需冻结方案后运行锁定测试集。', '',
              '## 可追溯产物', '', '- [机器可读统计](expansion.json)', '- [分组主表](cohort_summary.csv)',
              '- [分组配对效应](cohort_effects.csv)', '- [历史与本轮逐题核对](rerun_comparison.csv)',
              '- [全集完整报告、资源与逐题转移](full/report.md)']
    if figures:
        lines += ['', '![开发范围对照](cohort_comparison.png)', '', '[矢量图 PDF](cohort_comparison.pdf)']
    (Path(output) / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def make_expansion_report(run_dir, previous_run, root, output, seed=42, n_bootstrap=5000, tables_only=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    report, details = analyze_expansion(run_dir, previous_run, root, seed, n_bootstrap)
    output.mkdir(parents=True)
    write_json(output / 'build.json', {'status': 'building'})
    try:
        make_pilot_report(run_dir, output / 'full', root, seed, n_bootstrap, tables_only)
        write_json(output / 'expansion.json', report)
        _csv(output / 'cohort_summary.csv', [{'cohort': name, 'condition': c, **m}
             for name, cohort in report['cohorts'].items() for c, m in cohort['summary'].items()])
        effects = []
        for name, cohort in report['cohorts'].items():
            for c, m in cohort['comparisons'].items():
                ci = m['ci95_pp'] or [None, None]
                effects.append({'cohort': name, 'condition': c,
                                **{k: v for k, v in m.items() if k not in ('ci95_pp', 'raw_bootstrap_ci95_pp')},
                                'ci95_low_pp': ci[0], 'ci95_high_pp': ci[1]})
        _csv(output / 'cohort_effects.csv', effects)
        _csv(output / 'rerun_comparison.csv', details)
        if not tables_only:
            plot_expansion(report, output)
        write_expansion_markdown(report, output, not tables_only)
        artifacts = {p.relative_to(output).as_posix(): file_digest(p) for p in sorted(output.rglob('*'))
                     if p.is_file() and p != output / 'build.json'}
        write_json(output / 'build.json', {'status': 'complete', 'artifacts_sha256': artifacts})
    except Exception as error:
        write_json(output / 'build.json', {'status': 'failed', 'error_type': type(error).__name__})
        raise
    return output / 'report.md'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='.')
    parser.add_argument('--run-dir', default='outputs/development206-v1-pillow123/forced_choice')
    parser.add_argument('--previous-run', default='outputs/pilot50-v1/forced_choice')
    parser.add_argument('--output', required=True)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    parser.add_argument('--bootstrap-samples', type=int, default=5000)
    parser.add_argument('--tables-only', action='store_true')
    args = parser.parse_args()
    root = Path(args.root)
    print(make_expansion_report(root / args.run_dir, root / args.previous_run, root, root / args.output,
                                args.bootstrap_seed, args.bootstrap_samples, args.tables_only))


if __name__ == '__main__':
    main()
