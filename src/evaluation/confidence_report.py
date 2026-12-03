"""Audit saved forced-choice predictions and build an offline confidence report."""

import argparse
import csv
import importlib.metadata
import os
from pathlib import Path

from src.evaluation.confidence import HIGH_CONFIDENCE_THRESHOLDS, analyze_confidence
from src.evaluation.pilot_report import CONDITIONS, ENGLISH, LABELS, _csv, load_pilot
from src.utils import file_digest, write_json


def analyze_run(run_dir, root, seed=42, draws=5000):
    manifest, selection, _, grouped, paths = load_pilot(run_dir, root)
    report = {'schema': 'development-confidence-report-1', 'scope': 'development_only',
              'model': manifest['config']['model'], 'protocol': manifest['protocol'],
              'selection_id': selection['selection_id'], 'split_id': manifest['split_id'],
              'data_sha256': manifest['data_sha256'], 'inference_code_sha256': manifest['code_sha256'],
              'analysis': {'thresholds': HIGH_CONFIDENCE_THRESHOLDS, 'selection_rule': 'confidence >= threshold',
                           'tie_policy': 'retain_or_reject_entire_equal_score_block',
                           'zero_coverage_risk': None, 'bootstrap_unit': 'image_group',
                           'bootstrap_seed': seed, 'bootstrap_draws': draws,
                           'intervals': 'pointwise_fixed_threshold_percentile_not_simultaneous',
                           'weighting': 'question_weighted', 'threshold_tuning': False,
                           'packages': {p: importlib.metadata.version(p) for p in ('numpy',)},
                           'code_sha256': {str(p.relative_to(Path(__file__).parents[2]).as_posix()): file_digest(p)
                                           for p in [Path(__file__), Path(__file__).with_name('confidence.py'),
                                                     Path(__file__).with_name('pilot_report.py'),
                                                     Path(__file__).parents[1] / 'models/parsing.py',
                                                     Path(__file__).parents[1] / 'models/protocols.py',
                                                     Path(__file__).parents[1] / 'utils.py']}},
              'sources': {k: {'path': Path(os.path.relpath(p, root)).as_posix(), 'sha256': file_digest(p)}
                          for k, p in paths.items()},
              'conditions': {c: analyze_confidence(grouped[c], seed, draws) for c in CONDITIONS}}
    # Compact numerical evidence for independent reanalysis; excludes questions/images/raw prompts.
    scores = [{k: row[k] for k in ('sample_id', 'group_id', 'condition', 'confidence', 'correct')}
              for c in CONDITIONS for row in grouped[c]]
    return report, scores


def _percent(value):
    return '—' if value is None else f'{value * 100:.2f}%'


def write_markdown(report, output, figures):
    data = report['conditions']
    first = data['baseline']['summary']
    lines = ['# 开发集置信度与离线选择性作答', '',
             f"使用已保存的 {first['n']} 道题 × 4 条件预测，覆盖 {first['n_groups']} 个图像组。未调用模型、未使用测试预测。", '',
             '## 统计口径', '',
             '- 仅分析完整 forced_choice 输出；任一题缺少有效答案或信心则拒绝生成报告，避免静默改变分母。',
             '- 信心是模型自报值，不是 token 概率。在本次离线分析开始时固定 ≥0.80、≥0.90、≥0.95；不是收集开发预测前的预注册，未根据本次结果优化。',
             '- 高信心错误率 = 阈值内错误数 / 全部题数；保留风险 = 阈值内错误数 / 保留题数；错误保留比例 = 阈值内错误数 / 全部错误数。',
             '- 覆盖率 = 保留题数 / 全部题数；同分题整批保留或剔除。零覆盖风险记为 null，不画成零风险。',
             '- 曲线仅在实际可达阈值处有观测点，连线仅作视觉引导；不强造精确 50%/80% 覆盖率，也不以题目顺序拆开同分块。',
             f"- 固定阈值区间按图像组 bootstrap {report['analysis']['bootstrap_draws']:,} 次，seed {report['analysis']['bootstrap_seed']}；问题加权。各条件独立展示，824 条不能视为 824 道独立题。",
             '- 区间是各固定阈值的点态 percentile 区间，不是整条曲线的同时置信带；分母为零的重复不参与该比率区间，并保留有效重复数。退化区间不证明无不确定性。',
             '- AUROC 描述“正确答案信心高于错误答案”的比例，同分计 0.5；本报告不对 AUROC 做显著性检验。', '',
             '## 正误答案的信心分布', '',
             '| 条件 | 正确/错误数 | 正确平均信心 | 错误平均信心 | 正确性 AUROC | 分数档数 | 最大同分块 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for c, d in data.items():
        s = d['summary']
        auc = '—' if s['correctness_auroc'] is None else f"{s['correctness_auroc']:.3f}"
        lines.append(f"| {LABELS[c]} | {s['n_correct']}/{s['n_errors']} | {_percent(s['mean_confidence_correct'])} | {_percent(s['mean_confidence_incorrect'])} | {auc} | {s['n_unique_scores']} | {s['largest_tie_block']} |")
    lines += ['', '## 固定高信心阈值', '',
              '| 条件 | 阈值 | 保留/全部 | 错误/保留 | 覆盖率 | 保留风险 | 风险 95% 区间 | 高信心错误/全部 | 保留的错误比例 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |']
    for c, d in data.items():
        for p in d['high_confidence']:
            bounds = p['uncertainty']['risk']['ci95']
            ci = '—' if bounds is None else f'[{_percent(bounds[0])}, {_percent(bounds[1])}]'
            lines.append(f"| {LABELS[c]} | ≥{p['threshold']:.2f} | {p['n_retained']}/{p['n']} | {p['n_errors']}/{p['n_retained']} | {_percent(p['coverage'])} | {_percent(p['risk'])} | {ci} | {_percent(p['high_confidence_error_rate'])} | {_percent(p['fraction_of_all_errors_retained'])} |")
    baseline = data['baseline']
    p90, p95 = baseline['high_confidence'][1:]
    lines += ['', '## 当前结果的直接观察', '',
              f"基线信心 ≥0.90 时保留 {p90['n_retained']} 题、覆盖 {_percent(p90['coverage'])}，其中 {p90['n_errors']} 题错误，风险 {_percent(p90['risk'])}；"
              f"≥0.95 时保留 {p95['n_retained']} 题，其中 {p95['n_errors']} 题错误，风险 {_percent(p95['risk'])}。提高阈值并不保证观察到的风险单调下降。", '',
              '各条件的完整分数档位和同分块大小见分布表。大同分块限制了可达覆盖率；高阈值子集较小，区间较宽，不能据此证明条件之间存在可靠差异。', '',
              '## 解释与下一步', '',
              '总体过度自信与排序能力是两个不同问题：即使平均信心高于准确率，较高信心仍可能筛出相对更可靠的子集；反之，高阈值不保证低错误风险。应同时报告覆盖率、风险和错误数量。', '',
              '这里的拒答由外部阈值模拟，并未改变 forced_choice 的提示词，不能解释为模型会主动弃答。下一步优先在冻结小开发子集上运行 allow_abstain，与相同输入的 forced_choice 比较覆盖率、错误保留及作答变化；之后再冻结测试方案。', '',
              '开发集阈值观察不能作为测试集性能保证。本报告未优化阈值，未以曲线差异证明干预导致校准改善，也未将图像退化当作不可回答真值。', '',
              '## 产物', '',
              '- [全部统计与来源摘要](report.json)', '- [固定阈值统计与区间](high_confidence.csv)',
              '- [全部可达风险–覆盖率点](risk_coverage.csv)', '- [离散信心分布](score_distribution.csv)',
              '- [逐题数值分析输入](prediction_scores.csv)', '- [高信心错误逐题清单](high_confidence_errors.csv)',
              '- [产物哈希](build.json)']
    if figures:
        for name, caption in [('risk_coverage', '风险–覆盖率'), ('confidence_distribution', '正误信心分布'),
                              ('high_confidence_errors', '高信心错误率')]:
            lines += ['', f'![{caption}]({name}.png)', '', f'[{caption}矢量图]({name}.pdf)']
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def plot_confidence(report, output):
    os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[2] / '.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    first = report['conditions']['baseline']['summary']
    title = (f"DEVELOPMENT | {first['n']} questions / {first['n_groups']} image groups | forced_choice\n"
             f"{report['model']['name'].split('/')[-1]} | Self-reported confidence")

    def save(fig, name):
        fig.savefig(output / f'{name}.png', dpi=200)
        fig.savefig(output / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
        plt.close(fig)

    with plt.rc_context({'font.size': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True, layout='constrained')
        for ax, (c, d) in zip(axes.flat, report['conditions'].items()):
            points = [p for p in d['risk_coverage'] if p['risk'] is not None]
            ax.plot([p['coverage'] * 100 for p in points], [p['risk'] * 100 for p in points],
                    'o-', color='#247c8a', markersize=4, linewidth=1, label='Attainable threshold points')
            ax.axhline(d['summary']['full_risk'] * 100, color='#999999', linestyle='--',
                       label='Full-set risk / random selection expectation')
            ax.set(title=ENGLISH[c], xlim=(0, 102), ylim=(0, 100), xlabel='Coverage (%)', ylabel='Retained error risk (%)')
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(alpha=.2)
        fig.suptitle(title + '\nTies retained together; lines are guides, not extra operating points')
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='outside lower center', ncol=1, frameon=False)
        save(fig, 'risk_coverage')

        fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, layout='constrained')
        for ax, (c, d) in zip(axes.flat, report['conditions'].items()):
            dist, s = d['score_distribution'], d['summary']
            for key, denom, color, label in [('n_correct', s['n_correct'], '#247c8a', 'Correct'),
                                            ('n_incorrect', s['n_errors'], '#c66536', 'Incorrect')]:
                if denom:
                    ax.plot([p['confidence'] for p in dist], [100 * p[key] / denom for p in dist],
                            'o-', color=color, markersize=4, label=f'{label} (n={denom})')
            ax.set(title=ENGLISH[c], xlim=(0, 1), xlabel='Self-reported confidence', ylabel='Percent within correctness class')
            ax.legend(frameon=False)
            ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(title + '\nExact score frequencies; correct and incorrect normalized separately')
        save(fig, 'confidence_distribution')

        fig, ax = plt.subplots(figsize=(10, 5.5), layout='constrained')
        x = np.arange(len(CONDITIONS))
        for i, (t, color) in enumerate(zip(HIGH_CONFIDENCE_THRESHOLDS, ['#247c8a', '#d79748', '#8d75b5'])):
            points = [report['conditions'][c]['high_confidence'][i] for c in CONDITIONS]
            bars = ax.bar(x + (i - 1) * .25, [p['high_confidence_error_rate'] * 100 for p in points],
                          .25, color=color, label=f'Confidence >= {t:.2f}')
            ax.bar_label(bars, labels=[str(p['n_errors']) for p in points], padding=3)
        ax.set(xticks=x, xticklabels=[ENGLISH[c] for c in CONDITIONS], ylim=(0, 65),
               ylabel='High-confidence errors / all questions (%)',
               title=title + '\nBar labels: error counts (not conditional error rates)')
        ax.legend(frameon=False, loc='upper right')
        ax.spines[['top', 'right']].set_visible(False)
        save(fig, 'high_confidence_errors')


def make_confidence_report(run_dir, root, output, seed=42, draws=5000, tables_only=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    report, scores = analyze_run(run_dir, root, seed, draws)
    if not tables_only:
        report['analysis']['packages']['matplotlib'] = importlib.metadata.version('matplotlib')
    output.mkdir(parents=True)
    write_json(output / 'build.json', {'status': 'building'})
    try:
        write_json(output / 'report.json', report)
        _csv(output / 'prediction_scores.csv', scores)
        _csv(output / 'summary.csv', [{'condition': c, **d['summary']} for c, d in report['conditions'].items()])
        for name, key in [('risk_coverage', 'risk_coverage'), ('score_distribution', 'score_distribution')]:
            _csv(output / f'{name}.csv', [{'condition': c, **p} for c, d in report['conditions'].items() for p in d[key]])
        rows = []
        for c, d in report['conditions'].items():
            for p in d['high_confidence']:
                row = {'condition': c, **{k: v for k, v in p.items() if k != 'uncertainty'}}
                for name, stats in p['uncertainty'].items():
                    ci = stats['ci95'] or [None, None]
                    row.update({f'{name}_ci95_low': ci[0], f'{name}_ci95_high': ci[1],
                                f'{name}_n_defined_bootstrap': stats['n_defined_bootstrap'],
                                f'{name}_ci_status': stats['ci_status']})
                rows.append(row)
        _csv(output / 'high_confidence.csv', rows)
        errors = [{**r, **{f'ge_{int(t * 100)}': r['confidence'] >= t for t in HIGH_CONFIDENCE_THRESHOLDS}}
                  for r in scores if not r['correct'] and r['confidence'] >= min(HIGH_CONFIDENCE_THRESHOLDS)]
        # Preserve headers even when no high-confidence errors occur.
        with (output / 'high_confidence_errors.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[*scores[0], 'ge_80', 'ge_90', 'ge_95'])
            writer.writeheader()
            writer.writerows(errors)
        if not tables_only:
            plot_confidence(report, output)
        write_markdown(report, output, not tables_only)
        write_json(output / 'build.json', {'status': 'complete', 'artifacts_sha256': {
            p.name: file_digest(p) for p in sorted(output.iterdir()) if p.name != 'build.json'}})
    except Exception as error:
        write_json(output / 'build.json', {'status': 'failed', 'error_type': type(error).__name__})
        raise
    return output / 'report.md'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='.')
    parser.add_argument('--run-dir', default='outputs/development206-v1-pillow123/forced_choice')
    parser.add_argument('--output', required=True)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    parser.add_argument('--bootstrap-samples', type=int, default=5000)
    parser.add_argument('--tables-only', action='store_true')
    args = parser.parse_args()
    root = Path(args.root)
    print(make_confidence_report(root / args.run_dir, root, root / args.output,
                                 args.bootstrap_seed, args.bootstrap_samples, args.tables_only))


if __name__ == '__main__':
    main()
