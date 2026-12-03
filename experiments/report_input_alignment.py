"""Export compact, reproducible source/input evidence without model outcomes."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.utils import file_digest, read_json, write_json


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def export(source_dir, input_dir, data_path, output):
    source_dir, input_dir, output = map(Path, (source_dir, input_dir, output))
    if output.exists():
        raise FileExistsError(output)
    for directory in (source_dir, input_dir):
        for relative, expected in read_json(directory / 'build.json')['artifacts_sha256'].items():
            if file_digest(directory / relative) != expected:
                raise ValueError(f'Audit artifact changed: {directory / relative}')
    source = read_json(source_dir / 'source_audit.json')
    audit = read_json(input_dir / 'audit.json')
    if source['split_id'] != audit['identity']['split_id'] or file_digest(data_path) != audit['identity']['data_sha256']:
        raise ValueError('Source/input audit boundary differs')
    if audit['technical_status'] != 'passed':
        raise ValueError('Input audit has technical failures')
    rows = []
    for image in audit['images']:
        for pair, metric in image['comparisons'].items():
            rows.append({'sample_id': image['sample_id'], 'source_group': image['source_group'],
                         'image_index': image['image_index'], 'comparison': pair,
                         'rgb_mae_0_255': metric['rgb_mae_0_1'] * 255, **metric})
    pairs = list(audit['images'][0]['comparisons'])
    summaries = []
    for pair in pairs:
        items = [r for r in rows if r['comparison'] == pair]
        values = [r['rgb_mae_0_255'] for r in items]
        summaries.append({'comparison': pair, 'n_image_references': len(items),
                          'mae_0_255_min': min(values), 'mae_0_255_median': float(np.median(values)),
                          'mae_0_255_max': max(values), 'n_mae_below_1': sum(v < 1 for v in values),
                          'n_tensor_changed': sum(r['tensor_changed'] for r in items),
                          'n_rounded_rgb_changed': sum(r['rounded_rgb_changed'] for r in items)})
    data = {r['id']: r for r in (json.loads(line) for line in Path(data_path).read_text(encoding='utf-8').splitlines())}
    composition = []
    for partition in ('dev', 'test', 'excluded'):
        counts = Counter(data[r['sample_id']]['metadata']['task_str'] for r in source['samples'] if r['partition'] == partition)
        composition.extend({'partition': partition, 'task': task, 'n_questions': n} for task, n in sorted(counts.items()))
    tokens = [c['visual_tokens'] for cases in audit['cases'].values() for n, c in cases.items() if n == 'baseline']
    per_image_tokens = [e['visual_tokens'] for cases in audit['cases'].values() for e in cases['baseline']['grid_report']]
    summary = {'schema': 'proposal-alignment-report-1', 'source': source['summary'], 'input': audit['summary'],
               'processor_fingerprint': audit['processor']['fingerprint'], 'technical_status': audit['technical_status'],
               'status': audit['status'], 'human_review': audit['human_review'], 'comparisons': summaries,
               'visual_tokens_per_image_min_max': [min(per_image_tokens), max(per_image_tokens)],
               'visual_tokens_per_question_min_max': [min(tokens), max(tokens)],
               'selection_id': audit['identity']['selection_id'], 'split_id': source['split_id'],
               'source_audit_provenance': source['provenance'], 'input_provenance': audit['provenance'],
               'audit_sha256': {'source': file_digest(source_dir / 'source_audit.json'), 'input': file_digest(input_dir / 'audit.json')},
               'scope': 'development input audit; source-identified candidate subset; no prediction outcomes or human acceptance inferred'}
    output.mkdir(parents=True)
    write_json(output / 'summary.json', summary)
    write_csv(output / 'comparisons.csv', rows)
    write_csv(output / 'comparison_summary.csv', summaries)
    write_csv(output / 'source_partition_tasks.csv', composition)
    write_csv(output / 'source_decisions.csv', [{k: '|'.join(r[k]) if k == 'source_ids' else r[k] for k in (
        'sample_id', 'key_image', 'legacy_image_group', 'source_group', 'source_ids', 'source_status', 'partition', 'reason')}
        for r in source['samples']])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.boxplot([[r['rgb_mae_0_255'] for r in rows if r['comparison'] == p] for p in pairs],
               tick_labels=['O-Bw', 'O-Bs', 'O-Dw', 'O-Ds', 'Bw-Bs', 'Dw-Ds'], showfliers=True)
    ax.axhline(1, color='gray', linestyle='--', label='1/255 diagnostic (not human visibility)')
    ax.set_ylabel('Actual processor RGB mean absolute difference (0-255)')
    ax.set_title('50 development questions / 90 image references; numerical differences only')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'actual_input_differences.png', dpi=160)
    fig.savefig(output / 'actual_input_differences.pdf')
    plt.close(fig)
    write_json(output / 'build.json', {'report_code_sha256': file_digest(__file__), 'artifacts_sha256': {
        p.name: file_digest(p) for p in sorted(output.iterdir()) if p.name != 'build.json'}})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='outputs/source-audit/microvqa-source-v1-final')
    parser.add_argument('--inputs', default='outputs/input-audit/proposal50-v1')
    parser.add_argument('--data', default='data/microvqa/samples.jsonl')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = export(args.source, args.inputs, args.data, args.output)
    print(json.dumps({'status': result['status'], 'comparisons': result['comparisons']}, indent=2))


if __name__ == '__main__':
    main()
