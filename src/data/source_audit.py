"""Reconcile pinned public source metadata without changing historical data or splits."""

import argparse
import copy
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

from src.utils import digest, file_digest, read_json, write_json


def source_identifiers(text, aliases):
    """Merge exact bibliographic identities, never license text or contributor IDs."""
    text = unquote(text or '')
    keys = set()
    for value in re.findall(r'10\.\d{4,9}/[^\s<>"\']+', text, re.I):
        value = re.split(r'[?#]', value)[0].rstrip('.,;:)')
        value = re.sub(r'v\d+(?:\.(?:full|article-info))?(?:\.pdf)?$', '', value) if value.startswith('10.1101/') else value
        # Publisher URLs may have /full after a DOI; DOI itself need not have two segments.
        value = re.sub(r'/(?:full|abstract|pdf)$', '', value)
        keys.add('doi:' + value.lower())
    for value in re.findall(r'nature\.com/articles/([\w-]+)', text, re.I):
        keys.add('doi:10.1038/' + value.lower())
    for value in re.findall(r'PMC\d+', text, re.I):
        keys.add('pmc:' + value.upper())
    for value in re.findall(r'jci\.org/articles/view/(\d+)', text, re.I):
        keys.add('jci:' + value)
    for value in re.findall(r'mdpi\.com/(\d{4}-\d{4}/\d+/\d+/\d+)', text, re.I):
        keys.add('mdpi:' + value)
    for value in re.findall(r'zenodo\.org/records/(\d+)', text, re.I):
        keys.add('zenodo:' + value)
    canonical = sorted({aliases[k]['canonical'] if k in aliases else k for k in keys})
    if any(k.startswith('doi:') for k in canonical):
        status = 'paper_identifier'
    elif canonical:
        status = 'identifier_needs_alias_review'
    elif re.search(r'proteinatlas|human protein atlas|\bHPA\b', text, re.I):
        status = 'atlas_without_verified_specimen_identity'
    elif 'gtexportal' in text.lower():
        status = 'gtex_specimens_need_review'
    elif 'Question writer owns' in text:
        status = 'contributor_owned_experiment_unspecified'
    elif not text.strip():
        status = 'missing_source'
    else:
        status = 'unresolved_source'
    return canonical, status


def reconcile(records, previous, aliases):
    """Union old image groups with shared source IDs; quarantine dev-linked/unknown test."""
    ids = set(previous['group_assignments'])
    if len(records) != len(ids) or {r['sample_id'] for r in records} != ids:
        raise ValueError('Source metadata must cover every original sample exactly once')
    if previous['split_id'] != digest({k: v for k, v in previous.items() if k != 'split_id'}):
        raise ValueError('Invalid historical split')
    parent = {sid: sid for sid in ids}

    def find(sid):
        while parent[sid] != sid:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid

    owners, normalized = {}, []
    for r in sorted(records, key=lambda r: r['sample_id']):
        keys, status = source_identifiers(r['images_source'], aliases)
        row = {**r, 'source_ids': keys, 'source_status': status,
               'legacy_image_group': previous['group_assignments'][r['sample_id']]}
        normalized.append(row)
        for key in ['image:' + row['legacy_image_group'], *keys]:
            if key in owners:
                parent[find(r['sample_id'])] = find(owners[key])
            else:
                owners[key] = r['sample_id']
    groups = defaultdict(list)
    for r in normalized:
        groups[find(r['sample_id'])].append(r)
    dev = set(previous['partitions']['dev']['sample_ids'])
    old_test = set(previous['partitions']['test']['sample_ids'])
    if dev & old_test or dev | old_test != ids:
        raise ValueError('Historical partition boundary is incomplete')
    assigned, decisions, group_rows = {}, [], []
    for members in sorted(groups.values(), key=lambda rs: sorted(r['sample_id'] for r in rs)):
        members.sort(key=lambda r: r['sample_id'])
        group_id = digest(['source-group-v1', [r['sample_id'] for r in members]])
        touches_dev = any(r['sample_id'] in dev for r in members)
        unresolved = any(r['source_status'] != 'paper_identifier' for r in members)
        for r in members:
            sid = r['sample_id']
            assigned[sid] = group_id
            partition = 'dev' if sid in dev else 'excluded' if touches_dev or unresolved else 'test'
            reason = ('historical_development_preserved' if sid in dev else
                      'source_component_touches_development' if touches_dev else
                      'unresolved_source_in_component' if unresolved else 'eligible_paper_group')
            decisions.append({**r, 'source_group': group_id, 'partition': partition, 'reason': reason})
        group_rows.append({'source_group': group_id, 'sample_ids': [r['sample_id'] for r in members],
                           'source_ids': sorted({k for r in members for k in r['source_ids']}),
                           'legacy_image_groups': sorted({r['legacy_image_group'] for r in members}),
                           'touches_development': touches_dev, 'has_unresolved_source': unresolved})
    decisions.sort(key=lambda r: r['sample_id'])
    split = {'schema_version': 2, 'data_sha256': previous['data_sha256'],
             'source': previous.get('source'), 'previous_split_id': previous['split_id'],
             'grouping_rule': 'transitive union of historical image/RGB groups and canonical public source identifiers',
             'selection_policy': 'preserve all dev; exclude dev-linked or unresolved test components; no outcome access',
             'group_assignments': assigned, 'image_files': copy.deepcopy(previous.get('image_files', [])),
             'partitions': {}}
    for p in ('dev', 'test', 'excluded'):
        rows = [r for r in decisions if r['partition'] == p]
        split['partitions'][p] = {'sample_ids': [r['sample_id'] for r in rows],
                                  'group_ids': sorted({r['source_group'] for r in rows})}
    split['validation'] = {'dev_test_sample_overlap': len(set(split['partitions']['dev']['sample_ids']) & set(split['partitions']['test']['sample_ids'])),
                            'dev_test_source_group_overlap': len(set(split['partitions']['dev']['group_ids']) & set(split['partitions']['test']['group_ids']))}
    split['split_id'] = digest(split)
    report = {'schema': 'source-audit-1', 'status': 'complete_with_unresolved_sources',
              'scope': 'public metadata reconciliation; no biological annotation or image-to-figure verification',
              'summary': {'n_samples': len(records), 'n_source_components': len(groups),
                          'n_components_merging_image_groups': sum(len(g['legacy_image_groups']) > 1 for g in group_rows),
                          'source_status_counts': dict(sorted(Counter(r['source_status'] for r in decisions).items())),
                          'decision_counts': dict(sorted(Counter(r['reason'] for r in decisions).items())),
                          'partitions': {p: {'n_questions': len(v['sample_ids']), 'n_groups': len(v['group_ids'])}
                                         for p, v in split['partitions'].items()}},
              'groups': group_rows, 'samples': decisions, 'split_id': split['split_id']}
    return report, split


def read_pinned_metadata(snapshot, data_path, revision):
    import pyarrow.parquet as pq
    snapshot = Path(snapshot)
    if snapshot.name != revision:
        raise ValueError('Snapshot directory must match pinned revision')
    shards = sorted((snapshot / 'data').glob('test-*.parquet'))
    if not shards:
        raise ValueError('No pinned official test shards')
    canonical = {r['id']: r for r in (json.loads(line) for line in Path(data_path).read_text(encoding='utf-8').splitlines())}
    rows = []
    for shard in shards:
        columns = ['key_question', 'key_image', 'question', 'choices', 'images_source', 'key_person']
        for row in pq.read_table(shard, columns=columns).to_pylist():
            sid = str(row['key_question'])
            saved = canonical.get(sid)
            if saved is None or any((saved['question'] != row['question'], saved['choices'] != row['choices'],
                                     saved['metadata']['key_image'] != row['key_image'])):
                raise ValueError(f'Pinned metadata alignment failed for {sid}')
            rows.append({'sample_id': sid, 'key_image': str(row['key_image']),
                         'images_source': row['images_source'], 'contributor_id': row['key_person']})
    return rows, {str(p.relative_to(snapshot)): file_digest(p) for p in shards}


def build_audit(snapshot, data_path, split_path, alias_path, output, revision):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    previous = read_json(split_path)
    if file_digest(data_path) != previous['data_sha256']:
        raise ValueError('Dataset differs from historical split')
    rows, shard_hashes = read_pinned_metadata(snapshot, data_path, revision)
    report, split = reconcile(rows, previous, read_json(alias_path)['aliases'])
    report['provenance'] = {'dataset_revision': revision, 'parquet_sha256': shard_hashes,
                            'data_sha256': file_digest(data_path), 'previous_split_sha256': file_digest(split_path),
                            'aliases_sha256': file_digest(alias_path), 'code_sha256': file_digest(__file__)}
    split['source_audit_evidence_sha256'] = digest(report['provenance'])
    split['split_id'] = digest({k: v for k, v in split.items() if k != 'split_id'})
    report['split_id'] = split['split_id']
    output.mkdir(parents=True)
    write_json(output / 'source_audit.json', report)
    write_json(output / 'split.json', split)
    with (output / 'sample_sources.csv').open('w', encoding='utf-8-sig', newline='') as f:
        fields = list(report['samples'][0])
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        writer.writerows({**r, 'source_ids': '|'.join(r['source_ids'])} for r in report['samples'])
    # Empty decisions remain empty: this is a human review queue, not inferred experimental identity.
    unresolved = [r for r in report['samples'] if r['source_status'] != 'paper_identifier']
    keys = sorted({r['key_image'] for r in unresolved}, key=int)
    with (output / 'unresolved_review.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['key_image', 'status', 'source_text', 'verified_source_id', 'evidence_url', 'reviewer'])
        writer.writeheader()
        for key in keys:
            row = next(r for r in unresolved if r['key_image'] == key)
            writer.writerow({'key_image': key, 'status': row['source_status'], 'source_text': row['images_source']})
    write_json(output / 'build.json', {'status': 'complete', 'artifacts_sha256': {
        p.name: file_digest(p) for p in sorted(output.iterdir()) if p.name != 'build.json'}})
    return report


def rebase_selection(selection, split):
    """Keep the historical label-blind 50 IDs; only replace their grouping boundary."""
    if selection['selection_id'] != digest({k: v for k, v in selection.items() if k != 'selection_id'}):
        raise ValueError('Invalid original selection')
    if (selection['split_id'] != split['previous_split_id']
            or selection['data_sha256'] != split['data_sha256']
            or not set(selection['sample_ids']) <= set(split['partitions']['dev']['sample_ids'])):
        raise ValueError('Selection cannot be rebased onto this source split')
    result = copy.deepcopy(selection)
    result['previous_selection_id'] = selection['selection_id']
    result['algorithm'] = 'unchanged historical pilot IDs, rebased onto source-aware grouping'
    result['split_id'] = split['split_id']
    for row in result['samples']:
        row['group_id'] = split['group_assignments'][row['sample_id']]
    result['summary']['n_groups'] = len({r['group_id'] for r in result['samples']})
    result['selection_id'] = digest({k: v for k, v in result.items() if k != 'selection_id'})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--revision', default='744d656b41f2d9f9bf8f229283271bd67ee782fd')
    parser.add_argument('--data', default='data/microvqa/samples.jsonl')
    parser.add_argument('--split', default='configs/splits/microvqa-v1.json')
    parser.add_argument('--aliases', default='configs/sources/microvqa-aliases-v1.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(build_audit(args.snapshot, args.data, args.split, args.aliases, args.output, args.revision)['summary'], indent=2))


if __name__ == '__main__':
    main()
