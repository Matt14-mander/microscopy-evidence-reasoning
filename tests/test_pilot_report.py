"""Offline report tests: scientific denominators, integrity and reproducibility."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import load_config
from src.evaluation.pilot_report import CONDITIONS, analyze_pilot, compare_conditions, make_pilot_report
from src.models.parsing import parse_prediction
from src.models.protocols import resolve_protocol
from src.utils import digest, file_digest, read_json, write_json


REPO = Path(__file__).resolve().parents[1]


class PilotReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / 'run'
        self.run.mkdir()
        config = load_config(REPO / 'configs/experiments/pilot.json')
        config['data'].update(sample_manifest='selection.json', split_manifest='split.json')
        config['input_audit'] = 'audit.json'
        ids = ['0', '1', '2', '3']
        groups = {'0': 'g0', '1': 'g0', '2': 'g1', '3': 'g2', 'test': 'g3'}
        split = {'data_sha256': 'data', 'group_assignments': groups,
                 'partitions': {'dev': {'sample_ids': ids, 'group_ids': ['g0', 'g1', 'g2']},
                                'test': {'sample_ids': ['test'], 'group_ids': ['g3']}}}
        split['split_id'] = digest(split)
        selection = {'sample_ids': ids, 'partition': 'dev', 'split_id': split['split_id'], 'data_sha256': 'data'}
        selection['selection_id'] = digest(selection)
        write_json(self.root / 'selection.json', selection)
        write_json(self.root / 'split.json', split)
        protocol = resolve_protocol(config['protocol'])
        audit = {'status': 'passed', 'failures': [], 'processor': {'fingerprint': 'processor'},
                 'summary': {'n_questions': 4}, 'cases': {},
                 'identity': {**{k: selection[k] for k in ('selection_id', 'split_id', 'data_sha256')},
                              **{k: config[k] for k in ('model', 'study_preprocessing', 'conditions', 'seed')}}}
        # One transition each direction, a wrong->wrong option change, and an invalid output.
        answers = {'baseline': ['A', 'B', 'C', 'A'], 'text_only': ['B', 'A', 'D', None],
                   'blur': ['A', 'B', 'C', 'A'], 'resolution': ['A', 'B', 'D', 'A']}
        self.records = []
        for sid in ids:
            audit['cases'][sid] = {}
            for condition in CONDITIONS:
                letter = answers[condition][int(sid)]
                confidence = None if sid == '1' else .8
                raw = 'invalid json' if letter is None else json.dumps({'answer': letter, 'confidence': confidence, 'abstain': False})
                pred = parse_prediction(raw, 4, config['protocol'])
                image_hashes = [] if condition == 'text_only' else [f'{sid}-{condition}']
                grids = [] if condition == 'text_only' else [[1, 16, 16]]
                tensor_hashes = [] if condition == 'text_only' else [f'tensor-{sid}-{condition}']
                audit['cases'][sid][condition] = {'image_hashes': image_hashes, 'grids': grids, 'tensor_hashes': tensor_hashes}
                telemetry = {'image_hashes': image_hashes, 'image_grid_thw': grids,
                             'images': [{'pixel_values_sha256': h} for h in tensor_hashes],
                             'processor_fingerprint': 'processor', 'status': 'ok', 'stage': 'complete',
                             'sample_id': sid, 'prompt_sha256': f'prompt-{sid}', 'seconds': 2.,
                             'peak_allocated_bytes': 2**30, 'peak_reserved_bytes': 2 * 2**30,
                             'hit_token_limit': False}
                self.records.append({'sample_id': sid, 'condition': condition, 'group_id': groups[sid],
                                     'answer_index': 0, 'predicted_index': pred.answer_index,
                                     'confidence': pred.confidence, 'valid': pred.valid, 'abstain': pred.abstain,
                                     'error': pred.error, 'error_kind': pred.error_kind,
                                     'correct': pred.valid and pred.answer_index == 0, 'raw': raw,
                                     'telemetry': telemetry, 'prompt_sha256': f'prompt-{sid}', **protocol})
        write_json(self.root / 'audit.json', audit)
        self.manifest = {'status': 'complete', 'pairing_complete': True, 'is_mock': False,
                         'contains_synthetic_data': False, 'partition': 'dev', 'config': config,
                         'protocol': protocol, 'sample_ids': ids, 'input_audit_sha256': file_digest(self.root / 'audit.json'),
                         'model_load': {'processor': audit['processor'], 'load_seconds': 1.},
                         'dataset_source': {'dataset': 'test fixture'}, 'started_at': '2026-10-29T00:00:00Z',
                         'finished_at': '2026-10-29T00:01:00Z', 'code_sha256': 'inference-code',
                         'git_commit': 'inference-commit', 'git_status': 'dirty', 'cache_hits': 0, 'cache_misses': 16,
                         **{k: selection[k] for k in ('selection_id', 'split_id', 'data_sha256')}}
        write_json(self.run / 'manifest.json', self.manifest)
        self.save_predictions()

    def save_predictions(self):
        (self.run / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in self.records), encoding='utf-8')

    def analyze(self):
        return analyze_pilot(self.run, self.root, seed=42, n_bootstrap=100)

    def test_recomputes_counts_denominators_and_transitions_from_predictions(self):
        write_json(self.run / 'metrics.json', {'baseline': {'accuracy': 1}})
        report, transitions = self.analyze()
        self.assertEqual(report['summary']['baseline']['accuracy'], .5)
        self.assertEqual(report['summary']['text_only']['accuracy'], .25)
        self.assertEqual(report['summary']['text_only']['n_invalid'], 1)
        self.assertEqual(report['summary']['text_only']['n_confidence'], 2)
        self.assertEqual(report['summary']['baseline']['n_groups'], 3)
        p = report['comparisons']['text_only']
        self.assertEqual(p['baseline_minus_condition_pp'], 25)
        self.assertEqual([p[k] for k in ('both_correct', 'baseline_only_correct', 'condition_only_correct', 'both_incorrect')], [0, 2, 1, 1])
        self.assertEqual(p['n_answer_changed'], 3)
        self.assertEqual(p['n_both_answered'], 3)
        self.assertEqual(len(transitions), 12)

    def test_unchanged_correctness_is_not_unchanged_answer_or_equivalence(self):
        report, _ = self.analyze()
        p = report['comparisons']['resolution']
        self.assertEqual(p['baseline_minus_condition_pp'], 0.)
        self.assertEqual(p['raw_bootstrap_ci95_pp'], [0., 0.])
        self.assertIsNone(p['ci95_pp'])
        self.assertIn('degenerate', p['ci_status'])
        self.assertEqual(p['n_answer_changed'], 1)

    def test_sign_direction_reverses_interval_and_input_order_is_irrelevant(self):
        baseline = [r for r in self.records if r['condition'] == 'baseline']
        other = [r for r in self.records if r['condition'] == 'text_only']
        forward, details = compare_conditions(baseline, other, 3, 200)
        reverse, _ = compare_conditions(other, baseline, 3, 200)
        self.assertEqual(forward['baseline_minus_condition_pp'], -reverse['baseline_minus_condition_pp'])
        self.assertEqual(forward['ci95_pp'], [-x for x in reversed(reverse['ci95_pp'])])
        self.assertEqual((forward, details), compare_conditions(baseline[::-1], other[::-1], 3, 200))

    def test_incomplete_duplicate_and_inconsistent_predictions_rejected(self):
        original = copy.deepcopy(self.records)
        mutations = [lambda rows: rows.pop(), lambda rows: rows.append(copy.deepcopy(rows[0])),
                     lambda rows: rows[0].update(group_id='wrong'),
                     lambda rows: rows[0].update(correct=False),
                     lambda rows: rows[0].update(confidence=.1),
                     lambda rows: rows[0].update(protocol_id='allow_abstain@1.0'),
                     lambda rows: rows[0]['telemetry'].update(image_hashes=['wrong']),
                     lambda rows: rows[1].update(answer_index=1),
                     lambda rows: rows[0].update(sample_id='test')]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                self.records = copy.deepcopy(original)
                mutation(self.records)
                self.save_predictions()
                with self.assertRaises(ValueError):
                    self.analyze()

    def test_failed_mock_test_partition_and_bad_lock_rejected(self):
        for changes in ({'status': 'failed'}, {'is_mock': True}, {'contains_synthetic_data': True},
                        {'partition': 'test'}, {'selection_id': 'wrong'}, {'input_audit_sha256': 'wrong'}):
            with self.subTest(changes=changes):
                write_json(self.run / 'manifest.json', {**self.manifest, **changes})
                with self.assertRaises(ValueError):
                    self.analyze()
        write_json(self.run / 'manifest.json', self.manifest)
        split = read_json(self.root / 'split.json')
        split['data_sha256'] = 'changed'
        write_json(self.root / 'split.json', split)
        with self.assertRaisesRegex(ValueError, 'split_id'):
            self.analyze()

    def test_tables_rebuild_deterministically_preserve_sources_and_refuse_overwrite(self):
        before = {p.name: file_digest(p) for p in self.run.iterdir()}
        a, b = self.root / 'report-a', self.root / 'report-b'
        with patch('src.evaluation.pilot_report.plot_report') as plot:
            for output in (a, b):
                make_pilot_report(self.run, output, self.root, n_bootstrap=100, tables_only=True)
            plot.assert_not_called()
        for name in ('report.json', 'summary.csv', 'paired.csv', 'transitions.csv', 'report.md', 'build.json'):
            self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
        self.assertEqual(before, {p.name: file_digest(p) for p in self.run.iterdir()})
        build = read_json(a / 'build.json')
        self.assertEqual(build['status'], 'complete')
        for name, checksum in build['artifacts_sha256'].items():
            self.assertEqual(file_digest(a / name), checksum)
        with self.assertRaises(FileExistsError):
            make_pilot_report(self.run, a, self.root, tables_only=True)
        self.assertIn('不能推断等效', (a / 'report.md').read_text(encoding='utf-8'))

    def test_plot_failure_does_not_leave_a_completed_report(self):
        output = self.root / 'failed-report'
        with patch('src.evaluation.pilot_report.plot_report', side_effect=RuntimeError('plot failed')):
            with self.assertRaises(RuntimeError):
                make_pilot_report(self.run, output, self.root, n_bootstrap=10)
        self.assertEqual(read_json(output / 'build.json')['status'], 'failed')
        self.assertFalse((output / 'report.md').exists())


if __name__ == '__main__':
    unittest.main()
