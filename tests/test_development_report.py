"""Expansion cohorts must partition dev data and share unchanged experimental inputs."""

import copy
import json
import unittest

from tests import test_pilot_report
from src.evaluation.development_report import analyze_expansion, make_expansion_report
from src.evaluation.input_audit import check_reference_audit
from src.utils import digest, file_digest, read_json, write_json


class DevelopmentReportTests(unittest.TestCase):
    def setUp(self):
        fixture = test_pilot_report.PilotReportTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root, self.run = fixture.root, fixture.run
        self.records = fixture.records
        selection = read_json(self.root / 'selection.json')
        split = read_json(self.root / 'split.json')
        selection['samples'] = [{'sample_id': sid, 'task': 'perception' if int(sid) % 2 else 'hypothesis_gen',
                                 'n_images': 1 + int(sid) % 2, 'group_id': split['group_assignments'][sid]}
                                for sid in selection['sample_ids']]
        selection['selection_id'] = digest({k: v for k, v in selection.items() if k != 'selection_id'})
        write_json(self.root / 'selection.json', selection)
        current = read_json(self.run / 'manifest.json')
        current['selection_id'] = selection['selection_id']
        audit = read_json(self.root / 'audit.json')
        audit['identity']['selection_id'] = selection['selection_id']
        write_json(self.root / 'audit.json', audit)
        current['input_audit_sha256'] = file_digest(self.root / 'audit.json')
        write_json(self.run / 'manifest.json', current)

        self.previous = self.root / 'previous'
        self.previous.mkdir()
        original = copy.deepcopy(selection)
        original['sample_ids'] = ['0', '2']
        original['samples'] = [r for r in selection['samples'] if r['sample_id'] in original['sample_ids']]
        original['selection_id'] = digest({k: v for k, v in original.items() if k != 'selection_id'})
        write_json(self.root / 'original.json', original)
        audit['identity']['selection_id'] = original['selection_id']
        audit['cases'] = {k: v for k, v in audit['cases'].items() if k in original['sample_ids']}
        write_json(self.root / 'original-audit.json', audit)
        old = copy.deepcopy(current)
        old.update(sample_ids=original['sample_ids'], selection_id=original['selection_id'],
                   input_audit_sha256=file_digest(self.root / 'original-audit.json'))
        old['config']['data']['sample_manifest'] = 'original.json'
        old['config']['input_audit'] = 'original-audit.json'
        write_json(self.previous / 'manifest.json', old)
        self.previous_records = [r for r in self.records if r['sample_id'] in original['sample_ids']]
        self.save_previous()

    def save_previous(self):
        (self.previous / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in self.previous_records), encoding='utf-8')

    def analyze(self):
        return analyze_expansion(self.run, self.previous, self.root, n_bootstrap=100)

    def test_cohorts_cover_full_dev_with_shared_groups_and_weighted_counts(self):
        report, details = self.analyze()
        cohorts = report['cohorts']
        self.assertEqual(cohorts['original']['sample_ids'], ['0', '2'])
        self.assertEqual(cohorts['added']['sample_ids'], ['1', '3'])
        self.assertEqual(cohorts['full']['n_questions'], 4)
        self.assertEqual(cohorts['full']['n_groups'], 3)
        self.assertEqual(report['shared_groups_original_added'], 1)
        for condition in ('baseline', 'text_only', 'blur', 'resolution'):
            self.assertEqual(cohorts['original']['summary'][condition]['n_correct']
                             + cohorts['added']['summary'][condition]['n_correct'],
                             cohorts['full']['summary'][condition]['n_correct'])
            self.assertEqual(report['rerun_comparison'][condition]['answer_or_status_changed'], 0)
        self.assertEqual(len(details), 8)

    def test_changed_answers_are_reported_not_replaced(self):
        row = self.previous_records[0]
        row.update(predicted_index=1, correct=False,
                   raw=json.dumps({'answer': 'B', 'confidence': .8, 'abstain': False}))
        self.save_previous()
        report, _ = self.analyze()
        self.assertEqual(report['rerun_comparison']['baseline']['correctness_changed'], 1)
        self.assertEqual(report['rerun_comparison']['baseline']['previous_correct'], 0)
        self.assertEqual(report['rerun_comparison']['baseline']['current_correct'], 1)
        self.assertEqual(report['cohorts']['full']['summary']['baseline']['n_correct'], 2)

    def test_changed_generation_settings_and_prompt_rejected(self):
        path = self.previous / 'manifest.json'
        old = read_json(path)
        altered = copy.deepcopy(old)
        altered['config']['inference']['max_new_tokens'] += 1
        write_json(path, altered)
        with self.assertRaisesRegex(ValueError, 'Experiment setting changed: inference'):
            self.analyze()
        write_json(path, old)
        for row in self.previous_records:
            if row['sample_id'] == '0':
                row['prompt_sha256'] = 'changed'
                row['telemetry']['prompt_sha256'] = 'changed'
        self.save_previous()
        with self.assertRaisesRegex(ValueError, 'Repeated request prompt_sha256 mismatch'):
            self.analyze()

    def test_partial_expansion_rejected(self):
        # The old subset is a valid pilot, but it is not the whole locked dev partition.
        with self.assertRaisesRegex(ValueError, 'complete locked dev partition'):
            analyze_expansion(self.previous, self.previous, self.root, n_bootstrap=10)

    def test_reference_audit_rejects_environment_or_shared_tensor_drift(self):
        current = read_json(self.root / 'audit.json')
        reference = read_json(self.root / 'original-audit.json')
        for audit in (current, reference):
            for cases in audit['cases'].values():
                for case in cases.values():
                    case['study'] = {'source': 'same'}
        write_json(self.root / 'original-audit.json', reference)
        config = {'reference_input_audit': 'original-audit.json'}
        self.assertEqual(check_reference_audit(config, current, self.root)['shared_cases_verified'], 8)
        bad = copy.deepcopy(current)
        bad['processor']['fingerprint'] = 'different-library-version'
        with self.assertRaisesRegex(ValueError, 'Reference processor fingerprint differs'):
            check_reference_audit(config, bad, self.root, check_cases=False)
        bad = copy.deepcopy(current)
        bad['cases']['0']['baseline']['tensor_hashes'] = ['changed']
        with self.assertRaisesRegex(ValueError, 'Reference actual input differs'):
            check_reference_audit(config, bad, self.root)
        bad = copy.deepcopy(current)
        del bad['cases']['0']
        with self.assertRaisesRegex(ValueError, 'Reference actual input differs'):
            check_reference_audit(config, bad, self.root)

    def test_report_rebuild_preserves_sources_and_is_deterministic(self):
        checksum = file_digest(self.run / 'predictions.jsonl')
        a, b = self.root / 'report-a', self.root / 'report-b'
        for output in (a, b):
            make_expansion_report(self.run, self.previous, self.root, output, n_bootstrap=100, tables_only=True)
        self.assertEqual(file_digest(self.run / 'predictions.jsonl'), checksum)
        for path in a.rglob('*'):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (b / path.relative_to(a)).read_bytes())
        self.assertEqual(read_json(a / 'build.json')['status'], 'complete')
        self.assertEqual(read_json(a / 'full/build.json')['status'], 'complete')
        with self.assertRaises(FileExistsError):
            make_expansion_report(self.run, self.previous, self.root, a, tables_only=True)


if __name__ == '__main__':
    unittest.main()
