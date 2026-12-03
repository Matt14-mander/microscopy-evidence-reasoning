"""Known-answer tests for ties, selective-risk denominators and offline provenance."""

import json
import unittest

import numpy as np

from src.evaluation.confidence import (analyze_confidence, bootstrap_thresholds, correctness_auroc,
                                       risk_coverage, threshold_point)
from src.evaluation.confidence_report import make_confidence_report
from src.utils import file_digest, read_json
from tests import test_pilot_report


def records(scores=(.9, .9, .8, .2), correct=(True, False, True, False)):
    return [{'sample_id': str(i), 'group_id': 'a' if i < 2 else 'b', 'confidence': c,
             'correct': good, 'valid': True, 'abstain': False} for i, (c, good) in enumerate(zip(scores, correct))]


class ConfidenceTests(unittest.TestCase):
    def test_ties_not_split_zero_coverage_undefined_and_input_order_invariant(self):
        rows = records()
        points = risk_coverage(rows)
        self.assertEqual([p['n_retained'] for p in points], [0, 2, 3, 4])
        self.assertIsNone(points[0]['risk'])
        self.assertEqual(points[1]['risk'], .5)
        self.assertEqual(points[2]['risk'], 1 / 3)
        self.assertEqual(points[-1]['coverage'], 1)
        self.assertEqual(points, risk_coverage(list(reversed(rows))))

    def test_threshold_equality_and_three_error_denominators(self):
        p = threshold_point(records(), .8)
        self.assertEqual(p['n_retained'], 3)
        self.assertEqual(p['risk'], 1 / 3)
        self.assertEqual(p['high_confidence_error_rate'], 1 / 4)
        self.assertEqual(p['fraction_of_all_errors_retained'], 1 / 2)
        self.assertIsNone(threshold_point(records(), .95)['risk'])

    def test_auroc_ties_perfect_reversed_and_single_class(self):
        self.assertEqual(correctness_auroc(records()), .625)
        self.assertEqual(correctness_auroc(records((.5,) * 4)), .5)
        self.assertEqual(correctness_auroc(records((1, 0, 1, 0))), 1)
        self.assertEqual(correctness_auroc(records((0, 1, 0, 1))), 0)
        self.assertIsNone(correctness_auroc(records(correct=(True,) * 4)))

    def test_missing_invalid_duplicate_scores_rejected_instead_of_dropped(self):
        for changes in ({'confidence': None}, {'confidence': float('nan')}, {'confidence': 1.1},
                        {'confidence': True}, {'valid': False}, {'abstain': True}):
            rows = records()
            rows[0].update(changes)
            with self.assertRaises(ValueError):
                analyze_confidence(rows, draws=10)
        with self.assertRaises(ValueError):
            risk_coverage([records()[0]] * 2)
        with self.assertRaises(ValueError):
            risk_coverage([])

    def test_all_equal_and_zero_errors_have_explicit_boundaries(self):
        d = analyze_confidence(records((.8,) * 4, (True,) * 4), draws=50)
        self.assertEqual(len(d['risk_coverage']), 2)
        self.assertEqual(d['summary']['largest_tie_block'], 4)
        self.assertIsNone(d['summary']['mean_confidence_incorrect'])
        self.assertIsNone(d['high_confidence'][0]['fraction_of_all_errors_retained'])
        self.assertEqual(d['high_confidence'][0]['uncertainty']['risk']['ci_status'], 'degenerate_descriptive_only')
        self.assertEqual(d['high_confidence'][1]['uncertainty']['risk']['n_defined_bootstrap'], 0)

    def test_bootstrap_resamples_whole_unequal_groups_not_individual_questions(self):
        rows = records((.9, .9, .9, .1), (False, False, False, True))
        for r in rows[:3]:
            r['group_id'] = 'a'
        rows[3]['group_id'] = 'b'
        draws, seed = 500, 7
        p = bootstrap_thresholds(rows, [.8], seed, draws)[0]
        self.assertEqual(p['coverage'], .75)
        self.assertEqual(p['risk'], 1)
        sampled = np.random.default_rng(seed).integers(0, 2, size=(draws, 2))
        count_a = (sampled == 0).sum(axis=1)
        expected = 3 * count_a / (3 * count_a + 2 - count_a)
        self.assertEqual(p['uncertainty']['coverage']['ci95'], np.percentile(expected, [2.5, 97.5]).tolist())
        self.assertEqual(p['uncertainty']['risk']['n_defined_bootstrap'], int((count_a > 0).sum()))
        self.assertEqual([p], bootstrap_thresholds(list(reversed(rows)), [.8], seed, draws))

    def test_report_integrity_determinism_no_overwrite_and_no_inference(self):
        fixture = test_pilot_report.PilotReportTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        # Keep audited inputs; replace fixture output with complete valid scored responses.
        for row in fixture.records:
            row.update(valid=True, abstain=False, confidence=.8, predicted_index=0, correct=True,
                       error=None, error_kind=None,
                       raw=json.dumps({'answer': 'A', 'confidence': .8, 'abstain': False}))
        fixture.save_predictions()
        source_hash = file_digest(fixture.run / 'predictions.jsonl')
        outputs = [fixture.root / name for name in ('report-a', 'report-b')]
        for output in outputs:
            make_confidence_report(fixture.run, fixture.root, output, draws=50, tables_only=True)
        self.assertEqual({p.name: p.read_bytes() for p in outputs[0].iterdir()},
                         {p.name: p.read_bytes() for p in outputs[1].iterdir()})
        report = read_json(outputs[0] / 'report.json')
        self.assertEqual(report['sources']['predictions']['sha256'], source_hash)
        self.assertEqual(file_digest(fixture.run / 'predictions.jsonl'), source_hash)
        self.assertEqual(len((outputs[0] / 'high_confidence_errors.csv').read_text().splitlines()), 1)
        with self.assertRaises(FileExistsError):
            make_confidence_report(fixture.run, fixture.root, outputs[0], draws=50, tables_only=True)
        fixture.records[0]['correct'] = False
        fixture.save_predictions()
        with self.assertRaisesRegex(ValueError, 'correctness flag'):
            make_confidence_report(fixture.run, fixture.root, fixture.root / 'tampered', draws=50, tables_only=True)


if __name__ == '__main__':
    unittest.main()
