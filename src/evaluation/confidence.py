"""Offline selection by self-reported confidence; never split a tied score block."""

import math

import numpy as np


HIGH_CONFIDENCE_THRESHOLDS = (0.80, 0.90, 0.95)


def validate_scores(records):
    if not records or len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('Scores require nonempty, unique question IDs within a condition')
    for r in records:
        c = r['confidence']
        if (r['valid'] is not True or r['abstain'] is not False
                or type(r['correct']) is not bool or not r['group_id']
                or type(c) not in (int, float) or not math.isfinite(c) or not 0 <= c <= 1):
            raise ValueError('This analysis requires every question to have a valid answer and finite confidence')


def threshold_point(records, threshold):
    """Risk is errors / retained; high-confidence error rate is errors / all N."""
    selected = [r for r in records if r['confidence'] >= threshold]
    errors = sum(not r['correct'] for r in selected)
    total_errors = sum(not r['correct'] for r in records)
    return {'threshold': threshold, 'n': len(records), 'n_retained': len(selected),
            'n_errors': errors, 'coverage': len(selected) / len(records),
            'risk': errors / len(selected) if selected else None,
            'high_confidence_error_rate': errors / len(records),
            'fraction_of_all_errors_retained': errors / total_errors if total_errors else None}


def risk_coverage(records):
    validate_scores(records)
    # Zero retained is an explicitly undefined risk, not a point (0, 0).
    return [{'threshold': None, 'n': len(records), 'n_retained': 0, 'n_errors': 0,
             'coverage': 0., 'risk': None, 'high_confidence_error_rate': 0.,
             'fraction_of_all_errors_retained': 0. if any(not r['correct'] for r in records) else None},
            *[threshold_point(records, c) for c in sorted({r['confidence'] for r in records}, reverse=True)]]


def correctness_auroc(records):
    """Probability a correct answer outranks an error, with half credit for ties."""
    good = [r['confidence'] for r in records if r['correct']]
    bad = [r['confidence'] for r in records if not r['correct']]
    if not good or not bad:
        return None
    return sum((a > b) + .5 * (a == b) for a in good for b in bad) / (len(good) * len(bad))


def _interval(values):
    values = values[np.isfinite(values)]
    bounds = [float(x) for x in np.percentile(values, [2.5, 97.5])] if len(values) else None
    return {'ci95': bounds, 'n_defined_bootstrap': len(values),
            'ci_status': ('undefined' if bounds is None else
                          'degenerate_descriptive_only' if bounds[0] == bounds[1] else 'pointwise_percentile')}


def bootstrap_thresholds(records, thresholds, seed=42, draws=5000):
    """Resample whole image groups, keeping question weights and fixed thresholds.

    Risk/fraction intervals omit undefined replicates, with their count exposed.
    These are pointwise intervals, not simultaneous bands or threshold validation.
    """
    validate_scores(records)
    if type(seed) is not int or seed < 0 or type(draws) is not int or draws < 2:
        raise ValueError('Invalid bootstrap seed or number of draws')
    groups = sorted({r['group_id'] for r in records})
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(groups), size=(draws, len(groups)))
    totals = np.array([sum(r['group_id'] == g for r in records) for g in groups])
    all_errors = np.array([sum(r['group_id'] == g and not r['correct'] for r in records) for g in groups])
    denominators = totals[sampled].sum(axis=1)
    error_totals = all_errors[sampled].sum(axis=1)
    result = []
    for t in thresholds:
        counts = np.array([sum(r['group_id'] == g and r['confidence'] >= t for r in records) for g in groups])
        errors = np.array([sum(r['group_id'] == g and r['confidence'] >= t and not r['correct'] for r in records)
                           for g in groups])
        kept, wrong = counts[sampled].sum(axis=1), errors[sampled].sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            values = {'coverage': kept / denominators, 'risk': wrong / kept,
                      'high_confidence_error_rate': wrong / denominators,
                      'fraction_of_all_errors_retained': wrong / error_totals}
        result.append({**threshold_point(records, t),
                       'uncertainty': {name: _interval(v) for name, v in values.items()}})
    return result


def analyze_confidence(records, seed=42, draws=5000):
    validate_scores(records)
    distribution = []
    for score in sorted({r['confidence'] for r in records}):
        rows = [r for r in records if r['confidence'] == score]
        distribution.append({'confidence': score, 'n_correct': sum(r['correct'] for r in rows),
                             'n_incorrect': sum(not r['correct'] for r in rows)})
    good, bad = ([r['confidence'] for r in records if r['correct'] == state] for state in (True, False))
    n = len(records)
    return {'summary': {'n': n, 'n_groups': len({r['group_id'] for r in records}),
                        'n_correct': len(good), 'n_errors': len(bad), 'full_risk': len(bad) / n,
                        'mean_confidence_correct': sum(good) / len(good) if good else None,
                        'mean_confidence_incorrect': sum(bad) / len(bad) if bad else None,
                        'correctness_auroc': correctness_auroc(records),
                        'n_unique_scores': len(distribution),
                        'largest_tie_block': max(d['n_correct'] + d['n_incorrect'] for d in distribution)},
            'high_confidence': bootstrap_thresholds(records, HIGH_CONFIDENCE_THRESHOLDS, seed, draws),
            'risk_coverage': risk_coverage(records), 'score_distribution': distribution}
