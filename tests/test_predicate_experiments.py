"""Fold-specific feature values and unique evaluation plans, without training."""
import unittest

import numpy as np

from sts.predicate_experiments import (ADDITIONS, BASELINE, candidate_matrix,
                                       diagnostic_plans)
from sts.select_features import HGB_PARAMS


class PredicateExperimentsTests(unittest.TestCase):
    def test_fold_values_replace_cached_features_without_reordering_baseline(self):
        original_names = ['original_alpha', 'content_coverage_min',
                          'original_beta', 'contextual_number_overlap']
        cached = np.array([[10., 990., 20., 880.], [11., 991., 21., 881.]])
        before = cached.copy()
        baseline = ['original_beta', 'content_coverage_min',
                    'original_alpha', 'contextual_number_overlap']
        # Columns are A/C/N, followed separately by P/L. Cached C/N deliberately
        # disagree with the values belonging to the current training fold.
        fold_alignment = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        predicates = np.array([[0.7, 0.0], [0.8, 1.0]])

        matrix = candidate_matrix(cached, original_names, baseline,
                                  fold_alignment, predicates)

        expected = np.array([[20., 0.2, 10., 0.3, 0.1, 0.7, 0.0],
                             [21., 0.5, 11., 0.6, 0.4, 0.8, 1.0]])
        np.testing.assert_allclose(matrix, expected)
        np.testing.assert_array_equal(cached, before)

    def test_baseline_selected_with_identical_tuning_is_evaluated_once(self):
        baseline = ['existing_metric', 'content_coverage_min', 'contextual_number_overlap']

        plans = diagnostic_plans(baseline, BASELINE, baseline.copy(), HGB_PARAMS.copy())

        self.assertEqual(len(plans), 2)  # Baseline and the distinct all-five model.
        selected = [plan for plan in plans if plan['selected']]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]['columns'], baseline)
        self.assertEqual(set(selected[0]['roles']),
                         {'baseline', 'selected_fixed', 'selected_tuned'})
        self.assertEqual(sum('all_five' in plan['roles'] for plan in plans), 1)

    def test_selected_all_five_retains_both_roles_in_one_evaluation(self):
        baseline = ['existing_metric', 'content_coverage_min', 'contextual_number_overlap']
        all_five = baseline + ADDITIONS

        plans = diagnostic_plans(baseline, '+APL', all_five)

        self.assertEqual(len(plans), 2)
        selected = [plan for plan in plans if plan['selected']]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]['columns'], all_five)
        self.assertEqual(set(selected[0]['roles']), {'selected_fixed', 'all_five'})
        baseline_plans = [plan for plan in plans if 'baseline' in plan['roles']]
        self.assertEqual(len(baseline_plans), 1)
        self.assertFalse(baseline_plans[0]['selected'])


if __name__ == '__main__':
    unittest.main()
