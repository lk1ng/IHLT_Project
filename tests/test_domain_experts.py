"""Grouping and routing checks without fitting models or reading corpus files."""
import unittest

import numpy as np

from sts.domain_experts import (KNOWN_DATASETS, build_strategies, required_groups,
                                route_predictions)


class DomainExpertsTests(unittest.TestCase):
    def setUp(self):
        self.strategies = build_strategies()
        self.labels = np.array(['MSRpar', 'MSRvid', 'SMTeuroparl',
                                'surprise.OnWN', 'surprise.SMTnews'])
        self.global_pred = np.array([1., 2., 3., 4., 5.])
        self.experts = {
            ('MSRpar',): np.array([5., 5., 5., 5., 5.]),
            ('MSRvid',): np.array([4., 4., 4., 4., 4.]),
            ('SMTeuroparl',): np.array([1., 1., 1., 1., 1.]),
            ('MSRpar', 'SMTeuroparl'): np.array([3., 3., 3., 3., 3.]),
        }

    def strategy(self, name):
        return next(item for item in self.strategies if item['name'] == name)

    def test_default_strategies_have_nine_unique_names_and_fixed_order(self):
        self.assertEqual(len(self.strategies), 9)
        self.assertEqual([item['name'] for item in self.strategies],
                         ['global', 'individual_0.25', 'individual_0.5',
                          'individual_0.75', 'individual_1', 'grouped_0.25',
                          'grouped_0.5', 'grouped_0.75', 'grouped_1'])
        self.assertEqual(self.strategies[0]['groups'], [list(KNOWN_DATASETS)])
        for item in self.strategies:
            labels = [label for group in item['groups'] for label in group]
            self.assertEqual(len(labels), len(set(labels)))
            self.assertEqual(set(labels), set(KNOWN_DATASETS))

    def test_required_groups_share_video_expert_and_alphas_reuse_training_pools(self):
        groups = required_groups(self.strategies)
        self.assertEqual(groups, [('MSRpar', 'MSRvid', 'SMTeuroparl'),
                                  ('MSRpar',), ('MSRvid',), ('SMTeuroparl',),
                                  ('MSRpar', 'SMTeuroparl')])
        self.assertEqual(groups.count(('MSRvid',)), 1)
        self.assertEqual(required_groups([]), [tuple(sorted(KNOWN_DATASETS))])

    def test_individual_experts_route_only_their_own_rows(self):
        actual = route_predictions(self.global_pred, self.experts, self.labels,
                                   self.strategy('individual_1'))
        np.testing.assert_array_equal(actual, [5., 4., 1., 4., 5.])

    def test_grouped_strategy_uses_joint_pool_and_shared_video_expert(self):
        actual = route_predictions(self.global_pred, self.experts, self.labels,
                                   self.strategy('grouped_1'))
        np.testing.assert_array_equal(actual, [3., 4., 3., 4., 5.])

    def test_partial_blend_is_weighted_not_clipped(self):
        actual = route_predictions(self.global_pred, self.experts, self.labels,
                                   self.strategy('individual_0.25'))
        np.testing.assert_array_equal(actual, [2., 2.5, 2.5, 4., 5.])

    def test_global_returns_exact_independent_copy(self):
        original = np.array([np.nan, -1., 6., 4., 5.], dtype=np.float32)
        actual = route_predictions(original, {}, self.labels, self.strategy('global'))
        np.testing.assert_array_equal(actual, original)
        self.assertEqual(actual.dtype, original.dtype)
        self.assertFalse(np.shares_memory(actual, original))

    def test_missing_expert_or_insufficient_training_pool_falls_back(self):
        available = {('MSRvid',): self.experts[('MSRvid',)]}
        actual = route_predictions(self.global_pred, available, self.labels,
                                   self.strategy('individual_1'))
        np.testing.assert_array_equal(actual, [1., 4., 3., 4., 5.])
        actual = route_predictions(self.global_pred, {}, self.labels, self.strategy('grouped_0.75'))
        np.testing.assert_array_equal(actual, self.global_pred)

    def test_unknown_domains_always_keep_global_predictions(self):
        expert = np.full(len(self.labels), 100.)
        actual = route_predictions(self.global_pred,
                                   {('MSRpar', 'SMTeuroparl'): expert, ('MSRvid',): expert},
                                   self.labels, self.strategy('grouped_1'))
        np.testing.assert_array_equal(actual[-2:], self.global_pred[-2:])

    def test_group_and_row_permutations_preserve_routing(self):
        original = self.strategy('grouped_0.5')
        permuted = {**original, 'groups': [['MSRvid'], ['SMTeuroparl', 'MSRpar']]}
        expected = route_predictions(self.global_pred, self.experts, self.labels, original)
        np.testing.assert_array_equal(
            route_predictions(self.global_pred, self.experts, self.labels, permuted), expected)
        order = np.array([3, 2, 0, 4, 1])
        reordered = {group: values[order] for group, values in self.experts.items()}
        actual = route_predictions(self.global_pred[order], reordered, self.labels[order], permuted)
        np.testing.assert_array_equal(actual, expected[order])

    def test_routing_does_not_modify_inputs(self):
        global_before = self.global_pred.copy()
        experts_before = {key: values.copy() for key, values in self.experts.items()}
        route_predictions(self.global_pred, self.experts, self.labels, self.strategy('individual_0.5'))
        np.testing.assert_array_equal(self.global_pred, global_before)
        for key, values in self.experts.items():
            np.testing.assert_array_equal(values, experts_before[key])

    def test_invalid_alpha_rejected_by_builder_and_router(self):
        for alpha in (-.01, 1.01, np.nan, np.inf, -np.inf, None, 'invalid'):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    build_strategies(alphas=[alpha])
                with self.assertRaises(ValueError):
                    route_predictions(self.global_pred, {}, self.labels,
                                      {**self.strategy('global'), 'alpha': alpha})
        for alpha in (0., 1.):
            self.assertEqual(build_strategies(alphas=[alpha])[1]['alpha'], alpha)

    def test_duplicate_alpha_and_invalid_domain_labels_rejected(self):
        with self.assertRaises(ValueError):
            build_strategies(alphas=[.5, .5])
        for names in (['MSRpar', 'MSRpar', 'MSRvid'], ['MSRpar', 'MSRvid', 'unknown']):
            with self.assertRaises(ValueError):
                build_strategies(dataset_names=names)
        for groups in ([['MSRpar', 'MSRpar']], [['MSRpar'], ['MSRpar', 'MSRvid']], [['unknown']]):
            invalid = {'name': 'invalid', 'alpha': .5, 'groups': groups}
            with self.assertRaises(ValueError):
                required_groups([invalid])
            with self.assertRaises(ValueError):
                route_predictions(self.global_pred, {}, self.labels, invalid)

    def test_misaligned_prediction_vectors_rejected(self):
        with self.assertRaises(ValueError):
            route_predictions(self.global_pred[:-1], {}, self.labels, self.strategy('global'))
        with self.assertRaises(ValueError):
            route_predictions(self.global_pred[:, None], {}, self.labels, self.strategy('global'))
        with self.assertRaises(ValueError):
            route_predictions(self.global_pred, {('MSRpar',): [1.]}, self.labels,
                              self.strategy('individual_1'))


if __name__ == '__main__':
    unittest.main()
