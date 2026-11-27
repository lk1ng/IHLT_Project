"""Alignment invariants, independent of spaCy models and WordNet downloads."""
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from sts.alignment import AlignmentProblem, prepare_alignment
from sts.weighting import WordWeights


def uniform_weights():
    return WordWeights(Counter(), Counter(), 0, 'lemma')


class AlignmentTests(unittest.TestCase):
    def test_identity_and_extra_content(self):
        units = (('cat', 'n'), ('dog', 'n'), ('run', 'v'))
        identical = AlignmentProblem(units, units, ((0, 0), (1, 1), (2, 2)), (), (), np.zeros((0, 0)))
        self.assertEqual(identical.score(uniform_weights()), (1.0, 1.0))
        extra = AlignmentProblem(units, (('cat', 'n'),), ((0, 0),), (1, 2), (), np.zeros((2, 0)))
        alignment, coverage = extra.score(uniform_weights())
        self.assertAlmostEqual(alignment, 0.5)
        self.assertAlmostEqual(coverage, 1 / 3)

    def test_global_assignment_beats_greedy(self):
        problem = AlignmentProblem((('a', 'n'), ('b', 'n')), (('c', 'n'), ('d', 'n')),
                                   (), (0, 1), (0, 1), np.array([[0.9, 0.8], [0.85, 0.1]]))
        alignment, coverage = problem.score(uniform_weights())
        self.assertAlmostEqual(alignment, 0.825)
        self.assertAlmostEqual(coverage, 0.825)

    def test_no_reusing_one_word_for_duplicates(self):
        problem = AlignmentProblem((('cat', 'n'), ('cat', 'n')), (('cat', 'n'),),
                                   ((0, 0),), (1,), (), np.zeros((1, 0)))
        alignment, coverage = problem.score(uniform_weights())
        self.assertAlmostEqual(alignment, 2 / 3)
        self.assertAlmostEqual(coverage, 0.5)

    def test_empty_content(self):
        both = AlignmentProblem((), (), (), (), (), np.zeros((0, 0)))
        self.assertTrue(all(np.isnan(value) for value in both.score(uniform_weights())))
        one = AlignmentProblem((), (('cat', 'n'),), (), (), (0,), np.zeros((0, 1)))
        self.assertEqual(one.score(uniform_weights()), (0.0, 0.0))

    def test_assignment_is_recomputed_for_each_idf_model(self):
        # The best uniform assignment is diagonal. Giving 'a' much more IDF
        # changes the optimum to the cross assignment; cached matching is wrong.
        problem = AlignmentProblem((('a', 'n'), ('b', 'n')), (('c', 'n'), ('d', 'n')),
                                   (), (0, 1), (0, 1), np.array([[0.4, 0.8], [0.1, 0.6]]))

        class Weights:
            def idf(self, word):
                return 10.0 if word == 'a' else 1.0

        alignment, coverage = problem.score(Weights())
        self.assertAlmostEqual(alignment, (11 * 0.8 + 2 * 0.1) / 13)
        self.assertAlmostEqual(coverage, (0.8 + 0.1) / 2)

    def test_swapping_sentences_preserves_tie_breaking(self):
        a, b = object(), object()
        units = {a: (('a', 'n'), ('b', 'n')), b: (('c', 'n'), ('d', 'n'))}
        with patch('sts.alignment._units', side_effect=lambda sentence: units[sentence]), \
             patch('sts.alignment._word_similarity', return_value=0.5):
            forward = prepare_alignment(a, b)
            reverse = prepare_alignment(b, a)
        self.assertEqual(forward.left, reverse.left)
        self.assertEqual(forward.right, reverse.right)
        np.testing.assert_array_equal(forward.similarities, reverse.similarities)
        self.assertEqual(forward.score(uniform_weights()), reverse.score(uniform_weights()))


if __name__ == '__main__':
    unittest.main()
