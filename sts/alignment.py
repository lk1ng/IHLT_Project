"""Exclusive, IDF-weighted WordNet alignment and minimum content coverage.

Exact (lemma, WordNet POS) matches are paired first. The remaining words use a
maximum-weight one-to-one assignment, with edge weight (idf1 + idf2) * similarity.
Only the lexical similarity matrix is cached: IDF and the assignment are recomputed
for every training fold. Sentence sides are canonicalized to make tie-breaking
independent of which sentence the caller supplies first.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from .preprocessing import ProcessedSentence, wordnet_pos
from .weighting import WordWeights
from .wordnet_similarities import word_similarity

Unit = tuple[str, str]


@lru_cache(maxsize=200_000)
def _word_similarity(first: Unit, second: Unit) -> float:
    if first[1] != second[1]:
        return 0.0
    return word_similarity(first[0], first[1], second[0], second[1], 'path')


def _units(sentence: ProcessedSentence) -> tuple[Unit, ...]:
    # Use the same content-word policy as the existing WordNet features. Repeated
    # tokens are retained; proper names are handled by the existing NER features.
    return tuple(sorted((token.lemma_.lower(), wordnet_pos(token.tag_))
                        for token in sentence.content_tokens()))


@dataclass(eq=False)
class AlignmentProblem:
    left: tuple[Unit, ...]
    right: tuple[Unit, ...]
    exact: tuple[tuple[int, int], ...]
    unmatched_left: tuple[int, ...]
    unmatched_right: tuple[int, ...]
    similarities: np.ndarray

    def score(self, weights: WordWeights) -> tuple[float, float]:
        """Return (semantic_alignment_idf, content_coverage_min), both in [0,1].

        No content in either sentence -> NaN; content in just one -> zero.
        Every token, including unmatched tokens, remains in the denominators.
        """
        if not self.left and not self.right:
            return float('nan'), float('nan')
        if not self.left or not self.right:
            return 0.0, 0.0
        w_left = np.array([weights.idf(lemma) for lemma, _ in self.left])
        w_right = np.array([weights.idf(lemma) for lemma, _ in self.right])
        covered_left = sum(w_left[i] for i, _ in self.exact)
        covered_right = sum(w_right[j] for _, j in self.exact)
        if self.similarities.size:
            left = np.array(self.unmatched_left)
            right = np.array(self.unmatched_right)
            edge_weights = (w_left[left, None] + w_right[right][None, :]) * self.similarities
            rows, columns = linear_sum_assignment(edge_weights, maximize=True)
            similarities = self.similarities[rows, columns]
            covered_left += np.dot(w_left[left[rows]], similarities)
            covered_right += np.dot(w_right[right[columns]], similarities)
        total_left, total_right = w_left.sum(), w_right.sum()
        alignment = (covered_left + covered_right) / (total_left + total_right)
        coverage = min(covered_left / total_left, covered_right / total_right)
        return float(np.clip(alignment, 0, 1)), float(np.clip(coverage, 0, 1))


def prepare_alignment(first: ProcessedSentence, second: ProcessedSentence) -> AlignmentProblem:
    """Precompute the IDF-independent part once, reusable across CV folds."""
    left, right = sorted((_units(first), _units(second)))
    by_unit = defaultdict(deque)
    for j, unit in enumerate(right):
        by_unit[unit].append(j)
    exact, unmatched_left = [], []
    for i, unit in enumerate(left):
        if by_unit[unit]:
            exact.append((i, by_unit[unit].popleft()))
        else:
            unmatched_left.append(i)
    matched_right = {j for _, j in exact}
    unmatched_right = [j for j in range(len(right)) if j not in matched_right]
    similarities = np.zeros((len(unmatched_left), len(unmatched_right)))
    for row, i in enumerate(unmatched_left):
        for column, j in enumerate(unmatched_right):
            a, b = sorted((left[i], right[j]))
            similarities[row, column] = _word_similarity(a, b)
    return AlignmentProblem(left, right, tuple(exact), tuple(unmatched_left),
                            tuple(unmatched_right), similarities)


class AlignmentScorer:
    """Share one pair calculation between the two registered feature functions."""
    def __init__(self, weights: WordWeights):
        self.weights = weights
        self._cache = {}

    def scores(self, first: ProcessedSentence, second: ProcessedSentence) -> tuple[float, float]:
        key = (first, second)
        if key not in self._cache:
            self._cache[key] = prepare_alignment(first, second).score(self.weights)
        return self._cache[key]

    def alignment(self, first: ProcessedSentence, second: ProcessedSentence) -> float:
        return self.scores(first, second)[0]

    def coverage(self, first: ProcessedSentence, second: ProcessedSentence) -> float:
        return self.scores(first, second)[1]
