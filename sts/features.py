"""Registry of every sentence-pair metric, and feature-matrix construction.

Each `Metric` is one configured measure (e.g. tf-idf cosine over lemma bigrams). If its
result depends on stopwords, it is run twice: on (s1, s2) as feature `<name>` and on
(s1.nostop, s2.nostop) as `<name>__nostop`. Both variants share one spaCy parse.

Metrics built only on doc-level views (WordNet content words, Lesk senses, entities,
dependency triples) give the same result on both variants, so they run once.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List

import pandas as pd

from . import jaccard_similarities as jac
from .alignment import AlignmentScorer
from .contextual_numbers import contextual_number_overlap
from .predicate_features import local_contradiction, predicate_argument_similarity
from . import negation
from . import string_sim
from . import surface
from . import syntactic
from . import weighting
from . import wordnet_similarities as wns
from .preprocessing import ProcessedSentence

NOSTOP_SUFFIX = '__nostop'


@dataclass(frozen=True)
class Metric:
    name: str
    group: str  # 'lexical', 'syntactic' or 'semantic'
    func: Callable[[ProcessedSentence, ProcessedSentence], float]
    stopword_option: bool = True

    def variants(self):
        """(feature name, use the stopword-free sentences) pairs this metric produces."""
        yield self.name, False
        if self.stopword_option:
            yield self.name + NOSTOP_SUFFIX, True


def build_metrics(word_weights: weighting.WordWeights,
                  lemma_weights: weighting.WordWeights) -> List[Metric]:
    """Every metric implemented so far. IDF-based metrics use the given weights."""
    m = []

    def add(name, group, func, stopword_option=True):
        m.append(Metric(name, group, func, stopword_option))

    # --- lexical: unweighted set overlap ---
    add('jaccard_word', 'lexical', jac.word_similarity)
    add('jaccard_lemma', 'lexical', jac.lemma_similarity)
    add('jaccard_word_lemma_union', 'lexical', jac.word_lemma_union_similarity)
    for unit in ('word', 'lemma'):
        for n in (2, 3, 4):
            add(f'jaccard_{unit}_{n}gram', 'lexical',
                lambda a, b, n=n, unit=unit: jac.ngram_similarity(a, b, n=n, unit=unit))

    # --- lexical: IDF-weighted ---
    for unit, weights in (('word', word_weights), ('lemma', lemma_weights)):
        for n in (1, 2, 3):
            for agg in (('sum',) if n == 1 else ('sum', 'min')):
                suffix = f'{unit}_{n}gram' + ('' if n == 1 else f'_{agg}')
                add(f'weighted_overlap_{suffix}', 'lexical',
                    lambda a, b, w=weights, n=n, agg=agg: weighting.weighted_overlap(a, b, w, n=n, aggregate=agg))
                add(f'tfidf_cosine_{suffix}', 'lexical',
                    lambda a, b, w=weights, n=n, agg=agg: weighting.tfidf_cosine(a, b, w, n=n, aggregate=agg))

    # --- lexical: string / sequence ---
    for unit, min_match in (('char', 3), ('char', 5), ('word', 1), ('word', 2), ('lemma', 2)):
        add(f'gst_{unit}_mm{min_match}', 'lexical',
            lambda a, b, unit=unit, mm=min_match: string_sim.gst_similarity(a, b, unit, mm))

    for n in (2, 3, 4, 5):
        add(f'char_{n}gram', 'lexical', lambda a, b, n=n: string_sim.char_ngram_similarity(a, b, n))
    for unit in ('char', 'word'):
        for norm in ('mean', 'max'):
            add(f'lcs_{unit}_{norm}', 'lexical',
                lambda a, b, unit=unit, norm=norm: string_sim.lcs_similarity(a, b, unit, norm))
    add('lcsubstr_char_mean', 'lexical',
        lambda a, b: string_sim.longest_common_substring_similarity(a, b, 'char', 'mean'))

    # --- lexical: numbers and length (TakeLab) ---
    add('number_log_count', 'lexical', surface.number_log_count, stopword_option=False)
    add('number_overlap', 'lexical', surface.number_overlap, stopword_option=False)
    add('number_subset', 'lexical', surface.number_subset, stopword_option=False)
    add('contextual_number_overlap', 'lexical', contextual_number_overlap, stopword_option=False)
    add('length_mean', 'lexical', surface.length_mean)
    add('length_abs_diff', 'lexical', surface.length_abs_diff)
    add('length_ratio', 'lexical', surface.length_ratio)

    # --- lexical: named entities ---
    add('jaccard_ne_only', 'lexical', jac.entity_similarity, stopword_option=False)
    add('jaccard_lemmas_plus_ne', 'lexical', jac.lemmas_plus_entities_similarity)
    for unit in ('word', 'lemma'):
        add(f'jaccard_ne_replaces_{unit}', 'lexical',
            lambda a, b, unit=unit: jac.entity_replacement_similarity(a, b, unit), stopword_option=False)

    # --- lexical: negation ---
    add('negation_mismatch', 'lexical', negation.negation_mismatch, stopword_option=False)

    # --- semantic: WordNet (content words only) and word senses ---
    aligned = AlignmentScorer(lemma_weights)
    add('semantic_alignment_idf', 'semantic', aligned.alignment, stopword_option=False)
    add('content_coverage_min', 'semantic', aligned.coverage, stopword_option=False)
    for measure in ('path', 'lch', 'wup', 'lin'):
        add(f'wordnet_overlap_{measure}', 'semantic',
            lambda a, b, ms=measure: wns.wordnet_augmented_overlap(a, b, ms), stopword_option=False)
    add('lesk_soft_path', 'semantic', lambda a, b: wns.lesk_sense_similarity(a, b, 'path'), stopword_option=False)
    add('jaccard_sense', 'semantic', jac.sense_similarity, stopword_option=False)
    add('jaccard_words_senses', 'semantic', jac.words_and_senses_similarity, stopword_option=False)
    add('jaccard_words_senses_plus_ne', 'semantic', jac.words_senses_plus_entities_similarity,
        stopword_option=False)
    add('local_contradiction', 'semantic', local_contradiction, stopword_option=False)

    # --- syntactic ---
    add('jaccard_pos_lemma', 'syntactic', jac.pos_lemma_similarity)
    add('jaccard_dependency', 'syntactic', jac.dependency_similarity, stopword_option=False)
    add('predicate_argument_similarity', 'syntactic', predicate_argument_similarity, stopword_option=False)
    for role in ('all',) + syntactic.ROLES:
        add(f'role_{role}', 'syntactic', lambda a, b, role=role: syntactic.role_similarity(a, b, role),
            stopword_option=False)
    for coarse in (False, True):
        for measure in ('jaccard', 'containment'):
            for n in (1, 2, 3, 4):
                tags = 'upos' if coarse else 'penn'
                add(f'pos_{n}gram_{tags}_{measure}', 'syntactic',
                    lambda a, b, n=n, c=coarse, ms=measure: syntactic.pos_ngram_similarity(a, b, n, c, ms))
    return m


def feature_info(metrics: List[Metric]) -> pd.DataFrame:
    """One row per feature: its base metric, group and stopword setting."""
    rows = []
    for metric in metrics:
        for feature, nostop in metric.variants():
            stopwords = ('removed' if nostop else 'kept') if metric.stopword_option else 'n/a'
            rows.append({'feature': feature, 'metric': metric.name, 'group': metric.group, 'stopwords': stopwords})
    return pd.DataFrame(rows).set_index('feature')


def compute_features(pairs: pd.DataFrame, metrics: List[Metric], verbose: bool = True) -> pd.DataFrame:
    """Feature matrix for a DataFrame with ProcessedSentence columns p1 and p2.

    NaN is kept where a metric is undefined (e.g. no bigrams in a one-word sentence);
    decide how to impute it at modelling time.
    """
    sentence_pairs = {
        False: list(zip(pairs['p1'], pairs['p2'])),
        True: [(a.nostop, b.nostop) for a, b in zip(pairs['p1'], pairs['p2'])],
    }
    columns = {}
    for metric in metrics:
        start = time.time()
        for feature, nostop in metric.variants():
            columns[feature] = [metric.func(a, b) for a, b in sentence_pairs[nostop]]
        if verbose:
            print(f'  {metric.name:40} {time.time() - start:6.1f}s')
    return pd.DataFrame(columns, index=pairs.index)
