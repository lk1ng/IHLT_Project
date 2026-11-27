"""Corpus-based word weighting (information content / IDF) and weighted similarities.

TakeLab weighted words by information content estimated on NYT and Wikipedia. The
project forbids external source data, so weights are estimated from whichever
corpus is passed in (see the `*_corpus` helpers below). Each sentence counts as
one document, so IC and IDF differ only in whether repeats inside a sentence count.

    weights = WordWeights.fit(sts_corpus(['train']), unit='lemma')
    weighted_overlap(s1, s2, weights)
"""
from __future__ import annotations

import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from nltk.util import ngrams

from .data import load_split
from .preprocessing import ProcessedSentence, get_nlp, normalize_text, preprocess_many

UNITS = ('word', 'lemma')


def _units(sentence: ProcessedSentence, unit: str) -> Sequence[str]:
    return sentence.lemmas() if unit == 'lemma' else sentence.words()


class WordWeights:
    # permit idf or ic weighting, over words or lemmas, of words or n-grams from a corpus of sentences
    # This class can be instantiated on a corpus of sentences, or loaded from a pickle file.
    def __init__(self, counts: Counter, doc_freq: Counter, n_docs: int, unit: str):
        self.counts = counts
        self.doc_freq = doc_freq
        self.n_docs = n_docs
        self.unit = unit
        self._total = sum(counts.values())
        self._vocab = len(counts)

    @classmethod
    def fit(cls, sentences: Iterable[ProcessedSentence], unit: str = 'lemma') -> 'WordWeights':
        # fit on set of training sentences with a unit of 'word' or 'lemma'
        counts, doc_freq, n_docs = Counter(), Counter(), 0
        for sentence in sentences:
            tokens = _units(sentence, unit)
            counts.update(tokens)
            doc_freq.update(set(tokens))
            n_docs += 1
        return cls(counts, doc_freq, n_docs, unit)

    def ic(self, word: str) -> float:
        # TakeLab: ic(w) = ln(sum of all frequencies / freq(w)). Add-one smoothing
        # gives unseen words the maximum weight instead of a division by zero.
        return math.log((self._total + self._vocab) / (self.counts.get(word, 0) + 1))

    def idf(self, word: str) -> float:
        # Smoothed IDF, as in sklearn's TfidfVectorizer.
        return math.log((self.n_docs + 1) / (self.doc_freq.get(word, 0) + 1)) + 1

    def weight(self, word: str, scheme: str = 'ic') -> float:
        # An empty corpus means uniform weights, i.e. plain unweighted overlap.
        if self._total == 0:
            return 1.0
        return self.ic(word) if scheme == 'ic' else self.idf(word)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> 'WordWeights':
        with open(path, 'rb') as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# Corpora
# ---------------------------------------------------------------------------

def sts_corpus(splits: Sequence[str] = ('train',)) -> List[ProcessedSentence]:
    """Every sentence of the given STS splits. Uses input text only, never gold scores."""
    texts = []
    for split in splits:
        df = load_split(split)
        texts += list(df['s1']) + list(df['s2'])
    return preprocess_many(texts)


def brown_corpus(limit: Optional[int] = None) -> List[ProcessedSentence]:
    """Brown corpus sentences (NLTK), lemmatised with spaCy (parser and NER disabled for speed)."""
    import nltk
    nltk.download('brown', quiet=True)
    from nltk.corpus import brown

    sents = brown.sents()[:limit] if limit else brown.sents()
    texts = [normalize_text(' '.join(s)) for s in sents]
    docs = get_nlp().pipe(texts, batch_size=1000, disable=['parser', 'ner'])
    return [ProcessedSentence(text, text, doc) for text, doc in zip(texts, docs)]


# ---------------------------------------------------------------------------
# Weighted similarities
# ---------------------------------------------------------------------------

# An n-gram's weight is built from its words' weights, because counting how many
# sentences contain each exact n-gram is too sparse on a corpus this small.
#   sum: total information of the n-gram (mean gives identical scores, as the
#        constant factor n cancels in both the overlap ratio and the cosine).
#   min: "weakest link"; an n-gram containing a frequent word like "the" counts little.
NGRAM_AGGREGATES = {'sum': sum, 'min': min}


def ngram_weight(gram: Tuple[str, ...], weights: WordWeights, scheme: str = 'ic',
                 aggregate: str = 'sum') -> float:
    return NGRAM_AGGREGATES[aggregate](weights.weight(w, scheme) for w in gram)


def _ngram_list(sentence: ProcessedSentence, unit: str, n: int) -> List[Tuple[str, ...]]:
    return list(ngrams(_units(sentence, unit), n))


def _directional_weighted_overlap(a: set, b: set, weight: Callable[[Tuple[str, ...]], float]) -> float:
    denominator = sum(weight(g) for g in b)
    return sum(weight(g) for g in a & b) / denominator


def weighted_overlap(s1: ProcessedSentence, s2: ProcessedSentence, weights: WordWeights,
                     scheme: str = 'ic', n: int = 1, aggregate: str = 'sum') -> float:
    """TakeLab's weighted word overlap, over n-grams: harmonic mean of both directions.

    Shared rare words count for much more than shared frequent ones. This reduces,
    but does not remove, the effect of stopwords: dropping them still helps on MSRvid
    and hurts on most other datasets, so both variants (s and s.nostop) are worth
    keeping as features.
    With n = 1 `aggregate` makes no difference. NaN if either sentence is shorter than n.
    """
    a, b = set(_ngram_list(s1, weights.unit, n)), set(_ngram_list(s2, weights.unit, n))
    if not a or not b:
        return float('nan')
    weight = lambda g: ngram_weight(g, weights, scheme, aggregate)
    p1 = _directional_weighted_overlap(a, b, weight)
    p2 = _directional_weighted_overlap(b, a, weight)
    return 0.0 if p1 + p2 == 0 else 2 * p1 * p2 / (p1 + p2)


def _tfidf_vector(sentence: ProcessedSentence, weights: WordWeights, scheme: str,
                  n: int, aggregate: str) -> Dict[Tuple[str, ...], float]:
    tf = Counter(_ngram_list(sentence, weights.unit, n))
    return {g: count * ngram_weight(g, weights, scheme, aggregate) for g, count in tf.items()}


def tfidf_cosine(s1: ProcessedSentence, s2: ProcessedSentence, weights: WordWeights,
                 scheme: str = 'idf', n: int = 1, aggregate: str = 'sum') -> float:
    """Cosine similarity of the two sentences' tf-idf vectors over n-grams."""
    v1 = _tfidf_vector(s1, weights, scheme, n, aggregate)
    v2 = _tfidf_vector(s2, weights, scheme, n, aggregate)
    norm = math.sqrt(sum(x * x for x in v1.values())) * math.sqrt(sum(x * x for x in v2.values()))
    if norm == 0:
        return float('nan')
    return sum(v1[g] * v2[g] for g in v1.keys() & v2.keys()) / norm
