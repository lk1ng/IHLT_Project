"""WordNet-based similarities (Lexical Semantics and WSD labs).

- Synset-level measures: path, Leacock-Chodorow (normalised to [0, 1]), Wu & Palmer, Lin.
- Lesk word-sense disambiguation over a ProcessedSentence.
- Sentence-level WordNet-augmented overlap (TakeLab), which lets non-identical but
  related words contribute to the similarity instead of only exact matches.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Tuple

from nltk.corpus import wordnet as wn
from nltk.corpus import wordnet_ic
from nltk.corpus.reader.wordnet import Synset, WordNetError
from nltk.wsd import lesk

from .preprocessing import ProcessedSentence, wordnet_pos

_brown_ic = None


def get_brown_ic():
    global _brown_ic
    if _brown_ic is None:
        _brown_ic = wordnet_ic.ic('ic-brown.dat')
    return _brown_ic


# Max LCH value is a synset's self-similarity, -log(1 / (2 * max_depth)). Verbs use a
# simulated root because the verb hierarchy is disconnected. Only n and v have one.
@lru_cache(maxsize=None)
def lch_max(pos: str) -> float:
    dummy = {'n': 'entity.n.01', 'v': 'travel.v.01'}[pos]
    synset = wn.synset(dummy)
    return synset.lch_similarity(synset)


def _lch_normalized(s1: Synset, s2: Synset) -> Optional[float]:
    if s1.pos() not in ('n', 'v'):
        return None
    sim = s1.lch_similarity(s2)
    return None if sim is None else sim / lch_max(s1.pos())


MEASURES = {
    'path': lambda s1, s2: s1.path_similarity(s2),
    'lch': _lch_normalized,
    'wup': lambda s1, s2: s1.wup_similarity(s2),
    'lin': lambda s1, s2: s1.lin_similarity(s2, get_brown_ic()),
}


@lru_cache(maxsize=200_000)
def synset_similarity(s1: Synset, s2: Synset, measure: str = 'path') -> Optional[float]:
    """Similarity in [0, 1], or None if the measure does not apply.

    Cross-POS pairs are ignored: path and wup return a score via an artificial root,
    but it says nothing about real similarity. Adjective/adverb synsets have no
    hierarchy, so most measures return None or raise for them.
    """
    if s1 == s2:
        return 1.0
    if s1.pos() != s2.pos():
        return None
    try:
        sim = MEASURES[measure](s1, s2)
    except WordNetError:
        return None
    return None if sim is None else min(sim, 1.0)


# ---------------------------------------------------------------------------
# Word sense disambiguation
# ---------------------------------------------------------------------------

def disambiguate(sentence: ProcessedSentence) -> List[Tuple[object, Optional[Synset]]]:
    """Lesk sense for every alphabetic token with a WordNet POS.

    Returns (token, synset) pairs; synset is None when Lesk finds nothing (e.g. spaCy
    mistags a noun as a verb, as happened with "arbitrariness").
    """
    context = [t.lower_ for t in sentence.doc if t.is_alpha]
    out = []
    for token in sentence.doc:
        if token.is_alpha and (pos := wordnet_pos(token.tag_)) is not None:
            out.append((token, lesk(context, token.lower_, pos)))
    return out


@lru_cache(maxsize=100_000)
def _synsets(lemma: str, pos: str) -> Tuple[Synset, ...]:
    return tuple(wn.synsets(lemma, pos))


def word_similarity(lemma1: str, pos1: str, lemma2: str, pos2: str, measure: str = 'path') -> float:
    """Max similarity over all sense pairs of two words (no WSD), 0 if none apply."""
    if lemma1 == lemma2:
        return 1.0
    if pos1 != pos2:
        return 0.0
    best = 0.0
    for s1 in _synsets(lemma1, pos1):
        for s2 in _synsets(lemma2, pos2):
            sim = synset_similarity(s1, s2, measure)
            if sim is not None and sim > best:
                best = sim
    return best


# ---------------------------------------------------------------------------
# Sentence-level metrics
# ---------------------------------------------------------------------------

def _content_words(sentence: ProcessedSentence) -> List[Tuple[str, str]]:
    return [(t.lemma_.lower(), wordnet_pos(t.tag_)) for t in sentence.content_tokens()]


def _directional_overlap(source, target, measure: str) -> float:
    # Sum, over words of `source`, of their best match in `target`; normalised by |target|.
    total = 0.0
    for lemma, pos in source:
        total += max((word_similarity(lemma, pos, l2, p2, measure) for l2, p2 in target), default=0.0)
    return total / len(target)


def wordnet_augmented_overlap(s1: ProcessedSentence, s2: ProcessedSentence, measure: str = 'path') -> float:
    """TakeLab's WordNet-augmented word overlap over content words.

    Harmonic mean of the two directional scores. Returns NaN if either sentence has
    no content words.
    """
    w1, w2 = _content_words(s1), _content_words(s2)
    if not w1 or not w2:
        return float('nan')
    p1 = _directional_overlap(w1, w2, measure)
    p2 = _directional_overlap(w2, w1, measure)
    return 0.0 if p1 + p2 == 0 else 2 * p1 * p2 / (p1 + p2)


def lesk_sense_similarity(s1: ProcessedSentence, s2: ProcessedSentence, measure: str = 'path') -> float:
    """Soft sense overlap: like the augmented overlap, but on Lesk-disambiguated synsets.

    Extends the exact-match sense Jaccard from the WSD lab by letting related senses
    contribute partially. Average of both directions.
    """
    senses1 = [s for _, s in disambiguate(s1) if s is not None]
    senses2 = [s for _, s in disambiguate(s2) if s is not None]
    if not senses1 or not senses2:
        return float('nan')

    def direction(a, b):
        return sum(max((synset_similarity(x, y, measure) or 0.0) for y in b) for x in a) / len(a)

    return (direction(senses1, senses2) + direction(senses2, senses1)) / 2
