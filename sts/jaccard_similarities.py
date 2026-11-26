"""Jaccard-based sentence similarities, consolidated from labs over the weeks.

Each `*_similarity(s1, s2)` takes two ProcessedSentence objects (see preprocessing.py)
and returns a float in [0, 1], or NaN when both feature sets are empty.

Lab results on SMTeuroparl (Pearson r with the gold standard), for reference:
    words 0.491 | lemmas 0.499 | words+senses 0.420 | lemmas+NEs (additive) 0.488
Adding named entities beat replacing their tokens with them, and keeping words that
Lesk cannot disambiguate beat using senses alone, so those are the defaults here.
"""
from __future__ import annotations

from typing import Hashable, Iterable, Sequence, Set, Tuple

from nltk.metrics.distance import jaccard_distance
from nltk.util import ngrams
from spacy.tokens import Span

from .preprocessing import ProcessedSentence, normalized_entity
from .wordnet_similarities import disambiguate


def jaccard_similarity(set1: Set[Hashable], set2: Set[Hashable]) -> float:
    # Guard against division by zero when both sentences yield no features.
    if not set1 and not set2:
        return float("nan")
    return 1 - jaccard_distance(set(set1), set(set2))


# ---------------------------------------------------------------------------
# Feature extractors (a sentence -> set of hashable features)
# Features are tagged tuples where different kinds are mixed, so that e.g. the word
# "be" and the lemma "be" cannot collide by accident.
# ---------------------------------------------------------------------------

def word_set(s: ProcessedSentence, drop_stopwords: bool = False) -> Set[str]:
    return set(s.words(drop_stopwords=drop_stopwords))


def lemma_set(s: ProcessedSentence, drop_stopwords: bool = False) -> Set[str]:
    return set(s.lemmas(drop_stopwords=drop_stopwords))


def lesk_sense_set(s: ProcessedSentence) -> Set[str]:
    """Only the Lesk synsets; words without a sense are dropped."""
    return {synset.name() for _, synset in disambiguate(s) if synset is not None}


def words_and_senses_set(s: ProcessedSentence) -> Set[Tuple[str, str]]:
    """Each word is represented by its Lesk sense when available, else by itself."""
    senses = {token.i: synset for token, synset in disambiguate(s)}
    features = set()
    for token in s.doc:
        if not token.is_alpha:
            continue
        synset = senses.get(token.i)
        if synset is not None:
            features.add((synset.name(), "SENSE"))
        else:
            features.add((token.lower_, "WORD"))
    return features


def ngram_set(tokens: Sequence[str], n: int) -> Set[Tuple[str, ...]]:
    return set(ngrams(tokens, n))


def pos_lemma_set(s: ProcessedSentence, drop_stopwords: bool = False) -> Set[Tuple[str, str]]:
    """(lemma, Penn tag) pairs, so "run" the noun and "run" the verb differ."""
    return set(s.pos_tagged(drop_stopwords=drop_stopwords))


def dependency_triple_set(s: ProcessedSentence) -> Set[Tuple[str, str, str]]:
    """(head lemma, relation, child lemma) triples from spaCy's dependency parse."""
    return {
        (t.head.lemma_.lower(), t.dep_, t.lemma_.lower())
        for t in s.doc
        if not t.is_punct and not t.is_space and t.dep_ != "ROOT"
    }


def replace_with_entities(s: ProcessedSentence, unit: str = "word") -> Set[Tuple[str, str]]:
    """Named-entity spans become one typed feature; other tokens become words/lemmas.

    Kept for comparison: in the NER lab this scored below the additive approach.
    """
    features = set()
    for item in s.units():
        if isinstance(item, Span):
            features.add(normalized_entity(item))
        elif item.is_alpha:
            if unit == "lemma":
                features.add((item.lemma_.lower(), "LEMMA"))
            else:
                features.add((item.lower_, "WORD"))
    return features


def _tagged(items: Iterable[Hashable], tag: str) -> Set[Tuple[Hashable, str]]:
    return {(item, tag) for item in items}


# ---------------------------------------------------------------------------
# Similarity metrics
# ---------------------------------------------------------------------------

def word_similarity(s1: ProcessedSentence, s2: ProcessedSentence, drop_stopwords: bool = False) -> float:
    return jaccard_similarity(word_set(s1, drop_stopwords), word_set(s2, drop_stopwords))


def lemma_similarity(s1: ProcessedSentence, s2: ProcessedSentence, drop_stopwords: bool = False) -> float:
    return jaccard_similarity(lemma_set(s1, drop_stopwords), lemma_set(s2, drop_stopwords))


def word_lemma_union_similarity(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    """Union of word and lemma sets (slightly beat both alone in the Morphology lab)."""
    return jaccard_similarity(word_set(s1) | lemma_set(s1), word_set(s2) | lemma_set(s2))


def sense_similarity(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    return jaccard_similarity(lesk_sense_set(s1), lesk_sense_set(s2))


def words_and_senses_similarity(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    return jaccard_similarity(words_and_senses_set(s1), words_and_senses_set(s2))


def entity_similarity(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    """Named entities only. Weak alone (r ~ 0.08) and NaN for entity-free pairs."""
    return jaccard_similarity(s1.entities(), s2.entities())


def lemmas_plus_entities_similarity(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    """Lemmas with named entities added as extra features (the additive approach)."""
    return jaccard_similarity(
        _tagged(lemma_set(s1), "LEMMA") | s1.entities(),
        _tagged(lemma_set(s2), "LEMMA") | s2.entities(),
    )


def words_senses_plus_entities_similarity(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    return jaccard_similarity(
        words_and_senses_set(s1) | s1.entities(),
        words_and_senses_set(s2) | s2.entities(),
    )


def entity_replacement_similarity(s1: ProcessedSentence, s2: ProcessedSentence, unit: str = "word") -> float:
    return jaccard_similarity(replace_with_entities(s1, unit), replace_with_entities(s2, unit))


def ngram_similarity(s1: ProcessedSentence, s2: ProcessedSentence, n: int = 2,
                     unit: str = "lemma", drop_stopwords: bool = False) -> float:
    """Jaccard over word or lemma n-grams (TakeLab and UKP use n = 1..4).

    Word order matters, so stopwords are kept by default to preserve local context.
    """
    extract = ProcessedSentence.lemmas if unit == "lemma" else ProcessedSentence.words
    t1 = extract(s1, drop_stopwords=drop_stopwords)
    t2 = extract(s2, drop_stopwords=drop_stopwords)
    return jaccard_similarity(ngram_set(t1, n), ngram_set(t2, n))


def pos_lemma_similarity(s1: ProcessedSentence, s2: ProcessedSentence, drop_stopwords: bool = False) -> float:
    return jaccard_similarity(pos_lemma_set(s1, drop_stopwords), pos_lemma_set(s2, drop_stopwords))


def dependency_similarity(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    """Syntactic overlap; distinguishes "dog bites man" from "man bites dog"."""
    return jaccard_similarity(dependency_triple_set(s1), dependency_triple_set(s2))


# Name -> function, for building a feature matrix in one loop.
METRICS = {
    "jaccard_word": word_similarity,
    "jaccard_word_nostop": lambda a, b: word_similarity(a, b, drop_stopwords=True),
    "jaccard_lemma": lemma_similarity,
    "jaccard_lemma_nostop": lambda a, b: lemma_similarity(a, b, drop_stopwords=True),
    "jaccard_word_lemma_union": word_lemma_union_similarity,
    "jaccard_sense": sense_similarity,
    "jaccard_words_senses": words_and_senses_similarity,
    "jaccard_lemmas_plus_ne": lemmas_plus_entities_similarity,
    "jaccard_words_senses_plus_ne": words_senses_plus_entities_similarity,
    "jaccard_ne_only": entity_similarity,
    "jaccard_lemma_bigram": lambda a, b: ngram_similarity(a, b, n=2),
    "jaccard_lemma_trigram": lambda a, b: ngram_similarity(a, b, n=3),
    "jaccard_pos_lemma": pos_lemma_similarity,
    "jaccard_dependency": dependency_similarity,
}


def all_similarities(s1: ProcessedSentence, s2: ProcessedSentence) -> dict:
    return {name: metric(s1, s2) for name, metric in METRICS.items()}
