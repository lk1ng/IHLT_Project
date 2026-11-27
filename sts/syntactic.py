"""Syntactic similarities: compare sentence structure rather than the words used.

POS n-grams (UKP, SemEval 2012) represent a sentence by its sequences of POS tags,
so "The cat sat on the mat" and "A dog slept in a basket" are identical. They are
weak on their own but carry structure the lexical features cannot see.

Syntactic roles (TakeLab, SemEval 2012) compare who did what to whom: the subjects,
main verbs and objects found by the dependency parse.
"""
from __future__ import annotations

from typing import Dict, Set, Tuple

from nltk.util import ngrams

from .jaccard_similarities import containment_similarity, jaccard_similarity
from .preprocessing import ProcessedSentence

SET_MEASURES = {'jaccard': jaccard_similarity, 'containment': containment_similarity}


def pos_ngram_set(s: ProcessedSentence, n: int = 2, coarse: bool = False) -> Set[Tuple[str, ...]]:
    return set(ngrams(s.pos_tags(coarse=coarse), n))


def pos_ngram_similarity(s1: ProcessedSentence, s2: ProcessedSentence, n: int = 2,
                         coarse: bool = False, measure: str = 'jaccard') -> float:
    """POS n-gram overlap, using Penn tags (fine) or Universal POS (coarse).

    n = 1 is close to useless, since almost every sentence contains DT, NN and a VB*.
    NaN when a sentence has fewer than n tokens.
    """
    return SET_MEASURES[measure](pos_ngram_set(s1, n, coarse), pos_ngram_set(s2, n, coarse))


# Passive subjects are logical objects ("the guitar is played" -> object "guitar").
SUBJECT_DEPS = {'nsubj', 'csubj'}
OBJECT_DEPS = {'dobj', 'dative', 'attr', 'oprd', 'nsubjpass', 'csubjpass'}
ROLES = ('subject', 'verb', 'object')


def syntactic_roles(s: ProcessedSentence) -> Dict[str, Set[str]]:
    """Lemmas filling each role. Coordinated words share the role ("a man and a woman")."""
    roles = {role: set() for role in ROLES}
    for t in s.doc:
        if t.dep_ == 'ROOT':
            role = 'verb'
        elif t.dep_ in SUBJECT_DEPS:
            role = 'subject'
        elif t.dep_ in OBJECT_DEPS:
            role = 'object'
        elif t.dep_ == 'pobj' and t.head.dep_ == 'agent':
            role = 'subject'  # "played by a man": the agent is the logical subject
        else:
            continue
        for word in (t, *t.conjuncts):
            roles[role].add(word.lemma_.lower())
    return roles


def role_similarity(s1: ProcessedSentence, s2: ProcessedSentence, role: str = 'all') -> float:
    """Jaccard of the lemmas filling one role, or of all (role, lemma) pairs if role='all'.

    NaN when neither sentence fills the role (e.g. no object in either).
    So "a man plays a guitar" and "a guitar is played by a man" match fully.
    """
    r1, r2 = syntactic_roles(s1), syntactic_roles(s2)
    if role == 'all':
        return jaccard_similarity({(k, w) for k, words in r1.items() for w in words},
                                  {(k, w) for k, words in r2.items() for w in words})
    return jaccard_similarity(r1[role], r2[role])
