"""Predicate/argument similarity and local contradiction indicators.

Each lexical VERB keeps its own logical subjects and objects. Passive subjects
become objects and passive by-agents become subjects. Argument heads and their
coordinated heads are retained, without resolving pronouns or entity aliases.
Subject inheritance covers coordinated verbs and subject-control xcomp only when
the governing verb has no objects; object control and shared objects are not
inferred. Negation is local to a verb or its auxiliaries, not inherited across
clauses. Copular AUX-only predicates are outside this first VERB-only version.

The contradiction feature is a heuristic cue, not an NLI decision: corresponding
arguments must match in every available role, and a lexical relation alone does
not establish which WordNet sense the sentence actually uses.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from nltk.corpus import wordnet as wn
from scipy.optimize import linear_sum_assignment

from .preprocessing import ProcessedSentence, wordnet_pos
from .wordnet_similarities import word_similarity

Unit = tuple[str, str]
_SUBJECT = {'nsubj', 'csubj'}
_PASSIVE_SUBJECT = {'nsubjpass', 'csubjpass', 'nsubj:pass', 'csubj:pass'}
_OBJECT = {'dobj', 'obj', 'dative', 'iobj', 'attr', 'oprd'}
_PREP_OBJECT = {'pobj', 'obj', 'pcomp'}
_AUX = {'aux', 'auxpass', 'aux:pass'}


@dataclass(frozen=True, order=True)
class Predicate:
    verb: Unit
    subjects: tuple[Unit, ...]
    objects: tuple[Unit, ...]
    negated: bool


def _unit(token) -> Unit:
    lemma = (token.lemma_ or token.text).casefold()
    # Proper names and pronouns are exact-only: WordNet senses of 'John' or
    # 'Mary' must not make different people semantically equivalent.
    if token.pos_ == 'PROPN':
        pos = 'proper'
    elif token.pos_ == 'PRON':
        pos = 'pronoun'
    else:
        pos = wordnet_pos(token.tag_) or {'NOUN': 'n', 'VERB': 'v',
                                       'ADJ': 'a', 'ADV': 'r'}.get(token.pos_, 'other')
    return lemma, pos


@lru_cache(maxsize=200_000)
def _lexical_similarity(first: Unit, second: Unit) -> float:
    if first == second:
        return 1.0
    if first[1] != second[1] or first[1] not in {'n', 'v', 'a', 'r'}:
        return 0.0
    return float(np.clip(word_similarity(first[0], first[1], second[0], second[1], 'path'), 0, 1))


def _similarity(first: Unit, second: Unit) -> float:
    return _lexical_similarity(*sorted((first, second)))


@lru_cache(maxsize=100_000)
def _verb_antonyms(first: str, second: str) -> bool:
    if first == second:
        return False
    for source, target in ((first, second), (second, first)):
        for synset in wn.synsets(source, pos='v'):
            for lemma in synset.lemmas():
                if any(antonym.name().casefold().replace('_', ' ') == target
                       for antonym in lemma.antonyms()):
                    return True
    return False


def _role_similarity(left: tuple[Unit, ...], right: tuple[Unit, ...]):
    """Exclusive unweighted semantic Dice; None means the role is absent in both."""
    if not left and not right:
        return None
    if not left or not right:
        return 0.0
    # Canonical sides also make tie-breaking deterministic for reversed calls.
    left, right = sorted((left, right))
    values = np.array([[_similarity(a, b) for b in right] for a in left])
    rows, columns = linear_sum_assignment(values, maximize=True)
    return float(2 * values[rows, columns].sum() / (len(left) + len(right)))


def _passive(verb, seen=None):
    seen = set() if seen is None else seen
    if verb.i in seen:
        return False
    seen.add(verb.i)
    if any(child.dep_ in _PASSIVE_SUBJECT or child.dep_ in {'auxpass', 'aux:pass', 'agent'}
           for child in verb.children):
        return True
    if any(child.dep_ in _SUBJECT or child.dep_ == 'aux' for child in verb.children):
        return False
    return (verb.dep_ == 'conj' and verb.head.pos_ == 'VERB'
            and _passive(verb.head, seen))


def _heads(token):
    """Coordinated nominal/clausal argument heads, without duplicates by index."""
    return [head for head in (token, *token.conjuncts)
            if head.pos_ not in {'PUNCT', 'CCONJ', 'SCONJ', 'ADP', 'AUX'}]


def _extract(sentence: ProcessedSentence) -> tuple[Predicate, ...]:
    verbs = [token for token in sentence.doc if token.pos_ == 'VERB']
    arguments = {}
    for verb in verbs:
        subjects, objects = {}, {}
        passive = _passive(verb)
        for child in verb.children:
            destination = None
            if child.dep_ in _SUBJECT:
                destination = subjects
            elif child.dep_ in _PASSIVE_SUBJECT:
                destination = objects
            elif child.dep_ in _OBJECT and child.pos_ != 'ADP':
                destination = objects
            if destination is not None:
                destination.update((head.i, head) for head in _heads(child))
            if child.dep_ in {'prep', 'agent', 'dative'} and child.pos_ == 'ADP':
                is_agent = child.dep_ == 'agent' or (child.lower_ == 'by' and passive)
                if child.lower_ == 'by' and not is_agent:
                    continue
                destination = subjects if is_agent else objects
                for nominal in child.children:
                    if nominal.dep_ in _PREP_OBJECT:
                        destination.update((head.i, head) for head in _heads(nominal))
        arguments[verb.i] = (subjects, objects)

    def inherited_subjects(verb, seen=None):
        seen = set() if seen is None else seen
        if verb.i in seen:
            return {}
        seen.add(verb.i)
        subjects, _ = arguments[verb.i]
        if subjects:
            return subjects
        parent = verb.head
        if parent.i not in arguments or parent.i == verb.i:
            return {}
        if ((verb.dep_ == 'conj' and _passive(verb) == _passive(parent))
                or (verb.dep_ == 'xcomp' and not arguments[parent.i][1])):
            return inherited_subjects(parent, seen)
        return {}

    predicates = []
    for verb in verbs:
        subjects = inherited_subjects(verb)
        objects = arguments[verb.i][1]
        scope = [verb, *(child for child in verb.children if child.dep_ in _AUX)]
        negated = any(child.dep_ == 'neg' for governor in scope for child in governor.children)
        predicates.append(Predicate(_unit(verb), tuple(sorted(_unit(t) for t in subjects.values())),
                                    tuple(sorted(_unit(t) for t in objects.values())), negated))
    return tuple(sorted(predicates))


@dataclass(eq=False)
class PredicatePair:
    left: tuple[Predicate, ...]
    right: tuple[Predicate, ...]
    similarities: np.ndarray
    contradiction_affinities: np.ndarray
    contradiction_flags: np.ndarray

    def similarity(self) -> float:
        if not self.left and not self.right:
            return float('nan')
        if not self.left or not self.right:
            return 0.0
        rows, columns = linear_sum_assignment(self.similarities, maximize=True)
        return float(np.clip(2 * self.similarities[rows, columns].sum()
                             / (len(self.left) + len(self.right)), 0, 1))

    def contradiction(self) -> float:
        if not self.left or not self.right:
            return 0.0
        rows, columns = linear_sum_assignment(self.contradiction_affinities, maximize=True)
        return float(any(self.contradiction_flags[i, j]
                         and self.contradiction_affinities[i, j] > 0
                         for i, j in zip(rows, columns)))


def prepare_predicates(first: ProcessedSentence, second: ProcessedSentence) -> PredicatePair:
    """Precompute both features without fitted corpus weights or gold scores."""
    owner, other = sorted((first, second), key=id)
    cache_key = ('predicate_pair', other)
    if cache_key in owner._cache:
        return owner._cache[cache_key]
    left, right = sorted((first._cached('predicates', lambda: _extract(first)),
                          second._cached('predicates', lambda: _extract(second))))
    shape = (len(left), len(right))
    similarities = np.zeros(shape)
    affinities = np.zeros(shape)
    flags = np.zeros(shape, dtype=bool)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            head_similarity = _similarity(a.verb, b.verb)
            roles = [_role_similarity(a.subjects, b.subjects),
                     _role_similarity(a.objects, b.objects)]
            present = [score for score in roles if score is not None]
            similarities[i, j] = np.mean([head_similarity, *present])
            # Every role must correspond, not just their average. A shared car
            # cannot make different named subjects eligible for contradiction.
            if not present or any(score < 0.5 for score in present):
                continue
            equivalent = head_similarity >= 1.0 - 1e-12
            antonyms = False if equivalent else _verb_antonyms(*sorted((a.verb[0], b.verb[0])))
            if not equivalent and not antonyms:
                continue
            affinities[i, j] = 1.0 + np.mean(present)
            flags[i, j] = ((equivalent and a.negated != b.negated)
                           or (antonyms and not a.negated and not b.negated))
    result = PredicatePair(left, right, similarities, affinities, flags)
    owner._cache[cache_key] = result
    return result


def predicate_argument_similarity(first: ProcessedSentence, second: ProcessedSentence) -> float:
    return prepare_predicates(first, second).similarity()


def local_contradiction(first: ProcessedSentence, second: ProcessedSentence) -> float:
    return prepare_predicates(first, second).contradiction()
