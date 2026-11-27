"""Number overlap that retains what each quantity describes.

Each occurrence becomes (normalised quantity, referent lemma, normalised unit).
The full parse is used, including stopwords such as ``two``. Cardinal number
phrases, decimal digits, common units, and currencies are supported; this is not
a parser for ranges, dates, fractions, or arbitrary written number expressions.

Referents come from nummod heads. For a unit head (``five kilograms of rice``),
prefer its ``of`` object, then a nominal ancestor. At a governing predicate,
prefer a nominal object, then a subject; fall back to that governor's lemma.
These are deterministic syntactic heuristics, not semantic role labelling.
"""
from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal, InvalidOperation

from .preprocessing import ProcessedSentence

_SMALL = dict(zip(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen '
    'fourteen fifteen sixteen seventeen eighteen nineteen'.split(), range(20)))
_TENS = dict(zip('twenty thirty forty fifty sixty seventy eighty ninety'.split(), range(20, 100, 10)))
_SCALES = {'thousand': 1000, 'million': 1_000_000, 'billion': 1_000_000_000,
           'trillion': 1_000_000_000_000}
_UNITS = {
    '%': 'percent', 'percent': 'percent', 'percentage': 'percent',
    '$': 'usd', 'usd': 'usd', 'dollar': 'usd', 'dollars': 'usd',
    '€': 'eur', 'eur': 'eur', 'euro': 'eur', 'euros': 'eur',
    '£': 'gbp', 'gbp': 'gbp', 'pound': 'gbp', 'pounds': 'gbp',
    'kg': 'kg', 'kilogram': 'kg', 'kilograms': 'kg',
    'g': 'g', 'gram': 'g', 'grams': 'g',
    'km': 'km', 'kilometer': 'km', 'kilometers': 'km',
    'kilometre': 'km', 'kilometres': 'km',
    'cm': 'cm', 'centimeter': 'cm', 'centimeters': 'cm',
    'centimetre': 'cm', 'centimetres': 'cm',
    'meter': 'm', 'meters': 'm', 'metre': 'm', 'metres': 'm',
    'mile': 'mile', 'miles': 'mile',
    'liter': 'l', 'liters': 'l', 'litre': 'l', 'litres': 'l',
    'second': 'second', 'seconds': 'second', 'minute': 'minute', 'minutes': 'minute',
    'hour': 'hour', 'hours': 'hour', 'day': 'day', 'days': 'day',
}
_DIGITS = re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$')
_NOMINAL = {'NOUN', 'PROPN', 'PRON'}
_ARGUMENT_PRIORITY = {'dobj': 0, 'obj': 0, 'attr': 0, 'pobj': 0,
                      'nsubj': 1, 'nsubjpass': 1, 'csubj': 1}


def _decimal(text: str):
    cleaned = text.replace(',', '')
    if not _DIGITS.fullmatch(cleaned):
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _format(value: Decimal) -> str:
    return '0' if value == 0 else format(value.normalize(), 'f')


def _number_span(doc, start):
    """Longest supported cardinal phrase starting at start; (value, end)."""
    total, current = Decimal(0), Decimal(0)
    previous = None
    end = start
    for i in range(start, len(doc)):
        word = doc[i].lower_
        numeric = _decimal(word)
        if word == 'and':
            # ``one hundred and two`` is one number; ``two and three`` is two.
            if previous not in {'hundred', 'scale'} or i + 1 == len(doc):
                break
            following = doc[i + 1].lower_
            if following not in _SMALL and following not in _TENS:
                break
            continue
        if numeric is not None:
            if previous not in {None, 'scale', 'hundred'}:
                break
            current += numeric
            previous = 'digit'
        elif word in _SMALL:
            small = _SMALL[word]
            if previous not in {None, 'hundred', 'scale'} and not (previous == 'tens' and 0 < small < 10):
                break
            current += small
            previous = 'small'
        elif word in _TENS:
            if previous not in {None, 'hundred', 'scale'}:
                break
            current += _TENS[word]
            previous = 'tens'
        elif word == 'hundred':
            if previous not in {None, 'small', 'digit'}:
                break
            # An omitted multiplier means one; an explicitly written zero stays zero.
            current = (Decimal(1) if previous is None else current) * 100
            previous = 'hundred'
        elif word in _SCALES:
            if previous == 'scale':
                break
            total += (Decimal(1) if previous is None else current) * _SCALES[word]
            current = Decimal(0)
            previous = 'scale'
        else:
            break
        end = i + 1
    return (_format(total + current), end) if end > start else (None, start)


def _lemma(token):
    return (token.lemma_ or token.text).casefold()


def _unit(token):
    return _UNITS.get(token.lower_, _UNITS.get(_lemma(token), ''))


def _referent(head, span_indexes):
    """Resolve unit heads to their described noun, with a documented fallback."""
    if _unit(head):
        for child in head.children:
            if child.lower_ == 'of':
                for nominal in child.children:
                    if nominal.pos_ in _NOMINAL and nominal.i not in span_indexes:
                        return _lemma(nominal)
    node = head
    visited = set()
    while node.i not in visited:
        visited.add(node.i)
        if node.i not in span_indexes and node.pos_ in _NOMINAL and not _unit(node):
            return _lemma(node)
        if node.pos_ in {'VERB', 'AUX', 'ADJ'}:
            candidates = [child for child in node.children
                          if child.pos_ in _NOMINAL and not _unit(child)
                          and child.i not in span_indexes and child.dep_ in _ARGUMENT_PRIORITY]
            if candidates:
                chosen = min(candidates, key=lambda child: (_ARGUMENT_PRIORITY[child.dep_], child.i))
                return _lemma(chosen)
            return _lemma(node)
        if node.head == node:
            break
        node = node.head
    return '' if _unit(head) or head.i in span_indexes else _lemma(head)


def _contexts(sentence):
    doc = sentence.doc
    i = 0
    while i < len(doc):
        value, end = _number_span(doc, i)
        if value is None:
            i += 1
            continue
        indexes = set(range(i, end))
        external = [token for token in doc[i:end] if token.head.i not in indexes]
        anchor = next((token for token in external if token.dep_ == 'nummod'),
                      external[-1] if external else doc[end - 1])
        head = anchor.head
        unit = _unit(head)
        if not unit:
            # Currency signs usually precede the span; percentages follow it.
            neighbours = ([doc[i - 1]] if i else []) + ([doc[end]] if end < len(doc) else [])
            unit = next((_unit(token) for token in neighbours if _unit(token)), '')
        yield value, _referent(head, indexes), unit
        i = end


def contextual_numbers(sentence: ProcessedSentence) -> Counter:
    """Multiset of quantity/referent/unit tuples; each occurrence is retained."""
    return Counter(sentence._cached('contextual_numbers', lambda: tuple(_contexts(sentence))))


def contextual_number_overlap(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    """Multiset Dice, 1 with no quantities on either side, 0 with quantities on one side."""
    left, right = contextual_numbers(s1), contextual_numbers(s2)
    denominator = sum(left.values()) + sum(right.values())
    return 2 * sum((left & right).values()) / denominator if denominator else 1.0
