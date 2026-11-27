from __future__ import annotations

from .preprocessing import ProcessedSentence

# normalize_text already expands "n't" to "not" and "can't" to "can not".
NEGATIONS = {'not', 'no', 'never', 'nothing', 'none', 'nobody', 'nowhere', 'neither', 'nor', 'cannot'}


def is_negated(s: ProcessedSentence) -> bool:
    # Reads the full doc, so it works the same on s.nostop (negations are stopwords).
    return any(t.lower_ in NEGATIONS for t in s.doc)


def negation_mismatch(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    """0.0 if exactly one of the sentences is negated, else 1.0."""
    return float(is_negated(s1) == is_negated(s2))
