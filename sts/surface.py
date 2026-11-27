"""Surface features (TakeLab, SemEval 2012): numbers and sentence length.

Length features are not similarities: they describe the pair, so the regressor can
weigh the overlap features (half the words shared means more in a long pair than a
short one). Number features catch mismatches like "rose 5%" vs "rose 7%", which
barely move word overlap.
"""
from __future__ import annotations

import math
from typing import Set

from .preprocessing import ProcessedSentence


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

def numbers(s: ProcessedSentence) -> Set[str]:
    """Numbers in the sentence, normalised so "5,000" and "5000.0" both become "5000"."""
    out = set()
    for t in s.doc:  # the full doc: number words like "two" are stopwords
        if not t.like_num:
            continue
        text = t.lower_.replace(',', '')
        try:
            value = float(text)
            text = str(int(value)) if value.is_integer() else str(value)
        except ValueError:
            pass  # number words such as "ten" are kept as they are
        out.add(text)
    return out


def number_log_count(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    """log(1 + |N1| + |N2|): tells the model how much the other number features matter."""
    return math.log(1 + len(numbers(s1)) + len(numbers(s2)))


def number_overlap(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    """2|N1 & N2| / (|N1| + |N2|); 1.0 when neither sentence has numbers (nothing disagrees)."""
    n1, n2 = numbers(s1), numbers(s2)
    if not n1 and not n2:
        return 1.0
    return 2 * len(n1 & n2) / (len(n1) + len(n2))


def number_subset(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    """1.0 if one sentence's numbers are all contained in the other's."""
    n1, n2 = numbers(s1), numbers(s2)
    return float(n1 <= n2 or n2 <= n1)


# ---------------------------------------------------------------------------
# Length (in words; s.nostop gives content-word lengths)
# ---------------------------------------------------------------------------

def length_mean(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    return (len(s1.words()) + len(s2.words())) / 2


def length_abs_diff(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    return float(abs(len(s1.words()) - len(s2.words())))


def length_ratio(s1: ProcessedSentence, s2: ProcessedSentence) -> float:
    """Shorter length over longer: 1.0 for equal lengths."""
    l1, l2 = len(s1.words()), len(s2.words())
    if max(l1, l2) == 0:
        return float('nan')
    return min(l1, l2) / max(l1, l2)
