"""String/sequence similarity measures (UKP, SemEval 2012).

Greedy String Tiling (Wise, 1996) finds a set of shared, non-overlapping contiguous
runs ("tiles"), longest first. Unlike n-grams or LCS it is robust to reordered
chunks: "in 2003 the law was passed" vs "the law was passed in 2003" is almost fully
tiled. It works on any token sequence: characters (as UKP/DKPro), words or lemmas.

Also here: the rest of UKP's string group (longest common subsequence and substring)
and character n-grams.
"""
from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
from typing import Hashable, List, Sequence, Tuple

from .jaccard_similarities import jaccard_similarity
from .preprocessing import ProcessedSentence

Tile = Tuple[int, int, int]  # (start in a, start in b, length)


def greedy_string_tiling(a: Sequence[Hashable], b: Sequence[Hashable], min_match: int = 3) -> List[Tile]:
    """Wise's GST: repeatedly mark the longest unmarked common runs until none >= min_match."""
    marked_a, marked_b = [False] * len(a), [False] * len(b)
    positions_b = defaultdict(list)
    for j, item in enumerate(b):
        positions_b[item].append(j)

    tiles = []
    while True:
        max_match = min_match
        matches = []
        for i in range(len(a)):
            if marked_a[i]:
                continue
            # Only start comparisons where the first items agree.
            for j in positions_b.get(a[i], ()):
                if marked_b[j]:
                    continue
                k = 0
                while (i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]
                       and not marked_a[i + k] and not marked_b[j + k]):
                    k += 1
                if k > max_match:
                    matches, max_match = [(i, j, k)], k
                elif k == max_match:
                    matches.append((i, j, k))

        for i, j, k in matches:
            # Skip matches occluded by a tile marked earlier in this same pass.
            if any(marked_a[i:i + k]) or any(marked_b[j:j + k]):
                continue
            for x in range(k):
                marked_a[i + x] = marked_b[j + x] = True
            tiles.append((i, j, k))

        if max_match == min_match:
            # This pass already marked the shortest allowed tiles; nothing longer is left.
            return tiles


def gst_similarity_sequences(a: Sequence[Hashable], b: Sequence[Hashable], min_match: int = 3) -> float:
    """Proportion of both sequences covered by tiles: 2 * coverage / (|a| + |b|)."""
    if not a and not b:
        return float('nan')
    coverage = sum(k for _, _, k in greedy_string_tiling(a, b, min_match))
    return 2 * coverage / (len(a) + len(b))


def _sequence(sentence: ProcessedSentence, unit: str) -> Sequence[Hashable]:
    if unit == 'char':
        # Lowercased words joined by single spaces (punctuation removed).
        return ' '.join(sentence.words())
    return sentence.lemmas() if unit == 'lemma' else sentence.words()


def gst_similarity(s1: ProcessedSentence, s2: ProcessedSentence, unit: str = 'lemma',
                   min_match: int = 2) -> float:
    """GST over 'char', 'word' or 'lemma' sequences.

    Sensible min_match: 2-3 for words/lemmas (1 degenerates into order-free word
    overlap), around 3-5 for characters (DKPro's default is 3).
    """
    return gst_similarity_sequences(_sequence(s1, unit), _sequence(s2, unit), min_match)


# ---------------------------------------------------------------------------
# Longest common subsequence / substring
# ---------------------------------------------------------------------------

def lcs_length(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    """Longest common subsequence length, bit-parallel (Allison & Dix, 1986).

    Each bit of v tracks one position of a, so a row of the usual dynamic programme
    becomes a few integer operations: fast in pure Python even for characters.
    """
    if not a or not b:
        return 0
    masks = defaultdict(int)
    for i, item in enumerate(a):
        masks[item] |= 1 << i
    full = (1 << len(a)) - 1
    v = full
    for item in b:
        u = v & masks.get(item, 0)
        v = ((v + u) | (v - u)) & full
    return len(a) - bin(v).count('1')


def longest_common_substring_length(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    # With no junk heuristics, difflib's longest matching block is the longest common substring.
    return SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size


# UKP used two normalisations for LCS: by the mean and by the longer length.
NORMALISATIONS = {
    'mean': lambda k, a, b: 2 * k / (len(a) + len(b)),
    'max': lambda k, a, b: k / max(len(a), len(b)),
}


def lcs_similarity(s1: ProcessedSentence, s2: ProcessedSentence, unit: str = 'char', norm: str = 'mean') -> float:
    """Longest common subsequence: tolerates insertions and deletions, but not reordering."""
    a, b = _sequence(s1, unit), _sequence(s2, unit)
    if not a and not b:
        return float('nan')
    return NORMALISATIONS[norm](lcs_length(a, b), a, b)


def longest_common_substring_similarity(s1: ProcessedSentence, s2: ProcessedSentence, unit: str = 'char',
                                        norm: str = 'mean') -> float:
    """Longest contiguous run shared by both sentences."""
    a, b = _sequence(s1, unit), _sequence(s2, unit)
    if not a and not b:
        return float('nan')
    return NORMALISATIONS[norm](longest_common_substring_length(a, b), a, b)


# ---------------------------------------------------------------------------
# Character n-grams
# ---------------------------------------------------------------------------

def char_ngram_similarity(s1: ProcessedSentence, s2: ProcessedSentence, n: int = 3) -> float:
    """Jaccard over character n-grams of the lowercased words (UKP used n = 2-5).

    Gives partial credit for shared stems and inflections ("regulation" vs
    "regulations") and for typos, which whole-token matching misses.
    """
    a, b = _sequence(s1, 'char'), _sequence(s2, 'char')
    return jaccard_similarity({a[i:i + n] for i in range(len(a) - n + 1)},
                              {b[i:i + n] for i in range(len(b) - n + 1)})
