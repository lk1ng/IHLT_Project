"""Standardised sentence pre-processing for the STS project.

Every similarity module works on `ProcessedSentence` objects, so each sentence is
normalised and run through spaCy exactly once (spaCy is the expensive step), and
all metrics see the same tokens.

Typical use:
    s1, s2 = preprocess_many([sentence_1, sentence_2])
    s1.words(), s1.lemmas(drop_stopwords=True), s1.entities()
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Set, Tuple

import spacy
from spacy.tokens import Doc, Span, Token

SPACY_MODEL = "en_core_web_sm"

_nlp = None


def get_nlp():
    # Load lazily so importing this module is cheap.
    global _nlp
    if _nlp is None:
        _nlp = spacy.load(SPACY_MODEL)
    return _nlp


# ---------------------------------------------------------------------------
# Text normalisation (largely following TakeLab, SemEval 2012)
# ---------------------------------------------------------------------------

# Order matters: irregular negations must be expanded before the generic n't rule.
_CONTRACTIONS = [
    (re.compile(r"\bwon't\b", re.I), "will not"),
    (re.compile(r"\bcan't\b", re.I), "can not"),
    (re.compile(r"\bshan't\b", re.I), "shall not"),
    (re.compile(r"n't\b", re.I), " not"),
    (re.compile(r"'m\b", re.I), " am"),
    (re.compile(r"'re\b", re.I), " are"),
    (re.compile(r"'ve\b", re.I), " have"),
    (re.compile(r"'ll\b", re.I), " will"),
    # 's and 'd are ambiguous (is/has/possessive, would/had), so they are left to spaCy.
]

# "US$ 5", "$US 5" -> "$ 5"
_CURRENCY = re.compile(r"\bUS\s?\$|\$\s?US\b")
# TakeLab deletes hyphens and slashes outright; replacing with a space keeps
# "well-known" and "well known" comparable.
_HYPHENS_SLASHES = re.compile(r"[-/]")
_ANGLE_BRACKETS = re.compile(r"[<>]")
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Surface-level clean-up applied before tokenisation."""
    for pattern, replacement in _CONTRACTIONS:
        text = pattern.sub(replacement, text)
    text = _CURRENCY.sub("$", text)
    text = _HYPHENS_SLASHES.sub(" ", text)
    text = _ANGLE_BRACKETS.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


# ---------------------------------------------------------------------------
# Tag mapping
# ---------------------------------------------------------------------------

# Penn Treebank tag -> WordNet POS letter (from the Lexical Semantics / WSD labs).
# Proper nouns are deliberately excluded: they rarely have useful synsets and are
# better handled as named entities.
PENN_TO_WORDNET = {
    'NN': 'n', 'NNS': 'n',
    'JJ': 'a', 'JJR': 'a', 'JJS': 'a',
    'VB': 'v', 'VBD': 'v', 'VBG': 'v', 'VBN': 'v', 'VBP': 'v', 'VBZ': 'v',
    'RB': 'r', 'RBR': 'r', 'RBS': 'r',
}


def wordnet_pos(tag: str) -> Optional[str]:
    return PENN_TO_WORDNET.get(tag)


# ---------------------------------------------------------------------------
# Processed sentence
# ---------------------------------------------------------------------------

@dataclass
class ProcessedSentence:
    raw: str
    text: str  # normalised text that was fed to spaCy
    doc: Doc

    def tokens(self, *, alnum_only: bool = False, drop_stopwords: bool = False) -> List[Token]:
        """Tokens with punctuation and whitespace removed, plus optional filters."""
        out = []
        for token in self.doc:
            if token.is_punct or token.is_space:
                continue
            if alnum_only and not token.text.isalnum():
                continue
            if drop_stopwords and token.is_stop:
                continue
            out.append(token)
        return out

    def words(self, *, drop_stopwords: bool = False) -> List[str]:
        # Lowercased alphanumeric tokens (numbers kept: they carry meaning in STS).
        return [t.lower_ for t in self.tokens(alnum_only=True, drop_stopwords=drop_stopwords)]

    def lemmas(self, *, drop_stopwords: bool = False) -> List[str]:
        # Lowercasing may merge "Apple" with "apple", but also fixes sentence-initial
        # words that spaCy mistakes for proper nouns; on balance it helps.
        return [t.lemma_.lower() for t in self.tokens(drop_stopwords=drop_stopwords) if t.lemma_]

    def pos_tagged(self, *, drop_stopwords: bool = False) -> List[Tuple[str, str]]:
        """(lowercased lemma, Penn tag) pairs."""
        return [(t.lemma_.lower(), t.tag_) for t in self.tokens(drop_stopwords=drop_stopwords) if t.lemma_]

    def content_tokens(self) -> List[Token]:
        """Alphabetic, non-stopword tokens with a WordNet POS: the candidates for WSD."""
        return [t for t in self.doc if t.is_alpha and not t.is_stop and wordnet_pos(t.tag_)]

    def entities(self) -> Set[Tuple[str, str]]:
        # Casefold so "Nato" and "NATO" match, but keep the entity type.
        return {normalized_entity(ent) for ent in self.doc.ents}

    def units(self) -> Iterable[object]:
        """Yield each named-entity span as one unit, and every other token on its own."""
        entities_by_start = {ent.start: ent for ent in self.doc.ents}
        i = 0
        while i < len(self.doc):
            if i in entities_by_start:
                ent = entities_by_start[i]
                yield ent
                i = ent.end
            else:
                yield self.doc[i]
                i += 1


def normalized_entity(ent: Span) -> Tuple[str, str]:
    return ent.text.strip().casefold(), ent.label_


def preprocess(sentence: str, *, normalize: bool = True) -> ProcessedSentence:
    text = normalize_text(sentence) if normalize else sentence
    return ProcessedSentence(sentence, text, get_nlp()(text))


def preprocess_many(sentences: Iterable[str], *, normalize: bool = True,
                    batch_size: int = 256) -> List[ProcessedSentence]:
    """Batch version of `preprocess` using nlp.pipe, much faster on whole datasets."""
    sentences = list(sentences)
    texts = [normalize_text(s) if normalize else s for s in sentences]
    docs = get_nlp().pipe(texts, batch_size=batch_size)
    return [ProcessedSentence(raw, text, doc) for raw, text, doc in zip(sentences, texts, docs)]
