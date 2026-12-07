"""Standardised sentence pre-processing for the STS project.

Every similarity module works on `ProcessedSentence` objects, so each sentence is
normalised and run through spaCy exactly once (spaCy is the expensive step), and
all metrics see the same tokens.

Typical use:
    s1, s2 = preprocess_many([sentence_1, sentence_2])
    s1.words(), s1.lemmas(), s1.entities()
    s1.nostop.lemmas()   # same parse, stopwords removed

Stopword removal happens after parsing, never before: spaCy needs the full sentence
to tag, lemmatise and parse correctly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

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

@dataclass(eq=False)
class ProcessedSentence:
    """A parsed sentence with cached token-level views.

    The token-level views (tokens, words, lemmas, pos_tagged, pos_tags) exclude
    stopwords when `drop_stopwords` is set. Use `s.nostop` to get that variant of a
    sentence: it shares the spaCy parse, so it costs no extra parsing.

    Doc-level views (doc, content_tokens, entities, units) are the same in both
    variants, so metrics built only on them give identical results either way.
    """
    raw: str
    text: str  # normalised text that was fed to spaCy
    doc: Doc
    drop_stopwords: bool = False
    _cache: Dict[object, object] = field(default_factory=dict, repr=False)

    @property
    def nostop(self) -> 'ProcessedSentence':
        if self.drop_stopwords:
            return self
        if 'nostop' not in self._cache:
            self._cache['nostop'] = ProcessedSentence(self.raw, self.text, self.doc, drop_stopwords=True)
        return self._cache['nostop']

    def _cached(self, key: object, compute: Callable[[], Tuple]) -> Tuple:
        # Views are computed once per sentence; tuples so  cached values can't be mutated.
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    def tokens(self, *, alnum_only: bool = False) -> Tuple[Token, ...]:
        """Tokens without punctuation and whitespace (and stopwords, if dropped)."""
        def compute():
            return tuple(t for t in self.doc
                         if not (t.is_punct or t.is_space)
                         and not (alnum_only and not t.text.isalnum())
                         and not (self.drop_stopwords and t.is_stop))
        return self._cached(('tokens', alnum_only), compute)

    def words(self) -> Tuple[str, ...]:
        # Lowercased alphanumeric tokens (numbers kept: they carry meaning in STS).
        return self._cached('words', lambda: tuple(t.lower_ for t in self.tokens(alnum_only=True)))

    def lemmas(self) -> Tuple[str, ...]:
        # Lowercasing may merge "Apple" with "apple", but also fixes sentence-initial
        # words that spaCy mistakes for proper nouns; on balance it helps.
        return self._cached('lemmas', lambda: tuple(t.lemma_.lower() for t in self.tokens() if t.lemma_))

    def pos_tagged(self) -> Tuple[Tuple[str, str], ...]:
        """(lowercased lemma, Penn tag) pairs."""
        return self._cached('pos_tagged',
                            lambda: tuple((t.lemma_.lower(), t.tag_) for t in self.tokens() if t.lemma_))

    def pos_tags(self, *, coarse: bool = False) -> Tuple[str, ...]:
        """POS tag sequence: Penn Treebank tags, or Universal POS if coarse."""
        return self._cached(('pos_tags', coarse),
                            lambda: tuple(t.pos_ if coarse else t.tag_ for t in self.tokens()))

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
