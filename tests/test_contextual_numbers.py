"""Dependency fixtures verify number semantics without a downloaded spaCy model."""
import unittest

import spacy
from spacy.tokens import Doc

from sts.contextual_numbers import contextual_number_overlap, contextual_numbers
from sts.preprocessing import ProcessedSentence
from sts.surface import number_overlap


class ContextualNumbersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = spacy.blank('en').vocab

    def sentence(self, words, heads, deps, lemmas=None, pos=None):
        doc = Doc(self.vocab, words=words, heads=heads, deps=deps,
                  lemmas=lemmas or [word.lower() for word in words],
                  pos=pos or ['NUM' if word.isnumeric() else 'NOUN' for word in words])
        text = ' '.join(words)
        return ProcessedSentence(text, text, doc)

    def animals(self, first='two', second='three'):
        return self.sentence([first, 'dogs', 'chase', second, 'cats'],
                             [1, 2, 2, 4, 2], ['nummod', 'nsubj', 'ROOT', 'nummod', 'dobj'],
                             [first, 'dog', 'chase', second, 'cat'],
                             ['NUM', 'NOUN', 'VERB', 'NUM', 'NOUN'])

    def test_same_number_inventory_with_different_referents(self):
        left, right = self.animals(), self.animals('three', 'two')
        self.assertEqual(number_overlap(left, right), 1.0)
        self.assertEqual(contextual_number_overlap(left, right), 0.0)
        self.assertEqual(contextual_number_overlap(right, left), 0.0)

    def test_number_words_match_digits_and_stopword_views(self):
        words, digits = self.animals(), self.animals('2', '3')
        self.assertEqual(contextual_number_overlap(words, digits), 1.0)
        self.assertEqual(contextual_number_overlap(words.nostop, digits.nostop), 1.0)

    def test_compound_number_and_comma_decimal(self):
        compound = self.sentence(['one', 'hundred', 'and', 'twenty', 'two', 'dogs'],
                                 [1, 5, 1, 4, 1, 5],
                                 ['compound', 'nummod', 'cc', 'compound', 'compound', 'ROOT'],
                                 ['one', 'hundred', 'and', 'twenty', 'two', 'dog'],
                                 ['NUM', 'NUM', 'CCONJ', 'NUM', 'NUM', 'NOUN'])
        digits = self.sentence(['122.0', 'dogs'], [1, 1], ['nummod', 'ROOT'],
                               ['122.0', 'dog'], ['NUM', 'NOUN'])
        self.assertEqual(contextual_number_overlap(compound, digits), 1.0)
        comma = self.sentence(['5,000', 'dogs'], [1, 1], ['nummod', 'ROOT'],
                              ['5,000', 'dog'], ['NUM', 'NOUN'])
        decimal = self.sentence(['5000.0', 'dogs'], [1, 1], ['nummod', 'ROOT'],
                                ['5000.0', 'dog'], ['NUM', 'NOUN'])
        self.assertEqual(contextual_number_overlap(comma, decimal), 1.0)

    def test_conjunction_of_quantities_is_not_added(self):
        sentence = self.sentence(['two', 'and', 'three', 'dogs'], [3, 0, 0, 3],
                                  ['nummod', 'cc', 'conj', 'ROOT'],
                                  ['two', 'and', 'three', 'dog'], ['NUM', 'CCONJ', 'NUM', 'NOUN'])
        contexts = contextual_numbers(sentence)
        self.assertEqual(sum(contexts.values()), 2)
        self.assertEqual({number for number, _, _ in contexts}, {'2', '3'})

    def test_explicit_zero_is_not_an_omitted_scale_multiplier(self):
        for zero in ('0', 'zero'):
            for scale in ('hundred', 'million'):
                with self.subTest(zero=zero, scale=scale):
                    sentence = self.sentence([zero, scale, 'dogs'], [1, 2, 2],
                                              ['compound', 'nummod', 'ROOT'],
                                              [zero, scale, 'dog'], ['NUM', 'NUM', 'NOUN'])
                    self.assertEqual(contextual_numbers(sentence), {('0', 'dog', ''): 1})
        bare = self.sentence(['million', 'dogs'], [1, 1], ['nummod', 'ROOT'],
                             ['million', 'dog'], ['NUM', 'NOUN'])
        self.assertEqual(contextual_numbers(bare), {('1000000', 'dog', ''): 1})

    def test_percent_and_symbol_share_unit_and_referent(self):
        sentences = []
        for percent, tag in [('percent', 'NOUN'), ('%', 'SYM')]:
            sentences.append(self.sentence(['Prices', 'rose', '5', percent],
                                            [1, 1, 3, 1], ['nsubj', 'ROOT', 'nummod', 'npadvmod'],
                                            ['price', 'rise', '5', percent],
                                            ['NOUN', 'VERB', 'NUM', tag]))
        self.assertEqual(contextual_numbers(sentences[0]), {('5', 'price', 'percent'): 1})
        self.assertEqual(contextual_number_overlap(*sentences), 1.0)

    def test_currency_sign_matches_unit_word(self):
        sign = self.sentence(['John', 'paid', '$', '5'], [1, 1, 3, 1],
                             ['nsubj', 'ROOT', 'nmod', 'dobj'],
                             ['John', 'pay', '$', '5'], ['PROPN', 'VERB', 'SYM', 'NUM'])
        word = self.sentence(['John', 'paid', 'five', 'dollars'], [1, 1, 3, 1],
                             ['nsubj', 'ROOT', 'nummod', 'dobj'],
                             ['John', 'pay', 'five', 'dollar'], ['PROPN', 'VERB', 'NUM', 'NOUN'])
        self.assertEqual(contextual_number_overlap(sign, word), 1.0)

    def test_unit_of_referent(self):
        sentence = self.sentence(['5', 'kilograms', 'of', 'rice'], [1, 1, 1, 2],
                                  ['nummod', 'ROOT', 'prep', 'pobj'],
                                  ['5', 'kilogram', 'of', 'rice'], ['NUM', 'NOUN', 'ADP', 'NOUN'])
        self.assertEqual(contextual_numbers(sentence), {('5', 'rice', 'kg'): 1})

    def test_multiset_retains_repeated_quantities(self):
        once = self.sentence(['two', 'dogs'], [1, 1], ['nummod', 'ROOT'],
                              ['two', 'dog'], ['NUM', 'NOUN'])
        twice = self.sentence(['two', 'dogs', 'and', 'two', 'dogs'], [1, 1, 1, 4, 1],
                               ['nummod', 'ROOT', 'cc', 'nummod', 'conj'],
                               ['two', 'dog', 'and', 'two', 'dog'],
                               ['NUM', 'NOUN', 'CCONJ', 'NUM', 'NOUN'])
        self.assertAlmostEqual(contextual_number_overlap(once, twice), 2 / 3)
        self.assertEqual(contextual_number_overlap(twice, once), contextual_number_overlap(once, twice))

    def test_absent_numbers(self):
        no_numbers = self.sentence(['dogs', 'run'], [1, 1], ['nsubj', 'ROOT'],
                                   ['dog', 'run'], ['NOUN', 'VERB'])
        self.assertEqual(contextual_number_overlap(no_numbers, no_numbers), 1.0)
        self.assertEqual(contextual_number_overlap(no_numbers, self.animals()), 0.0)


if __name__ == '__main__':
    unittest.main()
