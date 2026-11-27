"""Predicate roles and contradiction scope without WordNet/model downloads."""
import math
import unittest
from unittest.mock import patch

import spacy
from spacy.tokens import Doc

from sts import predicate_features as pf
from sts.preprocessing import ProcessedSentence


class PredicateFeaturesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = spacy.blank('en').vocab

    def setUp(self):
        pf._lexical_similarity.cache_clear()
        self.word_patch = patch('sts.predicate_features.word_similarity', side_effect=self.word_similarity)
        self.antonym_patch = patch('sts.predicate_features._verb_antonyms', side_effect=
                                  lambda a, b: {a, b} == {'increase', 'decrease'})
        self.word_patch.start()
        self.antonym_patch.start()
        self.addCleanup(self.word_patch.stop)
        self.addCleanup(self.antonym_patch.stop)
        self.addCleanup(pf._lexical_similarity.cache_clear)

    @staticmethod
    def word_similarity(a, pos_a, b, pos_b, measure):
        return float(pos_a == pos_b and (a == b or {a, b} == {'buy', 'purchase'}))

    def sentence(self, words, heads, deps, lemmas, pos):
        doc = Doc(self.vocab, words=words, heads=heads, deps=deps, lemmas=lemmas, pos=pos)
        text = ' '.join(words)
        return ProcessedSentence(text, text, doc)

    def buy(self, subject='John', negated=False, verb='buy', object_='car'):
        if negated:
            # Exercise negation attached to the auxiliary rather than to buy.
            return self.sentence([subject, 'did', 'not', verb, object_], [3, 3, 1, 3, 3],
                                 ['nsubj', 'aux', 'neg', 'ROOT', 'dobj'],
                                 [subject, 'do', 'not', verb, object_],
                                 ['PROPN', 'AUX', 'PART', 'VERB', 'NOUN'])
        return self.sentence([subject, verb, object_], [1, 1, 1], ['nsubj', 'ROOT', 'dobj'],
                             [subject, verb, object_], ['PROPN', 'VERB', 'NOUN'])

    def test_active_and_passive_match(self):
        active = self.buy()
        passive = self.sentence(['car', 'was', 'bought', 'by', 'John'], [2, 2, 2, 2, 3],
                                ['nsubjpass', 'auxpass', 'ROOT', 'agent', 'pobj'],
                                ['car', 'be', 'buy', 'by', 'John'],
                                ['NOUN', 'AUX', 'VERB', 'ADP', 'PROPN'])
        self.assertEqual(pf.predicate_argument_similarity(active, passive), 1.0)
        self.assertEqual(pf.local_contradiction(active, passive), 0.0)

    def test_subject_object_reversal_reduces_score(self):
        left = self.sentence(['dogs', 'chase', 'cats'], [1, 1, 1], ['nsubj', 'ROOT', 'dobj'],
                             ['dog', 'chase', 'cat'], ['NOUN', 'VERB', 'NOUN'])
        right = self.sentence(['cats', 'chase', 'dogs'], [1, 1, 1], ['nsubj', 'ROOT', 'dobj'],
                              ['cat', 'chase', 'dog'], ['NOUN', 'VERB', 'NOUN'])
        self.assertAlmostEqual(pf.predicate_argument_similarity(left, right), 1 / 3)

    def test_local_negation_and_synonym(self):
        left, right = self.buy(), self.buy(negated=True, verb='purchase')
        pair = pf.prepare_predicates(left, right)
        self.assertEqual(pair.similarity(), 1.0)
        self.assertEqual(pair.contradiction(), 1.0)
        self.assertEqual(pf.local_contradiction(right, left), 1.0)
        self.assertIs(pair, pf.prepare_predicates(right, left))

    def test_distinct_proper_subjects_are_not_contradictions(self):
        left, right = self.buy(), self.buy(subject='Mary', negated=True)
        self.assertEqual(pf.local_contradiction(left, right), 0.0)
        self.assertAlmostEqual(pf.predicate_argument_similarity(left, right), 2 / 3)

    def test_proper_names_are_exact_only(self):
        with patch('sts.predicate_features.word_similarity', side_effect=AssertionError('WordNet used')):
            self.assertEqual(pf._role_similarity((('john', 'proper'),), (('mary', 'proper'),)), 0.0)
            self.assertEqual(pf._role_similarity((('john', 'proper'),), (('john', 'proper'),)), 1.0)

    def test_antonyms_with_corresponding_arguments(self):
        sentences = [self.sentence(['Prices', verb], [1, 1], ['nsubj', 'ROOT'],
                                   ['price', verb], ['NOUN', 'VERB'])
                     for verb in ('increase', 'decrease')]
        self.assertEqual(pf.local_contradiction(*sentences), 1.0)
        self.assertEqual(pf.local_contradiction(*reversed(sentences)), 1.0)

    def test_negated_antonym_is_not_automatically_a_contradiction(self):
        a = self.sentence(['Prices', 'increase'], [1, 1], ['nsubj', 'ROOT'],
                          ['price', 'increase'], ['NOUN', 'VERB'])
        b = self.sentence(['Prices', 'do', 'not', 'decrease'], [3, 3, 3, 3],
                          ['nsubj', 'aux', 'neg', 'ROOT'], ['price', 'do', 'not', 'decrease'],
                          ['NOUN', 'AUX', 'PART', 'VERB'])
        self.assertEqual(pf.local_contradiction(a, b), 0.0)

    def test_missing_argument_rejects_contradiction(self):
        unknown_subject = self.sentence(['not', 'buy', 'car'], [1, 1, 1],
                                        ['neg', 'ROOT', 'dobj'], ['not', 'buy', 'car'],
                                        ['PART', 'VERB', 'NOUN'])
        self.assertEqual(pf.local_contradiction(self.buy(), unknown_subject), 0.0)

    def test_empty_and_auxiliary_only_predicates(self):
        empty = self.sentence(['car', 'is', 'red'], [2, 2, 2], ['nsubj', 'cop', 'ROOT'],
                              ['car', 'be', 'red'], ['NOUN', 'AUX', 'ADJ'])
        self.assertTrue(math.isnan(pf.predicate_argument_similarity(empty, empty)))
        self.assertEqual(pf.predicate_argument_similarity(empty, self.buy()), 0.0)
        self.assertEqual(pf.local_contradiction(empty, self.buy()), 0.0)

    def test_roles_absent_on_both_sides_are_not_rewarded(self):
        a = self.sentence(['run'], [0], ['ROOT'], ['run'], ['VERB'])
        b = self.sentence(['sleep'], [0], ['ROOT'], ['sleep'], ['VERB'])
        self.assertEqual(pf.predicate_argument_similarity(a, a), 1.0)
        self.assertEqual(pf.predicate_argument_similarity(a, b), 0.0)
        self.assertEqual(pf.local_contradiction(a, b), 0.0)

    def test_each_predicate_retains_its_arguments(self):
        def clauses(first_verb, first_object, second_verb, second_object):
            return self.sentence(['John', first_verb, first_object, 'Mary', second_verb, second_object],
                                 [1, 1, 1, 4, 1, 4],
                                 ['nsubj', 'ROOT', 'dobj', 'nsubj', 'conj', 'dobj'],
                                 ['John', first_verb, first_object, 'Mary', second_verb, second_object],
                                 ['PROPN', 'VERB', 'NOUN', 'PROPN', 'VERB', 'NOUN'])
        a = clauses('buy', 'car', 'sell', 'house')
        b = clauses('sell', 'house', 'buy', 'car')
        self.assertEqual(pf.predicate_argument_similarity(a, a), 1.0)
        self.assertLess(pf.predicate_argument_similarity(a, b), 1.0)

    def test_coordinated_subject_inheritance(self):
        sentence = self.sentence(['John', 'buys', 'car', 'and', 'sells', 'house'],
                                  [1, 1, 1, 4, 1, 4],
                                  ['nsubj', 'ROOT', 'dobj', 'cc', 'conj', 'dobj'],
                                  ['John', 'buy', 'car', 'and', 'sell', 'house'],
                                  ['PROPN', 'VERB', 'NOUN', 'CCONJ', 'VERB', 'NOUN'])
        predicates = pf._extract(sentence)
        self.assertTrue(all(predicate.subjects == (('john', 'proper'),) for predicate in predicates))

    def test_duplicate_arguments_cannot_reuse_a_single_match(self):
        self.assertAlmostEqual(pf._role_similarity((('dog', 'n'), ('dog', 'n')),
                                                 (('dog', 'n'),)), 2 / 3)

    def test_passive_conj_does_not_invent_active_parent_as_agent(self):
        sentence = self.sentence(['John', 'buys', 'car', 'and', 'house', 'was', 'sold'],
                                  [1, 1, 1, 6, 6, 6, 1],
                                  ['nsubj', 'ROOT', 'dobj', 'cc', 'nsubjpass', 'auxpass', 'conj'],
                                  ['John', 'buy', 'car', 'and', 'house', 'be', 'sell'],
                                  ['PROPN', 'VERB', 'NOUN', 'CCONJ', 'NOUN', 'AUX', 'VERB'])
        sold = next(predicate for predicate in pf._extract(sentence) if predicate.verb[0] == 'sell')
        self.assertEqual(sold.subjects, ())
        self.assertEqual(sold.objects, (('house', 'n'),))

    def test_simple_subject_control_inherits_without_inventing_object_control(self):
        sentence = self.sentence(['John', 'wants', 'to', 'buy', 'car'], [1, 1, 3, 1, 3],
                                  ['nsubj', 'ROOT', 'aux', 'xcomp', 'dobj'],
                                  ['John', 'want', 'to', 'buy', 'car'],
                                  ['PROPN', 'VERB', 'PART', 'VERB', 'NOUN'])
        predicates = pf._extract(sentence)
        self.assertTrue(all(predicate.subjects == (('john', 'proper'),) for predicate in predicates))

    def test_wrappers_use_full_doc_for_stopword_free_view(self):
        a, b = self.buy(), self.buy(negated=True)
        self.assertEqual(pf.predicate_argument_similarity(a, b),
                         pf.predicate_argument_similarity(a.nostop, b.nostop))
        self.assertEqual(pf.local_contradiction(a, b), pf.local_contradiction(a.nostop, b.nostop))


if __name__ == '__main__':
    unittest.main()
