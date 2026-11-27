"""OOF assembly, selection and test boundaries without fitting real estimators."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from sts import domain_models as domains
from sts.domain_experts import KNOWN_DATASETS, build_strategies, required_groups


class DomainModelsTests(unittest.TestCase):
    @staticmethod
    def frame(per_domain=2, features=('feature',)):
        labels = np.repeat(KNOWN_DATASETS, per_domain)
        size = len(labels)
        frame = pd.DataFrame({name: np.arange(size, dtype=float) for name in features})
        frame['s1'] = [f'first {index}' for index in range(size)]
        frame['s2'] = [f'second {index}' for index in range(size)]
        frame['gs'] = np.linspace(0, 5, size)
        frame['dataset'] = labels
        return frame

    @staticmethod
    def params_file(directory, features):
        path = directory / 'parameters.json'
        path.write_text(json.dumps({'features': list(features),
                                    'models': {'hgb': {'best_params': {}},
                                               'lgbm': {'best_params': {}}}}))
        return path

    def test_dry_run_counts_work_without_training_nlp_test_or_outputs(self):
        features = [f'feature_{index}' for index in range(43)] + ['semantic_alignment_idf']
        train = self.frame(per_domain=240, features=features)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            params, out_dir = self.params_file(directory, features), directory / 'not_created'
            with patch.object(domains, 'load_features', return_value=train) as load, \
                 patch.object(domains, 'prepare_fold_matrices', side_effect=AssertionError('NLP preparation reached')), \
                 patch.object(domains, 'clone', side_effect=AssertionError('Fitting reached')), \
                 patch.object(domains, 'evaluate_test', side_effect=AssertionError('Test reached')), \
                 redirect_stdout(io.StringIO()):
                result = domains.run(params_path=params, out_dir=out_dir, dry_run=True, test=True)
            self.assertEqual(result, {'fits': 100, 'strategies': 18, 'features': 44})
            load.assert_called_once_with('train')
            self.assertFalse(out_dir.exists())

    def test_training_groups_cannot_include_validation_rows(self):
        labels = np.array(['MSRpar', 'MSRvid', 'SMTeuroparl'] * 3)
        fit = np.array([8, 1, 6, 3])
        valid = np.array([0, 2, 4, 5, 7])
        actual = domains.group_indices(fit, labels, ('MSRpar', 'SMTeuroparl'))
        np.testing.assert_array_equal(actual, [8, 6, 3])
        self.assertTrue(set(actual) <= set(fit))
        self.assertFalse(set(actual) & set(valid))

    def test_selection_uses_pooled_oof_and_conservative_near_ties(self):
        rows = pd.DataFrame([
            {'strategy': 'global', 'alpha': 0., 'n_experts': 0, 'oof_all': .81, 'cv_mean': .70},
            {'strategy': 'individual_0.25', 'alpha': .25, 'n_experts': 3, 'oof_all': .82, 'cv_mean': .60},
            {'strategy': 'grouped_0.5', 'alpha': .5, 'n_experts': 2, 'oof_all': .80, 'cv_mean': .99},
        ])
        self.assertEqual(domains.choose_strategy(rows)['strategy'], 'individual_0.25')
        rows.loc[0, 'oof_all'] = .81995
        self.assertEqual(domains.choose_strategy(rows)['strategy'], 'global')
        rows = rows.iloc[1:].copy()
        rows.loc[2, ['alpha', 'oof_all']] = [.25, .81995]
        self.assertEqual(domains.choose_strategy(rows)['strategy'], 'grouped_0.5')

    def test_oof_restores_row_positions_and_rejects_missing_or_invalid_folds(self):
        train = self.frame()
        full = build_strategies()
        strategies = [item for item in full if item['name'] in {'global', 'individual_0.5'}]
        groups = required_groups(strategies)
        splits = [(np.array([0, 2, 5]), np.array([4, 1, 3])),
                  (np.array([4, 1, 3]), np.array([0, 5, 2]))]
        global_values = np.array([.2, 1.4, 2.1, 2.7, 4.4, 4.8])
        offsets = {'MSRpar': .4, 'MSRvid': .8, 'SMTeuroparl': 1.2}
        with tempfile.TemporaryDirectory() as temporary:
            out_dir = Path(temporary)
            (out_dir / 'checkpoints').mkdir()

            def checkpoint(fold, valid=None, complete=None):
                expected = splits[fold - 1][1]
                values = np.array([global_values[expected] + (offsets[group[0]] if len(group) == 1 else 0)
                                   for group in groups])
                domains.atomic_checkpoint(
                    out_dir / 'checkpoints' / f'hgb_fold_{fold:02}.npz',
                    valid=expected if valid is None else valid, values=values,
                    available=np.ones(len(groups), dtype=bool),
                    complete=np.ones(len(groups), dtype=bool) if complete is None else complete,
                    counts=np.ones(len(groups), dtype=int))

            checkpoint(1)
            checkpoint(2)
            summary = domains.collect_oof(train, ['feature'], {'hgb': {}},
                                          strategies, groups, splits, out_dir)
            saved = pd.read_csv(out_dir / 'oof_predictions.csv')
            pd.testing.assert_frame_equal(saved[domains.META_COLUMNS], train[domains.META_COLUMNS])
            np.testing.assert_allclose(saved['hgb | global'], global_values)
            expected = global_values + np.array([.5 * offsets[name] for name in train['dataset']])
            np.testing.assert_allclose(saved['hgb | individual_0.5'], expected)
            self.assertAlmostEqual(summary.loc[summary.strategy == 'global', 'oof_all'].iloc[0],
                                   np.corrcoef(train.gs, global_values)[0, 1])
            checkpoint(1, valid=splits[0][1][::-1])
            with self.assertRaisesRegex(ValueError, 'Incomplete/invalid'):
                domains.collect_oof(train, ['feature'], {'hgb': {}}, strategies, groups, splits, out_dir)
            checkpoint(1)
            checkpoint(2, complete=np.zeros(len(groups), dtype=bool))
            with self.assertRaisesRegex(ValueError, 'Incomplete/invalid'):
                domains.collect_oof(train, ['feature'], {'hgb': {}}, strategies, groups, splits, out_dir)
            (out_dir / 'checkpoints' / 'hgb_fold_02.npz').unlink()
            with self.assertRaises(FileNotFoundError):
                domains.collect_oof(train, ['feature'], {'hgb': {}}, strategies, groups, splits, out_dir)
            duplicated = [splits[0], splits[0]]
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                domains.collect_oof(train, ['feature'], {'hgb': {}}, strategies, groups, duplicated, out_dir)

    def test_test_predictions_mix_raw_then_clip_once_and_unknown_domains_use_global(self):
        train = self.frame()
        test = train.iloc[:5].copy().reset_index(drop=True)
        test['dataset'] = ['MSRpar', 'MSRvid', 'SMTeuroparl', 'surprise.OnWN', 'surprise.SMTnews']
        strategy = next(item for item in build_strategies() if item['name'] == 'individual_0.5')
        groups = required_groups([strategy])
        raw = [np.array([-2., 2., 6., 4., 7.]), np.full(5, 6.),
               np.full(5, -4.), np.full(5, 2.)]
        estimators = []
        for values in raw:
            estimator = Mock()
            estimator.set_params.return_value = estimator
            estimator.fit.return_value = estimator
            estimator.predict.return_value = values
            estimators.append(estimator)
        manifest = {'selected_model': 'hgb', 'test_plans': [
            {'model': 'hgb', 'strategy': strategy, 'selected_within_model': True}]}
        summary = pd.DataFrame([{'model': 'hgb', 'strategy': strategy['name'], 'oof_all': .8}])
        with tempfile.TemporaryDirectory() as temporary:
            out_dir = Path(temporary)
            domains.atomic_json(out_dir / 'selected_strategy.json', manifest)
            with patch.object(domains, 'load_features', return_value=test) as load, \
                 patch.object(domains, 'clone', side_effect=estimators), \
                 patch.object(domains, 'test_scores', return_value={'test:ALL': .8}), \
                 redirect_stdout(io.StringIO()):
                domains.evaluate_test(out_dir, train, ['feature'], {'hgb': {}},
                                      groups, 1, manifest, summary)
            load.assert_called_once_with('test')
            saved = pd.read_csv(out_dir / 'predictions_test.csv')
            np.testing.assert_allclose(saved['hgb | individual_0.5'], [2., 0., 4., 4., 5.])
            for estimator in estimators:
                estimator.fit.assert_called_once()

    def test_test_evaluation_is_optional_and_all_choices_are_frozen_before_callback(self):
        train = self.frame()
        summary = pd.DataFrame([
            {'model': model, 'strategy': strategy, 'alpha': alpha, 'n_experts': count,
             'oof_all': score, 'cv_mean': .8}
            for model, strategy, alpha, count, score in [
                ('hgb', 'global', 0., 0, .70), ('hgb', 'individual_0.5', .5, 3, .72),
                ('lgbm', 'global', 0., 0, .73), ('lgbm', 'individual_0.5', .5, 3, .71)]])
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            params = self.params_file(directory, ['feature'])
            for evaluate in (False, True):
                with self.subTest(evaluate_test=evaluate):
                    out_dir = directory / str(evaluate)

                    def frozen_callback(output, train, features, parameters, groups, minimum,
                                        manifest, rows):
                        saved = json.loads((output / 'selected_strategy.json').read_text())
                        self.assertEqual(set(saved['models']), {'hgb', 'lgbm'})
                        self.assertEqual(saved['models'], manifest['models'])
                        self.assertEqual(saved['selected_model'], 'lgbm')
                        self.assertEqual(saved['selected_strategy'], 'global')

                    with patch.object(domains, 'load_features', return_value=train) as load, \
                         patch.object(domains, 'fingerprint', return_value={'fixture': True}), \
                         patch.object(domains, 'prepare_fold_matrices', return_value=[directory / 'unused1.npy', directory / 'unused2.npy']), \
                         patch.object(domains, 'fold_experts'), \
                         patch.object(domains, 'collect_oof', side_effect=lambda *args: summary.copy()), \
                         patch.object(domains, 'clone', side_effect=AssertionError('Real fitting reached')), \
                         patch.object(domains, 'evaluate_test', side_effect=frozen_callback) as callback, \
                         redirect_stdout(io.StringIO()):
                        domains.run(params_path=params, out_dir=out_dir, jobs=1, folds=2,
                                    minimum=1, test=evaluate)
                    load.assert_called_once_with('train')
                    if evaluate:
                        callback.assert_called_once()
                    else:
                        callback.assert_not_called()


if __name__ == '__main__':
    unittest.main()
