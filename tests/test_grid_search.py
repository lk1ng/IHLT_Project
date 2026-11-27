"""Search planning, checkpoint integrity and train/test boundaries without fitting."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone

from sts import grid_search as search
from sts.models import MODELS
from sts.search_grids import get_candidates


class GridSearchTests(unittest.TestCase):
    @staticmethod
    def training_frame():
        return pd.DataFrame({
            'signal': [0.1, 0.2, 0.3, 0.4],
            'semantic_alignment_idf': [0.2, 0.3, 0.4, 0.5],
            's1': ['a', 'b', 'c', 'd'], 's2': ['e', 'f', 'g', 'h'],
            'gs': [0., 1., 2., 3.], 'dataset': ['one', 'two', 'one', 'two'],
        })

    @staticmethod
    def write_manifest(directory):
        path = directory / 'features.json'
        path.write_text(json.dumps({'features': ['signal', 'semantic_alignment_idf']}))
        return path

    def test_grids_are_unique_valid_and_preserve_original_configurations(self):
        counts = {'ridge': (5, 13), 'svr': (36, 180),
                  'hgb': (24, 183), 'lgbm': (48, 340)}
        for name, (original_count, wide_count) in counts.items():
            with self.subTest(model=name):
                original, wide = get_candidates(name, 'original'), get_candidates(name, 'wide')
                self.assertEqual(len(original), original_count)
                self.assertEqual(len(wide), wide_count)
                canonical = {tuple(sorted(params.items())) for params in wide}
                self.assertEqual(len(canonical), wide_count)
                estimator = MODELS[name][0]
                defaults = estimator.get_params()
                for params in original + wide:
                    clone(estimator).set_params(**params)  # Validate parameter names; never fit.
                keys = set(wide[0])
                for params in original:
                    effective = {key: params.get(key, defaults[key]) for key in keys}
                    self.assertIn(tuple(sorted(effective.items())), canonical)

    def test_dry_run_never_fits_prepares_nlp_loads_test_or_creates_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest, out_dir = self.write_manifest(directory), directory / 'new_output'
            with patch.object(search, 'load_features', return_value=self.training_frame()) as load, \
                 patch.object(search, 'clone', side_effect=AssertionError('Fitting path reached')) as cloning, \
                 patch.object(search, 'prepare_pairs', side_effect=AssertionError('NLP reached')) as nlp, \
                 patch.object(search, 'prepare_fold_matrices', side_effect=AssertionError('Preparation reached')), \
                 patch.object(search, 'evaluate_winners', side_effect=AssertionError('Test reached')), \
                 redirect_stdout(io.StringIO()):
                result = search.run(models=('ridge',), profile='original', manifest=manifest,
                                    out_dir=out_dir, jobs=2, folds=2,
                                    evaluate_test=True, dry_run=True)
            self.assertEqual(result, {'fits': 10, 'features': 2, 'candidates': {'ridge': 5}})
            load.assert_called_once_with('train')
            cloning.assert_not_called()
            nlp.assert_not_called()
            self.assertFalse(out_dir.exists())

    def test_worker_count_does_not_change_resume_signature(self):
        class PlannedStop(Exception):
            pass

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest, out_dir = self.write_manifest(directory), directory / 'not_created'
            with patch.object(search, 'load_features', return_value=self.training_frame()), \
                 patch.object(search, 'versions', return_value={'fixture': '1'}), \
                 patch.object(search, 'SOURCE_FILES', ()), \
                 patch.object(search, 'initialize_output', side_effect=PlannedStop) as initialize, \
                 patch.object(search, 'clone', side_effect=AssertionError('Fitting reached')), \
                 redirect_stdout(io.StringIO()):
                for jobs in (1, 4):
                    with self.assertRaises(PlannedStop):
                        search.run(models=('ridge',), profile='original', manifest=manifest,
                                   out_dir=out_dir, jobs=jobs, folds=2)
            first, second = [call.args[1] for call in initialize.call_args_list]
            self.assertEqual(first, second)
            self.assertFalse(out_dir.exists())

    def test_resume_preserves_checkpoints_and_rejects_incompatible_signatures(self):
        signature = {'features': ['signal', 'semantic_alignment_idf'], 'folds': 2,
                     'seed': 0, 'train_hash': 'original-data', 'versions': {'fixture': '1'},
                     'candidates': {'ridge': [{'ridge__alpha': 1.0}]}}
        with tempfile.TemporaryDirectory() as temporary:
            out_dir = Path(temporary) / 'search'
            search.initialize_output(out_dir, signature, resume=False)
            marker = out_dir / 'checkpoints' / 'preserved.csv'
            marker.write_text('completed checkpoint\n')
            search.initialize_output(out_dir, copy.deepcopy(signature), resume=True)
            self.assertEqual(marker.read_text(), 'completed checkpoint\n')
            with self.assertRaises(FileExistsError):
                search.initialize_output(out_dir, signature, resume=False)
            changes = {'features': list(reversed(signature['features'])), 'folds': 3,
                       'seed': 1, 'train_hash': 'changed-data', 'versions': {'fixture': '2'},
                       'candidates': {'ridge': [{'ridge__alpha': 10.0}]}}
            for key, value in changes.items():
                with self.subTest(changed=key):
                    changed = copy.deepcopy(signature)
                    changed[key] = value
                    with self.assertRaisesRegex(ValueError, 'Cannot resume'):
                        search.initialize_output(out_dir, changed, resume=True)
            self.assertEqual(json.loads((out_dir / 'search_manifest.json').read_text()), signature)
            self.assertEqual(marker.read_text(), 'completed checkpoint\n')

    def test_checkpoint_accepts_completed_and_failed_records_but_rejects_corruption(self):
        good = {'candidate': 0, 'fold': 1, 'pearson': 0.8, 'status': 'ok',
                'fit_seconds': 0.01, 'error': ''}
        failed = {**good, 'candidate': 1, 'pearson': np.nan, 'status': 'failed',
                  'error': 'RuntimeError: interrupted candidate'}
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / 'fold.csv'
            search.atomic_csv(checkpoint, pd.DataFrame([good, failed]))
            records = search.load_checkpoint(checkpoint, count=2, fold=1)
            self.assertEqual(set(records), {0, 1})
            self.assertAlmostEqual(float(records[0]['pearson']), 0.8)
            self.assertEqual(records[1]['status'], 'failed')
            corruptions = [
                [good, good], [{**good, 'candidate': -1}], [{**good, 'candidate': 2}],
                [{**good, 'candidate': 0.5}], [{**good, 'fold': 2}],
                [{**good, 'status': 'pending'}], [{**good, 'pearson': np.nan}],
                [{**good, 'pearson': np.inf}], [{**good, 'pearson': 1.01}],
            ]
            for rows in corruptions:
                with self.subTest(rows=rows):
                    search.atomic_csv(checkpoint, pd.DataFrame(rows))
                    with self.assertRaises(ValueError):
                        search.load_checkpoint(checkpoint, count=2, fold=1)

    def test_completed_fold_is_reused_without_loading_matrix_or_fitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / 'fold.csv'
            rows = pd.DataFrame([{'candidate': 0, 'fold': 1, 'pearson': 0.8, 'status': 'ok'},
                                 {'candidate': 1, 'fold': 1, 'pearson': 0.7, 'status': 'ok'}])
            search.atomic_csv(checkpoint, rows)
            before = checkpoint.read_bytes()
            with patch.object(search.np, 'load', side_effect=AssertionError('Matrix loaded')), \
                 patch.object(search, 'clone', side_effect=AssertionError('Fitting reached')), \
                 redirect_stdout(io.StringIO()):
                search.search_fold('ridge', 1, np.array([0, 1]), np.array([2, 3]),
                                   Path(temporary) / 'absent.npy', ['signal'],
                                   np.array([0., 1., 2., 3.]),
                                   [{'ridge__alpha': 1.0}, {'ridge__alpha': 10.0}], checkpoint, 1)
            self.assertEqual(checkpoint.read_bytes(), before)

    def test_incomplete_failed_or_wrong_fold_candidates_cannot_win(self):
        candidates = [{'alpha': index} for index in range(6)]
        rows = [
            (0, 1, 0.6, 'ok'), (0, 2, 0.8, 'ok'),
            (1, 1, 0.99, 'ok'),
            (2, 1, 0.99, 'ok'), (2, 2, 0.99, 'failed'),
            (3, 0, 0.99, 'ok'), (3, 1, 0.99, 'ok'),
            (4, 1, 0.99, 'ok'), (4, 2, np.nan, 'ok'),
            (5, 1, 0.5, 'ok'), (5, 2, 0.6, 'ok'),
        ]
        scores = pd.DataFrame(rows, columns=['candidate', 'fold', 'pearson', 'status'])
        summary, winner = search.summarize(scores, candidates, folds=2)
        self.assertEqual(winner, 0)
        self.assertAlmostEqual(summary.loc[0, 'cv_mean'], 0.7)
        self.assertEqual(int(summary['selected'].sum()), 1)
        for index in (1, 2, 3, 4):
            self.assertFalse(summary.loc[index, 'complete'])
            self.assertTrue(np.isnan(summary.loc[index, 'cv_mean']))

    def test_no_winner_is_reported_without_a_complete_candidate(self):
        scores = pd.DataFrame([{'candidate': 0, 'fold': 1, 'pearson': 0.99, 'status': 'ok'}])
        with self.assertRaisesRegex(RuntimeError, 'No candidate completed'):
            search.summarize(scores, [{'alpha': 1.0}], folds=2)

    def test_atomic_outputs_keep_complete_payloads_and_existing_json_on_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            json_path, csv_path = directory / 'winner.json', directory / 'scores.csv'
            payload = {'features': ['signal'], 'models': {'ridge': {'cv_mean': 0.8}}}
            search.atomic_json(json_path, payload)
            with self.assertRaises(ValueError):
                search.atomic_json(json_path, {'invalid_score': np.nan})
            self.assertEqual(json.loads(json_path.read_text()), payload)
            frame = pd.DataFrame({'candidate': [0, 1], 'fold': [1, 1],
                                  'pearson': [0.8, 0.7], 'status': ['ok', 'ok']})
            search.atomic_csv(csv_path, frame)
            pd.testing.assert_frame_equal(pd.read_csv(csv_path), frame)
            self.assertFalse(json_path.with_suffix('.json.tmp').exists())
            self.assertFalse(csv_path.with_suffix('.csv.tmp').exists())

    def test_all_model_choices_are_frozen_before_test_evaluation_callback(self):
        def checkpoint_only(name, fold, fit, valid, matrix_path, features, gold,
                            candidates, checkpoint, log_every):
            search.atomic_csv(checkpoint, pd.DataFrame([
                {'candidate': 0, 'fold': fold, 'pearson': 0.7 + 0.01 * fold, 'status': 'ok'}]))

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest, out_dir = self.write_manifest(directory), directory / 'search'

            def verify_frozen(output, train, features, winners):
                saved = json.loads((output / 'best_models.json').read_text())
                self.assertEqual(set(saved['models']), {'ridge', 'svr'})
                self.assertEqual(saved['models'], winners)
                self.assertEqual(saved['features'], features)
                self.assertEqual(saved['folds'], 2)

            with patch.object(search, 'load_features', return_value=self.training_frame()) as load, \
                 patch.object(search, 'get_candidates', side_effect=lambda name, _: get_candidates(name, 'original')[:1]), \
                 patch.object(search, 'versions', return_value={'fixture': '1'}), \
                 patch.object(search, 'SOURCE_FILES', ()), \
                 patch.object(search, 'prepare_fold_matrices', return_value=[directory / 'fold1.npy', directory / 'fold2.npy']), \
                 patch.object(search, 'search_fold', side_effect=checkpoint_only), \
                 patch.object(search, 'clone', side_effect=AssertionError('Real fitting reached')), \
                 patch.object(search, 'evaluate_winners', side_effect=verify_frozen) as evaluate, \
                 redirect_stdout(io.StringIO()):
                search.run(models=('ridge', 'svr'), profile='original', manifest=manifest,
                           out_dir=out_dir, jobs=1, folds=2, evaluate_test=True)
            evaluate.assert_called_once()
            load.assert_called_once_with('train')


if __name__ == '__main__':
    unittest.main()
