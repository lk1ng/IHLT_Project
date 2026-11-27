"""Validate LightGBM on the previously frozen predicate feature subset.

    python -m sts.validate_lightgbm --jobs 4 --out results/predicate_lightgbm

The existing 48-setting grid uses ten train folds. Alignment/coverage IDF is
refitted within each fold; the chosen configuration is saved before loading test.
Feature selection is held fixed, so CV is conditional on the earlier experiments.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import lightgbm
import nltk
import numpy as np
import pandas as pd
import sklearn
import spacy
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import KFold, ParameterGrid
from threadpoolctl import threadpool_limits

from .feature_experiments import (FOLDS, SEED, NEW_FEATURES, extra_features,
                                  fit_weights, prepare_pairs)
from .models import META_COLUMNS, MODELS, RESULTS_DIR, load_features, pearson, predict, test_scores
from .preprocessing import get_nlp

EXPERIMENT_DIR = RESULTS_DIR / 'predicate_lightgbm'
FEATURE_MANIFEST = RESULTS_DIR / 'predicate_extensions' / 'selected_features.json'
PROTOCOL = (
    'The earlier selected feature list is frozen; only LightGBM hyperparameters '
    'are chosen with train Pearson using KFold(10, shuffle=True, random_state=0). '
    'Alignment and coverage IDF is fitted on both training-fold sentence columns, '
    'retaining duplicates, then applied to fit and validation rows. Contextual '
    'numbers are label-independent; predicate/contradiction values use their '
    'existing caches. Original 148 features retain train-wide IDF. CV is conditional '
    'on earlier feature/ablation selection, not a nested estimate of the complete '
    'procedure. CV predictions are raw; final test predictions are clipped to [0, 5]. '
    'Parameters and features are saved before reading test; full training uses '
    'cached features computed with full-train IDF. Test is reported once and is '
    'not used to choose between HGB and LightGBM.'
)


def evaluate_fold(fold, fit, valid, base, features, gold, problems, numbers, weights, grid):
    started, rows = time.monotonic(), []
    with threadpool_limits(limits=1):
        matrix = base.copy()
        extra = extra_features(problems, numbers, weights)
        for index, name in enumerate(NEW_FEATURES):
            if name in features:
                matrix[:, features.index(name)] = extra[:, index]
        frame = pd.DataFrame(matrix, columns=features)
        for candidate, params in enumerate(grid):
            model = clone(MODELS['lgbm'][0]).set_params(**params, n_jobs=1)
            model.fit(frame.iloc[fit], gold[fit])
            rows.append({'fold': fold, 'candidate': candidate,
                         'pearson': float(pearson(gold[valid], model.predict(frame.iloc[valid])))})
    print(f'Fold {fold:2}: {len(grid)} LightGBM settings '
          f'({time.monotonic() - started:.1f}s)', flush=True)
    return rows


def run(out_dir=EXPERIMENT_DIR, jobs=4):
    started, out_dir = time.monotonic(), Path(out_dir)
    if jobs == 0:
        raise ValueError('jobs must not be zero')
    protected = [RESULTS_DIR] + [RESULTS_DIR / name for name in
                                ('feature_selection', 'feature_extensions', 'predicate_extensions', 'lightgbm')]
    if out_dir.resolve() in {path.resolve() for path in protected}:
        raise ValueError('Use a separate output directory to preserve existing results')
    source = json.loads(FEATURE_MANIFEST.read_text())
    features = source['features']
    if not features or len(features) != len(set(features)):
        raise ValueError('The frozen feature list must be nonempty and unique')
    train = load_features('train')  # Also validates metadata of both extension caches.
    base, gold = train[features].to_numpy(dtype=float), train['gs'].to_numpy(dtype=float)
    first, second, problems, numbers = prepare_pairs(train, 'train')
    splits = list(KFold(FOLDS, shuffle=True, random_state=SEED).split(base))
    weights = [fit_weights(first, second, fit) for fit, _ in splits]
    grid = list(ParameterGrid(MODELS['lgbm'][1]))
    print(f'Train: {len(train)} pairs, {len(features)} frozen features; '
          f'{len(grid)} settings across {FOLDS} folds.', flush=True)
    results = Parallel(n_jobs=jobs)(
        delayed(evaluate_fold)(fold, fit, valid, base, features, gold, problems,
                               numbers, fold_weights, grid)
        for fold, ((fit, valid), fold_weights) in enumerate(zip(splits, weights), start=1))
    scores = pd.DataFrame([row for rows in results for row in rows])
    if not np.isfinite(scores['pearson']).all():
        raise ValueError('Every fold/candidate must produce finite Pearson correlation')
    summary = scores.groupby('candidate', sort=False).agg(
        cv10=('pearson', 'mean'), cv_std=('pearson', 'std'))
    summary['cv_se'] = summary['cv_std'] / np.sqrt(FOLDS)
    best_candidate = int(summary['cv10'].idxmax())
    best_params, best_cv = grid[best_candidate], float(summary.loc[best_candidate, 'cv10'])
    summary['params'] = [json.dumps(grid[index], sort_keys=True) for index in summary.index]
    summary['selected'] = summary.index == best_candidate
    model = clone(MODELS['lgbm'][0]).set_params(**best_params, n_jobs=1)
    manifest = {
        'model': 'lgbm', 'features': features, 'n_features': len(features),
        'feature_manifest': str(FEATURE_MANIFEST), 'model_params': model.get_params(),
        'best_params': best_params, 'cv10': best_cv, 'best_candidate': best_candidate,
        'grid_size': len(grid), 'folds': FOLDS, 'random_state': SEED,
        'fold_scores': scores[scores['candidate'] == best_candidate].to_dict('records'),
        'protocol': PROTOCOL,
        'versions': {'python': platform.python_version(), 'lightgbm': lightgbm.__version__,
                     'scikit-learn': sklearn.__version__, 'numpy': np.__version__,
                     'pandas': pd.__version__, 'nltk': nltk.__version__, 'spacy': spacy.__version__,
                     'spacy_model': get_nlp().meta['name'],
                     'spacy_model_version': get_nlp().meta['version']},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_dir / 'cv_scores_folds.csv', index=False)
    summary.to_csv(out_dir / 'cv_summary.csv', index_label='candidate')
    (out_dir / 'selected_model.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Frozen train-CV choice: Pearson={best_cv:.5f}, params={best_params}. '
          'Now fitting full train and evaluating test.', flush=True)

    with threadpool_limits(limits=1):
        model.fit(train[features], train['gs'])
        test = load_features('test')
        pred = predict(model, test[features])
    row = {'feature_set': 'predicate selected', 'model': 'lgbm', 'n_features': len(features),
           'cv10': best_cv, **test_scores(test['gs'], pred, test['dataset']),
           'best_params': best_params, 'secs': round(time.monotonic() - started, 1)}
    pd.DataFrame([row]).to_csv(out_dir / 'model_results.csv', index=False)
    predictions = test[META_COLUMNS].copy()
    predictions['predicate selected | lgbm'] = pred
    predictions.to_csv(out_dir / 'predictions_test.csv', index=False)
    print(f'Test ALL={row["test:ALL"]:.5f}. Written to {out_dir} in {row["secs"]}s.', flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=EXPERIMENT_DIR)
    parser.add_argument('--jobs', type=int, default=4, help='parallel fold workers (default: 4)')
    args = parser.parse_args()
    if args.jobs == 0:
        parser.error('jobs must not be zero')
    run(args.out, args.jobs)
