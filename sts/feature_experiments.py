"""Compare three complementary features added to the saved 40-feature HGB set.

    python -m sts.feature_experiments --jobs 4 --out results/feature_extensions

A = semantic_alignment_idf, C = content_coverage_min, N = contextual_number_overlap.
All eight ablations share ten train folds and fixed HGB settings. New alignment
features use IDF fitted separately inside each fold; existing feature CSVs are
reused. Selection is saved before test is loaded. These CV scores are conditional
on the previously selected 40 features, not nested estimates of the full pipeline.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import nltk
import spacy
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .alignment import prepare_alignment
from .contextual_numbers import contextual_number_overlap
from .models import META_COLUMNS, RESULTS_DIR, pearson, predict, test_scores
from .preprocessing import get_nlp, preprocess_many
from .select_features import HGB_PARAMS, reference_model
from .weighting import WordWeights

EXPERIMENT_DIR = RESULTS_DIR / 'feature_extensions'
BASE_MANIFEST = RESULTS_DIR / 'feature_selection' / 'selected_features.json'
NEW_FEATURES = ['semantic_alignment_idf', 'content_coverage_min', 'contextual_number_overlap']
ABLATIONS = {
    'baseline': (), '+A': (0,), '+C': (1,), '+N': (2,),
    '+AC': (0, 1), '+AN': (0, 2), '+CN': (1, 2), '+ACN': (0, 1, 2),
}
FOLDS, SEED, TIE_TOLERANCE = 10, 0, 1e-4
PROTOCOL = (
    'Eight ablations use identical KFold(10, shuffle=True, random_state=0) folds '
    'and fixed HGB settings. New alignment/coverage IDF is fitted on both sentence '
    'columns of each training fold, retaining repeated sentences; validation '
    'sentences and test never contribute to IDF. Existing features retain their '
    'original train-wide IDF. CV is conditional on the previously selected base '
    'features; neither their selection nor ablation selection is fully nested. '
    'Raw predictions are used for CV Pearson, and test predictions are clipped '
    'to [0, 5], following the existing runner. The chosen list is frozen before '
    'reading test. Baseline and all-three test runs are fixed diagnostics.'
)


def prepare_pairs(frame, split):
    """Parse unique texts once; prepare label-independent alignment and numbers."""
    texts = list(dict.fromkeys(frame['s1'].tolist() + frame['s2'].tolist()))
    print(f'{split}: parsing {len(texts)} unique sentences for {len(frame)} pairs.', flush=True)
    parsed = dict(zip(texts, preprocess_many(texts)))
    first = [parsed[text] for text in frame['s1']]
    second = [parsed[text] for text in frame['s2']]
    problems, numbers = [], []
    for index, (a, b) in enumerate(zip(first, second), start=1):
        problems.append(prepare_alignment(a, b))
        numbers.append(contextual_number_overlap(a, b))
        if index % 250 == 0 or index == len(frame):
            print(f'{split}: prepared {index}/{len(frame)} pairs.', flush=True)
    return first, second, problems, np.asarray(numbers, dtype=float)


def fit_weights(first, second, indices):
    """Count both sentence occurrences in each fit pair, including duplicates."""
    sentences = [first[index] for index in indices] + [second[index] for index in indices]
    return WordWeights.fit(sentences, unit='lemma')


def extra_features(problems, numbers, weights):
    values = np.asarray([problem.score(weights) for problem in problems], dtype=float)
    return np.column_stack((values, numbers))


def evaluate_fold(fold, fit, valid, base, gold, problems, numbers, weights):
    started = time.monotonic()
    rows = []
    with threadpool_limits(limits=1):
        extra = extra_features(problems, numbers, weights)
        for name, additions in ABLATIONS.items():
            matrix = np.column_stack((base, extra[:, additions])) if additions else base
            model = reference_model().fit(matrix[fit], gold[fit])
            rows.append({'fold': fold, 'ablation': name, 'n_features': matrix.shape[1],
                         'pearson': float(pearson(gold[valid], model.predict(matrix[valid]))),
                         'n_iter': int(model.n_iter_)})
    scores = ', '.join(f'{row["ablation"]}={row["pearson"]:.4f}' for row in rows)
    print(f'Fold {fold:2}: {scores} ({time.monotonic() - started:.1f}s)', flush=True)
    return rows


def run(out_dir=EXPERIMENT_DIR, jobs=4):
    started = time.monotonic()
    out_dir = Path(out_dir)
    if jobs == 0:
        raise ValueError('jobs must not be zero')
    if out_dir.resolve() in {RESULTS_DIR.resolve(), BASE_MANIFEST.parent.resolve()}:
        raise ValueError('Use a separate output directory to preserve the input artifacts')
    out_dir.mkdir(parents=True, exist_ok=True)
    base_manifest = json.loads(BASE_MANIFEST.read_text())
    base_features = base_manifest['features']
    if not base_features or len(set(base_features)) != len(base_features):
        raise ValueError('The baseline manifest must contain a nonempty, unique feature list')
    train = pd.read_csv(RESULTS_DIR / 'features_train.csv', keep_default_na=True)
    all_features = list(train.columns.drop(META_COLUMNS))
    if set(NEW_FEATURES) & set(train.columns):
        raise ValueError('Input CSVs already contain the new features')
    base = train[base_features].to_numpy(dtype=float)
    gold = train['gs'].to_numpy(dtype=float)
    first, second, problems, numbers = prepare_pairs(train, 'train')
    splits = list(KFold(FOLDS, shuffle=True, random_state=SEED).split(base))
    # Fit weights here: workers receive no spaCy Docs, only small counters/arrays.
    fold_weights = [fit_weights(first, second, fit) for fit, _ in splits]
    print(f'Evaluating {len(ABLATIONS)} ablations across {FOLDS} folds; '
          f'baseline has {len(base_features)} features.', flush=True)
    results = Parallel(n_jobs=jobs)(
        delayed(evaluate_fold)(fold, fit, valid, base, gold, problems, numbers, weights)
        for fold, ((fit, valid), weights) in enumerate(zip(splits, fold_weights), start=1))
    fold_scores = pd.DataFrame([row for rows in results for row in rows])
    baseline = fold_scores[fold_scores['ablation'] == 'baseline'].set_index('fold')['pearson']
    fold_scores['baseline_pearson'] = fold_scores['fold'].map(baseline)
    fold_scores['difference'] = fold_scores['pearson'] - fold_scores['baseline_pearson']
    summary = fold_scores.groupby('ablation', sort=False).agg(
        n_features=('n_features', 'first'), cv10=('pearson', 'mean'),
        cv_std=('pearson', 'std'), mean_difference=('difference', 'mean'))
    summary['cv_se'] = summary['cv_std'] / np.sqrt(FOLDS)
    best_cv = float(summary['cv10'].max())
    if not np.isfinite(best_cv) or not np.isfinite(summary['cv10']).all():
        raise ValueError('Every ablation must have finite CV scores')
    candidates = summary[summary['cv10'] >= best_cv - TIE_TOLERANCE]
    chosen = candidates.sort_values(['n_features', 'cv10'], ascending=[True, False],
                                    kind='stable').index[0]
    selected = base_features + [NEW_FEATURES[index] for index in ABLATIONS[chosen]]
    summary['selected'] = summary.index == chosen
    fold_scores.to_csv(out_dir / 'cv_scores_folds.csv', index=False)
    summary.to_csv(out_dir / 'cv_results.csv', index_label='ablation')
    manifest = {
        'model': 'hgb', 'model_params': reference_model().get_params(),
        'n_features': len(selected), 'features': selected, 'selected_ablation': chosen,
        'baseline_features': base_features, 'new_features': NEW_FEATURES,
        'baseline_manifest': str(BASE_MANIFEST), 'folds': FOLDS, 'random_state': SEED,
        'tie_tolerance': TIE_TOLERANCE, 'best_cv': best_cv,
        'baseline_cv': float(summary.loc['baseline', 'cv10']),
        'selection_cv': float(summary.loc[chosen, 'cv10']),
        'fold_scores': fold_scores[fold_scores['ablation'] == chosen].to_dict('records'),
        'protocol': PROTOCOL,
        'versions': {'python': platform.python_version(), 'scikit-learn': sklearn.__version__,
                     'numpy': np.__version__, 'pandas': pd.__version__,
                     'spacy': spacy.__version__, 'spacy_model': get_nlp().meta['name'],
                     'spacy_model_version': get_nlp().meta['version'], 'nltk': nltk.__version__},
    }
    selection = {**manifest, 'cv_results': summary.reset_index().to_dict('records'),
                 'all_fold_scores': fold_scores.to_dict('records')}
    # Freeze the decision before loading test sentences or labels.
    (out_dir / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    (out_dir / 'selected_features.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('\nTrain-only ablations:\n' + summary.round(5).to_string(), flush=True)
    print(f'Frozen: {chosen}, {len(selected)} features. Now loading test.', flush=True)

    full_weights = fit_weights(first, second, np.arange(len(train)))
    full_train_extra = extra_features(problems, numbers, full_weights)
    test = pd.read_csv(RESULTS_DIR / 'features_test.csv', keep_default_na=True)
    _, _, test_problems, test_numbers = prepare_pairs(test, 'test')
    test_extra = extra_features(test_problems, test_numbers, full_weights)
    for split, frame, extra in (('train', train, full_train_extra), ('test', test, test_extra)):
        new = pd.DataFrame(extra, columns=NEW_FEATURES, index=frame.index)
        new.join(frame[META_COLUMNS]).to_csv(out_dir / f'new_features_{split}.csv', index=False)
        frame[all_features].join(new).join(frame[META_COLUMNS]).to_csv(
            out_dir / f'features_{split}.csv', index=False)

    predictions, test_rows = test[META_COLUMNS].copy(), []
    train_extended = pd.concat([train[base_features],
                               pd.DataFrame(full_train_extra, columns=NEW_FEATURES)], axis=1)
    test_extended = pd.concat([test[base_features],
                              pd.DataFrame(test_extra, columns=NEW_FEATURES)], axis=1)
    with threadpool_limits(limits=1):
        for name in dict.fromkeys(['baseline', chosen, '+ACN']):
            fit_started = time.monotonic()
            columns = base_features + [NEW_FEATURES[index] for index in ABLATIONS[name]]
            model = reference_model().fit(train_extended[columns], train['gs'])
            pred = predict(model, test_extended[columns])
            predictions[f'{name} | hgb'] = pred
            row = {'feature_set': name, 'model': 'hgb', 'n_features': len(columns),
                   'selected': name == chosen, 'cv10': float(summary.loc[name, 'cv10']),
                   **test_scores(test['gs'], pred, test['dataset']),
                   'best_params': HGB_PARAMS, 'n_iter': int(model.n_iter_),
                   'secs': round(time.monotonic() - fit_started, 1)}
            test_rows.append(row)
            print(f'{name:8} n={len(columns):2} test ALL={row["test:ALL"]:.4f}', flush=True)
    pd.DataFrame(test_rows).to_csv(out_dir / 'model_results.csv', index=False)
    predictions.to_csv(out_dir / 'predictions_test.csv', index=False)
    print(f'Written to {out_dir} in {time.monotonic() - started:.1f}s.', flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=EXPERIMENT_DIR)
    parser.add_argument('--jobs', type=int, default=4, help='parallel CV workers (default: 4)')
    args = parser.parse_args()
    if args.jobs == 0:
        parser.error('jobs must not be zero')
    run(args.out, args.jobs)
