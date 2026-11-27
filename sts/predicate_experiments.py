"""Compare predicate and contradiction features against the saved 42-feature HGB set.

    python -m sts.predicate_experiments --jobs 4 --out results/predicate_extensions

P = predicate_argument_similarity, L = local_contradiction, A = semantic_alignment_idf.
Eight ablations share ten train folds and fixed HGB settings; --tune optionally
searches the existing HGB grid on the chosen combination. Alignment/coverage
IDF is refitted inside each training fold. The selected configuration is frozen
before test is read; CV remains conditional on the previously selected baseline.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import sklearn
import spacy
from joblib import Parallel, delayed
from sklearn.model_selection import KFold, ParameterGrid
from threadpoolctl import threadpool_limits

from .feature_experiments import (FOLDS, SEED, TIE_TOLERANCE, NEW_FEATURES as ALIGNMENT_FEATURES,
                                  extra_features, fit_weights, prepare_pairs)
from .models import META_COLUMNS, MODELS, RESULTS_DIR, pearson, predict, test_scores
from .predicate_features import prepare_predicates
from .preprocessing import get_nlp
from .select_features import HGB_PARAMS, reference_model

EXPERIMENT_DIR = RESULTS_DIR / 'predicate_extensions'
BASE_MANIFEST = RESULTS_DIR / 'feature_extensions' / 'selected_features.json'
PREDICATE_FEATURES = ['predicate_argument_similarity', 'local_contradiction']
ADDITIONS = ['semantic_alignment_idf', *PREDICATE_FEATURES]
BASELINE = 'baseline42'
ABLATIONS = {
    BASELINE: (), '+P': (1,), '+L': (2,), '+PL': (1, 2),
    '+A': (0,), '+AP': (0, 1), '+AL': (0, 2), '+APL': (0, 1, 2),
}
PROTOCOL = (
    'Eight ablations share KFold(10, shuffle=True, random_state=0) and fixed HGB '
    'settings. Alignment/coverage features, including baseline content_coverage_min, '
    'are recomputed using IDF fitted on both sentence occurrences of each training '
    'fold; repeated sentences are retained. Validation/test never contribute to '
    'IDF. Predicate similarity, contradictions and contextual numbers require no '
    'fitted corpus statistics. Original cached features retain train-wide IDF. '
    'Optional --tune compares the existing 24-setting HGB grid on the selected '
    'feature combination using the same folds and fold-specific IDF. CV is '
    'conditional on the previously selected 42 features and prior ablation '
    'choices; feature selection and tuning are not fully nested. CV Pearson uses raw predictions, '
    'test predictions are clipped to [0, 5]. The selected list is frozen before '
    'test is read. Baseline42, selected-fixed and +APL-fixed test evaluations '
    'are predeclared diagnostics; identical column/parameter combinations run once.'
)


def check_cache_metadata(frame, split):
    """Verify previous extension caches refer to the same original pairs/order."""
    path = BASE_MANIFEST.parent / f'new_features_{split}.csv'
    cached = pd.read_csv(path, keep_default_na=True)
    if not cached[META_COLUMNS].equals(frame[META_COLUMNS]):
        raise ValueError(f'Cached metadata does not match original {split} rows: {path}')


def predicate_values(first, second, split):
    values = []
    for index, (a, b) in enumerate(zip(first, second), start=1):
        pair = prepare_predicates(a, b)
        values.append((pair.similarity(), pair.contradiction()))
        if index % 250 == 0 or index == len(first):
            print(f'{split}: predicate features {index}/{len(first)} pairs.', flush=True)
    return np.asarray(values, dtype=float)


def candidate_matrix(base, original_names, baseline_features, alignment, predicates):
    """Preserve baseline order; replace its C/N columns with current fold values."""
    available = dict(zip(original_names, base.T))
    available.update(zip(ALIGNMENT_FEATURES, alignment.T))
    available.update(zip(PREDICATE_FEATURES, predicates.T))
    return np.column_stack([available[name] for name in baseline_features + ADDITIONS])


def evaluate_fold(fold, fit, valid, base, original_names, baseline_features, gold,
                  problems, numbers, weights, predicates):
    started, rows = time.monotonic(), []
    with threadpool_limits(limits=1):
        alignment = extra_features(problems, numbers, weights)
        complete = candidate_matrix(base, original_names, baseline_features, alignment, predicates)
        boundary = len(baseline_features)
        for name, additions in ABLATIONS.items():
            columns = list(range(boundary)) + [boundary + index for index in additions]
            matrix = complete[:, columns]
            model = reference_model().fit(matrix[fit], gold[fit])
            rows.append({'fold': fold, 'ablation': name, 'n_features': len(columns),
                         'pearson': float(pearson(gold[valid], model.predict(matrix[valid]))),
                         'n_iter': int(model.n_iter_)})
    scores = ', '.join(f'{row["ablation"]}={row["pearson"]:.4f}' for row in rows)
    print(f'Fold {fold:2}: {scores} ({time.monotonic() - started:.1f}s)', flush=True)
    return rows


def tune_fold(fold, fit, valid, base, original_names, baseline_features, gold,
              problems, numbers, weights, predicates, additions, grid):
    started, rows = time.monotonic(), []
    with threadpool_limits(limits=1):
        alignment = extra_features(problems, numbers, weights)
        complete = candidate_matrix(base, original_names, baseline_features, alignment, predicates)
        boundary = len(baseline_features)
        columns = list(range(boundary)) + [boundary + index for index in additions]
        matrix = complete[:, columns]
        for candidate, params in enumerate(grid):
            model = reference_model().set_params(**params).fit(matrix[fit], gold[fit])
            rows.append({'fold': fold, 'candidate': candidate,
                         'pearson': float(pearson(gold[valid], model.predict(matrix[valid]))),
                         'n_iter': int(model.n_iter_)})
    print(f'Tuning fold {fold:2}: {len(grid)} settings '
          f'({time.monotonic() - started:.1f}s)', flush=True)
    return rows


def diagnostic_plans(baseline_features, chosen, selected, tuned_params=None):
    """Deduplicate predeclared evaluations by ordered features and model settings."""
    requests = [(f'{BASELINE} fixed', baseline_features, HGB_PARAMS, 'baseline', False),
                (f'{chosen} fixed', selected, HGB_PARAMS, 'selected_fixed', tuned_params is None)]
    if tuned_params is not None:
        requests.append((f'{chosen} tuned', selected, tuned_params, 'selected_tuned', True))
    requests.append(('+APL fixed', baseline_features + ADDITIONS, HGB_PARAMS, 'all_five', False))
    unique = {}
    for name, columns, params, role, selected_flag in requests:
        full_params = reference_model().set_params(**params).get_params()
        key = (tuple(columns), json.dumps(full_params, sort_keys=True))
        if key not in unique:
            unique[key] = {'name': name, 'columns': columns, 'params': params,
                           'roles': [], 'selected': False}
        plan = unique[key]
        plan['roles'].append(role)
        if selected_flag:
            plan.update(name=name, selected=True)
    return list(unique.values())


def run(out_dir=EXPERIMENT_DIR, jobs=4, tune=False):
    started, out_dir = time.monotonic(), Path(out_dir)
    if jobs == 0:
        raise ValueError('jobs must not be zero')
    protected = {RESULTS_DIR, RESULTS_DIR / 'feature_selection', BASE_MANIFEST.parent}
    if out_dir.resolve() in {path.resolve() for path in protected}:
        raise ValueError('Use a separate output directory to preserve previous artifacts')
    baseline_manifest = json.loads(BASE_MANIFEST.read_text())
    baseline_features = baseline_manifest['features']
    if len(baseline_features) != len(set(baseline_features)) or not baseline_features:
        raise ValueError('Baseline features must be nonempty and unique')
    if set(ADDITIONS) & set(baseline_features):
        raise ValueError('A, P and L must be absent from the saved baseline')
    train = pd.read_csv(RESULTS_DIR / 'features_train.csv', keep_default_na=True)
    check_cache_metadata(train, 'train')
    # Rebuild the five additions even if evaluate has since included them in the
    # input CSV; exports must not join duplicate cached/full-train columns.
    additions = set(ALIGNMENT_FEATURES) | set(PREDICATE_FEATURES)
    original_features = [name for name in train.columns.drop(META_COLUMNS) if name not in additions]
    original_names = [name for name in baseline_features if name not in ALIGNMENT_FEATURES]
    base = train[original_names].to_numpy(dtype=float)
    gold = train['gs'].to_numpy(dtype=float)
    first, second, problems, numbers = prepare_pairs(train, 'train')
    predicates = predicate_values(first, second, 'train')
    splits = list(KFold(FOLDS, shuffle=True, random_state=SEED).split(base))
    # Only prepared arrays/counters reach workers; spaCy Docs stay in this process.
    weights = [fit_weights(first, second, fit) for fit, _ in splits]
    print(f'Evaluating {len(ABLATIONS)} ablations on {len(baseline_features)} baseline '
          f'features across {FOLDS} folds.', flush=True)
    results = Parallel(n_jobs=jobs)(
        delayed(evaluate_fold)(fold, fit, valid, base, original_names, baseline_features,
                               gold, problems, numbers, fold_weights, predicates)
        for fold, ((fit, valid), fold_weights) in enumerate(zip(splits, weights), start=1))
    scores = pd.DataFrame([row for rows in results for row in rows])
    baseline = scores[scores['ablation'] == BASELINE].set_index('fold')['pearson']
    scores['baseline_pearson'] = scores['fold'].map(baseline)
    scores['difference'] = scores['pearson'] - scores['baseline_pearson']
    summary = scores.groupby('ablation', sort=False).agg(
        n_features=('n_features', 'first'), cv10=('pearson', 'mean'),
        cv_std=('pearson', 'std'), mean_difference=('difference', 'mean'))
    summary['cv_se'] = summary['cv_std'] / np.sqrt(FOLDS)
    if not np.isfinite(summary['cv10']).all():
        raise ValueError('Every ablation must have finite CV scores')
    best_cv = float(summary['cv10'].max())
    candidates = summary[summary['cv10'] >= best_cv - TIE_TOLERANCE]
    chosen = candidates.sort_values(['n_features', 'cv10'], ascending=[True, False],
                                    kind='stable').index[0]
    selected = baseline_features + [ADDITIONS[index] for index in ABLATIONS[chosen]]
    summary['selected'] = summary.index == chosen
    out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_dir / 'cv_scores_folds.csv', index=False)
    summary.to_csv(out_dir / 'cv_results.csv', index_label='ablation')
    tuned_params, tuning_cv, tuned_fold_scores = None, None, None
    if tune:
        grid = list(ParameterGrid(MODELS['hgb'][1]))
        print(f'Tuning selected {chosen}: {len(grid)} HGB settings, {FOLDS} folds.', flush=True)
        tuning = Parallel(n_jobs=jobs)(
            delayed(tune_fold)(fold, fit, valid, base, original_names, baseline_features,
                               gold, problems, numbers, fold_weights, predicates,
                               ABLATIONS[chosen], grid)
            for fold, ((fit, valid), fold_weights) in enumerate(zip(splits, weights), start=1))
        tuning_folds = pd.DataFrame([row for rows in tuning for row in rows])
        tuning_summary = tuning_folds.groupby('candidate', sort=False).agg(
            cv10=('pearson', 'mean'), cv_std=('pearson', 'std'))
        if not np.isfinite(tuning_summary['cv10']).all():
            raise ValueError('Every tuning candidate must have finite CV scores')
        best_candidate = int(tuning_summary['cv10'].idxmax())
        tuned_params = grid[best_candidate]
        tuning_cv = float(tuning_summary.loc[best_candidate, 'cv10'])
        tuned_fold_scores = tuning_folds[tuning_folds['candidate'] == best_candidate].to_dict('records')
        tuning_summary['params'] = [json.dumps(grid[index], sort_keys=True)
                                    for index in tuning_summary.index]
        tuning_summary['selected'] = tuning_summary.index == best_candidate
        tuning_folds.to_csv(out_dir / 'tuning_scores_folds.csv', index=False)
        tuning_summary.to_csv(out_dir / 'tuning_results.csv', index_label='candidate')
        print(f'Train tuning CV={tuning_cv:.5f}, params={tuned_params}', flush=True)
    final_model = reference_model().set_params(**(tuned_params or {}))
    ablation_cv = float(summary.loc[chosen, 'cv10'])
    manifest = {
        'model': 'hgb', 'model_params': final_model.get_params(),
        'n_features': len(selected), 'features': selected, 'selected_ablation': chosen,
        'baseline_features': baseline_features, 'new_features': ADDITIONS,
        'computed_features': PREDICATE_FEATURES,
        'candidate_additions': ADDITIONS, 'baseline_manifest': str(BASE_MANIFEST),
        'folds': FOLDS, 'random_state': SEED, 'tie_tolerance': TIE_TOLERANCE,
        'best_cv': tuning_cv if tune else best_cv, 'best_ablation_cv': best_cv,
        'baseline_cv': float(summary.loc[BASELINE, 'cv10']),
        'ablation_cv': ablation_cv, 'tuning_cv': tuning_cv, 'tuned': tune,
        'tuning_best_params': tuned_params,
        'selection_cv': tuning_cv if tune else ablation_cv,
        'fold_scores': (tuned_fold_scores if tune else
                        scores[scores['ablation'] == chosen].to_dict('records')),
        'ablation_fold_scores': scores[scores['ablation'] == chosen].to_dict('records'),
        'tuning_fold_scores': tuned_fold_scores,
        'protocol': PROTOCOL,
        'versions': {'python': platform.python_version(), 'scikit-learn': sklearn.__version__,
                     'numpy': np.__version__, 'pandas': pd.__version__, 'nltk': nltk.__version__,
                     'spacy': spacy.__version__, 'spacy_model': get_nlp().meta['name'],
                     'spacy_model_version': get_nlp().meta['version']},
    }
    selection = {**manifest, 'cv_results': summary.reset_index().to_dict('records'),
                 'all_fold_scores': scores.to_dict('records')}
    for filename, payload in (('selection.json', selection), ('selected_features.json', manifest)):
        (out_dir / filename).write_text(json.dumps(payload, indent=2) + '\n')
    print('\nTrain-only ablations:\n' + summary.round(5).to_string(), flush=True)
    print(f'Frozen: {chosen}, {len(selected)} features. Now loading test.', flush=True)

    full_weights = fit_weights(first, second, np.arange(len(train)))
    train_alignment = extra_features(problems, numbers, full_weights)
    test = pd.read_csv(RESULTS_DIR / 'features_test.csv', keep_default_na=True)
    check_cache_metadata(test, 'test')
    test_first, test_second, test_problems, test_numbers = prepare_pairs(test, 'test')
    test_predicates = predicate_values(test_first, test_second, 'test')
    test_alignment = extra_features(test_problems, test_numbers, full_weights)
    for split, frame, alignment, values in (
            ('train', train, train_alignment, predicates),
            ('test', test, test_alignment, test_predicates)):
        new = pd.DataFrame(values, columns=PREDICATE_FEATURES, index=frame.index)
        new.join(frame[META_COLUMNS]).to_csv(out_dir / f'new_features_{split}.csv', index=False)
        original = frame[original_features]
        acn = pd.DataFrame(alignment, columns=ALIGNMENT_FEATURES, index=frame.index)
        original.join(acn).join(new).join(frame[META_COLUMNS]).to_csv(
            out_dir / f'features_{split}.csv', index=False)

    candidate_names = baseline_features + ADDITIONS
    train_matrix = candidate_matrix(base, original_names, baseline_features, train_alignment, predicates)
    test_matrix = candidate_matrix(test[original_names].to_numpy(dtype=float), original_names,
                                   baseline_features, test_alignment, test_predicates)
    predictions, test_rows = test[META_COLUMNS].copy(), []
    with threadpool_limits(limits=1):
        for plan in diagnostic_plans(baseline_features, chosen, selected, tuned_params):
            name, columns = plan['name'], plan['columns']
            indices = [candidate_names.index(column) for column in columns]
            model = reference_model().set_params(**plan['params']).fit(train_matrix[:, indices], gold)
            pred = predict(model, test_matrix[:, indices])
            predictions[f'{name} | hgb'] = pred
            role = plan['roles'][0]
            diagnostic_ablation = BASELINE if role == 'baseline' else '+APL'
            cv_score = (tuning_cv if plan['selected'] and tune else ablation_cv
                        if 'selected_fixed' in plan['roles'] else float(summary.loc[diagnostic_ablation, 'cv10']))
            row = {'feature_set': name, 'model': 'hgb', 'n_features': len(columns),
                   'roles': json.dumps(plan['roles']), 'selected': plan['selected'], 'cv10': cv_score,
                   **test_scores(test['gs'], pred, test['dataset']),
                   'best_params': plan['params'], 'n_iter': int(model.n_iter_)}
            test_rows.append(row)
            print(f'{name:10} n={len(columns):2} test ALL={row["test:ALL"]:.4f}', flush=True)
    pd.DataFrame(test_rows).to_csv(out_dir / 'model_results.csv', index=False)
    predictions.to_csv(out_dir / 'predictions_test.csv', index=False)
    print(f'Written to {out_dir} in {time.monotonic() - started:.1f}s.', flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=EXPERIMENT_DIR)
    parser.add_argument('--jobs', type=int, default=4, help='parallel CV workers (default: 4)')
    parser.add_argument('--tune', action='store_true', help='tune HGB on the selected combination using train CV')
    args = parser.parse_args()
    if args.jobs == 0:
        parser.error('jobs must not be zero')
    run(args.out, args.jobs, args.tune)
