"""Select a compact HGB feature set using train-only permutation importance.

    python -m sts.select_features --jobs 4

Each outer training fold has an internal holdout for Pearson permutation
importance. Rankings never see the outer validation labels. Subset sizes are
compared on the outer folds, and the smallest size within --tolerance of the
148-feature reference is chosen. These are selection CV scores, not nested
estimates of the entire size-selection procedure. Test is read only after the
size and final feature list have been saved.

The input features already contain IDF weights fitted on all train sentences,
as in the original benchmark; those weights are not refitted inside CV.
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
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer
from sklearn.model_selection import KFold, train_test_split
from threadpoolctl import threadpool_limits

from .models import (META_COLUMNS, MODELS, RESULTS_DIR, feature_groups,
                     leave_one_dataset_out, load_features, pearson, predict, test_scores)

SELECTION_DIR = RESULTS_DIR / 'feature_selection'
HGB_PARAMS = dict(learning_rate=0.03, max_leaf_nodes=31,
                  min_samples_leaf=10, l2_regularization=0.0)


def reference_model():
    """Previously train-CV-selected HGB settings, held fixed across subset sizes."""
    return clone(MODELS['hgb'][0]).set_params(**HGB_PARAMS)


def correlation_groups(X: pd.DataFrame, threshold: float = 0.98) -> list[list[str]]:
    """Complete linkage ensures every pair in a group meets the threshold.

    Correlations use available observations; missingness differences are retained
    in the actual model inputs. High correlation does not imply identical features.
    """
    if X.shape[1] == 1:
        return [list(X.columns)]
    corr = X.corr(method='spearman').abs().fillna(0).to_numpy(copy=True)
    np.fill_diagonal(corr, 1.0)
    distances = np.clip(1.0 - corr, 0.0, 1.0)
    labels = fcluster(linkage(squareform(distances, checks=False), method='complete'),
                      t=1.0 - threshold, criterion='distance')
    return [list(X.columns[labels == label]) for label in np.unique(labels)]


def grouped_importance(model, X, y, groups, repeats, seed):
    """Permute correlated columns together, preserving their joint values."""
    baseline = pearson(y, model.predict(X))
    rng = np.random.default_rng(seed)
    rows = []
    for members in groups:
        if len(members) == 1:
            continue  # individual importances already cover singleton groups
        shuffled = X.copy()
        drops = []
        for _ in range(repeats):
            order = rng.permutation(len(X))
            shuffled.loc[:, members] = X.iloc[order][members].to_numpy()
            drops.append(baseline - pearson(y, model.predict(shuffled)))
        rows.append({'features': json.dumps(members), 'n_features': len(members),
                     'importance_mean': float(np.mean(drops)),
                     'importance_std': float(np.std(drops))})
    return rows


def evaluate_fold(fold, train_index, valid_index, train, features, sizes, repeats, seed):
    started = time.monotonic()
    with threadpool_limits(limits=1):
        inner_fit, inner_valid = train_test_split(
            train_index, test_size=0.25, random_state=seed + fold,
            stratify=train.iloc[train_index]['dataset'])
        X_inner, y_inner = train.iloc[inner_fit][features], train.iloc[inner_fit]['gs']
        X_rank, y_rank = train.iloc[inner_valid][features], train.iloc[inner_valid]['gs']
        rank_model = reference_model().fit(X_inner, y_inner)
        importance = permutation_importance(
            rank_model, X_rank, y_rank, scoring=make_scorer(pearson),
            n_repeats=repeats, n_jobs=1, random_state=seed + fold)
        ordering = np.argsort(-importance.importances_mean, kind='stable')
        ranked = [features[i] for i in ordering]
        ranks = {feature: rank + 1 for rank, feature in enumerate(ranked)}
        importance_rows = [
            {'fold': fold, 'feature': feature, 'rank': ranks[feature],
             'importance_mean': importance.importances_mean[i],
             'importance_std': importance.importances_std[i]}
            for i, feature in enumerate(features)]
        group_rows = grouped_importance(
            rank_model, X_rank, y_rank, correlation_groups(X_inner), repeats, seed + fold)
        for row in group_rows:
            row['fold'] = fold

        scores = []
        for size in sizes:
            members = set(ranked[:size])
            columns = [feature for feature in features if feature in members]
            model = reference_model().fit(train.iloc[train_index][columns],
                                          train.iloc[train_index]['gs'])
            score = pearson(train.iloc[valid_index]['gs'],
                            model.predict(train.iloc[valid_index][columns]))
            scores.append({'fold': fold, 'n_features': size, 'pearson': score,
                           'n_iter': model.n_iter_})
    print(f'Fold {fold:2}: ranked {len(features)} features and evaluated {len(sizes)} sizes '
          f'in {time.monotonic() - started:.1f}s', flush=True)
    return importance_rows, group_rows, scores


def run(out_dir=SELECTION_DIR, jobs=4, folds=10, repeats=5, tolerance=0.005,
        sizes=(20, 30, 40, 60, 80, 100, 120)):
    started = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    train = load_features('train')
    features = list(train.columns.drop(META_COLUMNS))
    sizes = sorted({size for size in sizes if 0 < size <= len(features)} | {len(features)})
    cv = KFold(folds, shuffle=True, random_state=0)
    print(f'Train: {len(train)} pairs, {len(features)} features. '
          f'{folds} outer folds, {repeats} permutation repeats, sizes={sizes}.', flush=True)
    results = Parallel(n_jobs=jobs)(
        delayed(evaluate_fold)(fold, fit, valid, train, features, sizes, repeats, 0)
        for fold, (fit, valid) in enumerate(cv.split(train), start=1))
    importance_folds = pd.DataFrame([row for result in results for row in result[0]])
    group_folds = pd.DataFrame([row for result in results for row in result[1]])
    cv_folds = pd.DataFrame([row for result in results for row in result[2]])
    baseline = cv_folds[cv_folds['n_features'] == len(features)].set_index('fold')['pearson']
    cv_folds['baseline_pearson'] = cv_folds['fold'].map(baseline)
    cv_folds['difference'] = cv_folds['pearson'] - cv_folds['baseline_pearson']

    ranking = importance_folds.groupby('feature', sort=False).agg(
        importance_mean=('importance_mean', 'mean'),
        importance_std_folds=('importance_mean', 'std'),
        permutation_std_mean=('importance_std', 'mean'),
        rank_mean=('rank', 'mean'),
        positive_fold_fraction=('importance_mean', lambda values: float((values > 0).mean())))
    ranking['group'] = feature_groups().reindex(ranking.index)
    ranking = ranking.sort_values('importance_mean', ascending=False, kind='stable')
    ranking.insert(0, 'rank', np.arange(1, len(ranking) + 1))
    curve = cv_folds.groupby('n_features').agg(
        cv_mean=('pearson', 'mean'), cv_std=('pearson', 'std'),
        mean_difference=('difference', 'mean'), difference_std=('difference', 'std'))
    curve['cv_se'] = curve['cv_std'] / np.sqrt(folds)
    curve['within_tolerance'] = curve['mean_difference'] >= -tolerance
    chosen_size = int(curve[curve['within_tolerance']].index.min())
    curve['selected'] = curve.index == chosen_size
    chosen_members = set(ranking.head(chosen_size).index)
    selected = [feature for feature in features if feature in chosen_members]
    ranking['selected'] = ranking.index.isin(selected)
    ranking['selected_fold_fraction'] = importance_folds.assign(
        selected=importance_folds['rank'] <= chosen_size).groupby('feature')['selected'].mean()

    importance_folds.to_csv(out_dir / 'permutation_importance_folds.csv', index=False)
    group_folds.to_csv(out_dir / 'permutation_groups_folds.csv', index=False)
    ranking.to_csv(out_dir / 'permutation_importance.csv', index_label='feature')
    cv_folds.to_csv(out_dir / 'cv_scores_folds.csv', index=False)
    curve.to_csv(out_dir / 'selection_curve.csv', index_label='n_features')
    manifest = {
        'model': 'hgb', 'model_params': reference_model().get_params(),
        'n_features': len(selected), 'features': selected, 'tolerance': tolerance,
        'folds': folds, 'permutation_repeats': repeats, 'random_state': 0,
        'ranking_holdout_fraction': 0.25, 'correlation_threshold': 0.98,
        'versions': {'python': platform.python_version(), 'scikit-learn': sklearn.__version__,
                     'numpy': np.__version__, 'pandas': pd.__version__},
        'baseline_cv': float(curve.loc[len(features), 'cv_mean']),
        'selection_cv': float(curve.loc[chosen_size, 'cv_mean']),
        'protocol': 'Inner holdout ranks features; outer folds compare sizes. Final list '
                    'uses mean permutation importance across inner holdouts. Size selection '
                    'is not nested; precomputed train-wide IDF weights are reused. '
                    'LODO is descriptive after selection, not domain-nested selection.',
    }
    # Freeze the feature list before even reading test inputs or gold labels.
    (out_dir / 'selected_features.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('\nTrain-only selection curve:\n' + curve.round(5).to_string(), flush=True)
    print(f'Frozen subset: {len(selected)} features. Now evaluating test.', flush=True)

    test = load_features('test')
    predictions = test[META_COLUMNS].copy()
    test_rows = []
    with threadpool_limits(limits=1):
        for name, columns in (('all features', features), ('permutation selected', selected)):
            model = reference_model().fit(train[columns], train['gs'])
            pred = predict(model, test[columns])
            predictions[f'{name} | hgb'] = pred
            row = {'feature_set': name, 'model': 'hgb', 'n_features': len(columns),
                   **test_scores(test['gs'], pred, test['dataset']),
                   **leave_one_dataset_out(model, train[columns], train['gs'], train['dataset']),
                   'best_params': HGB_PARAMS}
            test_rows.append(row)
            print(f'{name:22} n={len(columns):3} test ALL={row["test:ALL"]:.4f} '
                  f'lodo={row["lodo:mean"]:.4f}', flush=True)
    pd.DataFrame(test_rows).to_csv(out_dir / 'model_results.csv', index=False)
    predictions.to_csv(out_dir / 'predictions_test.csv', index=False)
    print(f'Written to {out_dir} in {time.monotonic() - started:.1f}s.', flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=SELECTION_DIR)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--tolerance', type=float, default=0.005)
    parser.add_argument('--sizes', type=int, nargs='+', default=[20, 30, 40, 60, 80, 100, 120])
    args = parser.parse_args()
    if args.folds < 2 or args.repeats < 1 or args.tolerance < 0 or args.jobs == 0:
        parser.error('folds >= 2, repeats >= 1, tolerance >= 0 and jobs != 0 are required')
    run(args.out, args.jobs, args.folds, args.repeats, args.tolerance, args.sizes)
