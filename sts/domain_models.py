"""Compare global regressors, dataset experts and partial pooling on train OOF.

    python -m sts.domain_models --jobs 4 --resume --evaluate-test
    python -m sts.domain_models --dry-run

Hyperparameters and the 44 features come from the earlier train-only search.
Every CV row is predicted once. Strategy selection uses pooled OOF Pearson ALL,
not the average of per-dataset or per-fold correlations. Unknown datasets always
fall back to the global regressor. The full experiment is run only on request.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .domain_experts import build_strategies, required_groups, route_predictions
from .grid_search import atomic_csv, atomic_json, fingerprint, initialize_output, prepare_fold_matrices
from .models import META_COLUMNS, MODELS, RESULTS_DIR, load_features, pearson, test_scores

DEFAULT_PARAMS = RESULTS_DIR / 'wide_grid' / 'best_models.json'
DEFAULT_OUT = RESULTS_DIR / 'domain_models'
TOLERANCE = 1e-4


def atomic_checkpoint(path, **arrays):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def group_indices(fit, datasets, group):
    return fit[np.isin(datasets[fit], group)]


def fold_experts(name, params, fold, fit, valid, path, features, gold, datasets,
                 groups, minimum, checkpoint):
    """Fit each distinct training subset once; persist each completed expert."""
    shape = (len(groups), len(valid))
    values, available, complete = np.full(shape, np.nan), np.zeros(len(groups), bool), np.zeros(len(groups), bool)
    counts = np.array([len(group_indices(fit, datasets, group)) for group in groups])
    all_datasets = tuple(sorted(set(datasets)))
    expected_available = np.array([group == all_datasets or count >= minimum
                                   for group, count in zip(groups, counts)])
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            if not np.array_equal(saved['valid'], valid) or saved['values'].shape != shape:
                raise ValueError(f'Incompatible checkpoint {checkpoint}')
            if not np.array_equal(saved['counts'], counts):
                raise ValueError(f'Changed group counts in {checkpoint}')
            values, available, complete = saved['values'].copy(), saved['available'].copy(), saved['complete'].copy()
            if available.shape != (len(groups),) or complete.shape != (len(groups),):
                raise ValueError(f'Invalid checkpoint flags in {checkpoint}')
            if available.dtype.kind != 'b' or complete.dtype.kind != 'b':
                raise ValueError(f'Checkpoint flags must be boolean in {checkpoint}')
            if np.any(complete & (available != expected_available)):
                raise ValueError(f'Invalid expert availability in {checkpoint}')
            if np.any(available & ~complete) or not np.isfinite(values[available]).all():
                raise ValueError(f'Invalid checkpoint predictions in {checkpoint}')
    if complete.all():
        print(f'{name} fold {fold}: reused all {len(groups)} fitted/skipped groups.', flush=True)
        return
    matrix = np.load(path, mmap_mode='r', allow_pickle=False)
    if matrix.shape != (len(gold), len(features)):
        raise ValueError(f'Unexpected feature matrix {path}')
    frame = pd.DataFrame(matrix, columns=features)
    with threadpool_limits(limits=1):
        for index, group in enumerate(groups):
            if complete[index]:
                continue
            rows = group_indices(fit, datasets, group)
            if group != all_datasets and len(rows) < minimum:
                print(f'{name} fold {fold}: {group} has {len(rows)} rows; using global fallback.', flush=True)
            else:
                estimator = clone(MODELS[name][0]).set_params(**params)
                estimator.fit(frame.iloc[rows], gold[rows])
                values[index] = estimator.predict(frame.iloc[valid])
                if not np.isfinite(values[index]).all():
                    raise ValueError(f'Nonfinite predictions for {name}, fold {fold}, group {group}')
                available[index] = True
                print(f'{name} fold {fold}: fitted {group} on {len(rows)} pairs.', flush=True)
            complete[index] = True
            atomic_checkpoint(checkpoint, valid=valid, values=values, available=available,
                              complete=complete, counts=counts)


def strategy_id(strategy):
    return strategy['name']


def choose_strategy(rows, tolerance=TOLERANCE):
    """Select on pooled OOF; favor weaker specialization for near ties."""
    finite = rows[np.isfinite(rows['oof_all'])]
    if finite.empty:
        raise ValueError('No strategy has a finite pooled OOF score')
    close = finite[finite['oof_all'] >= finite['oof_all'].max() - tolerance]
    return close.sort_values(['alpha', 'n_experts', 'oof_all'],
                             ascending=[True, True, False], kind='stable').iloc[0]


def collect_oof(train, features, parameters, strategies, groups, splits, out_dir):
    labels, gold = train['dataset'].to_numpy(), train['gs'].to_numpy(dtype=float)
    all_datasets = tuple(sorted(set(labels)))
    coverage = np.zeros(len(train), int)
    for _, valid in splits:
        coverage[valid] += 1
    if not np.all(coverage == 1):
        raise ValueError('Each training row must occur in exactly one validation fold')
    predictions, rows = train[META_COLUMNS].copy(), []
    for name in parameters:
        oof = np.full((len(train), len(strategies)), np.nan)
        for fold, (_, valid) in enumerate(splits, start=1):
            with np.load(out_dir / 'checkpoints' / f'{name}_fold_{fold:02}.npz', allow_pickle=False) as saved:
                if not np.array_equal(saved['valid'], valid) or not saved['complete'].all():
                    raise ValueError(f'Incomplete/invalid {name} fold {fold}')
                by_group = {group: saved['values'][index] for index, group in enumerate(groups)
                            if saved['available'][index]}
                global_values = by_group[all_datasets]
                for index, strategy in enumerate(strategies):
                    oof[valid, index] = route_predictions(global_values, by_group, labels[valid], strategy)
        if not np.isfinite(oof).all():
            raise ValueError(f'Missing or nonfinite OOF predictions for {name}')
        for index, strategy in enumerate(strategies):
            identifier, values = strategy_id(strategy), oof[:, index]
            fold_scores = [pearson(gold[valid], values[valid]) for _, valid in splits]
            row = {'model': name, 'strategy': identifier, 'scheme': strategy['name'].split('_')[0],
                   'alpha': strategy['alpha'],
                   'n_experts': len(strategy['groups']) if strategy['alpha'] else 0,
                   'oof_all': float(pearson(gold, values)),
                   'cv_mean': float(np.mean(fold_scores)), 'cv_std': float(np.std(fold_scores, ddof=1))}
            for dataset in train['dataset'].unique():
                mask = labels == dataset
                row[f'oof:{dataset}'] = float(pearson(gold[mask], values[mask]))
            rows.append(row)
            predictions[f'{name} | {identifier}'] = values
    summary = pd.DataFrame(rows)
    atomic_csv(out_dir / 'oof_predictions.csv', predictions)
    return summary


def evaluation_plans(strategies, winners):
    """Fixed global/pure-expert comparisons plus each train-selected mixture."""
    by_id = {strategy_id(strategy): strategy for strategy in strategies}
    plans = []
    for name, winner in winners.items():
        identifiers = [strategy_id(strategy) for strategy in strategies
                       if strategy['alpha'] == 0 or strategy['alpha'] == 1]
        identifiers.append(winner['strategy'])
        for identifier in dict.fromkeys(identifiers):
            plans.append({'model': name, 'strategy': by_id[identifier],
                          'selected_within_model': identifier == winner['strategy']})
    return plans


def evaluate_test(out_dir, train, features, parameters, groups, minimum, manifest, summary):
    marker = out_dir / 'evaluation_manifest.json'
    key = {'features': features, 'parameters': parameters, 'plans': manifest['test_plans']}
    if marker.exists() and json.loads(marker.read_text()) == key:
        if all((out_dir / name).exists() for name in ('model_results.csv', 'predictions_test.csv')):
            print('Final test comparisons already complete.', flush=True)
            return
    # Selection and all diagnostic plans are already frozen on disk.
    test = load_features('test')
    labels, gold = train['dataset'].to_numpy(), train['gs'].to_numpy(dtype=float)
    test_labels = test['dataset'].to_numpy()
    all_datasets = tuple(sorted(set(labels)))
    predictions, rows = test[META_COLUMNS].copy(), []
    with threadpool_limits(limits=1):
        for name, params in parameters.items():
            group_predictions = {}
            for group in groups:
                indices = np.flatnonzero(np.isin(labels, group))
                if group != all_datasets and len(indices) < minimum:
                    continue
                estimator = clone(MODELS[name][0]).set_params(**params)
                estimator.fit(train.iloc[indices][features], gold[indices])
                group_predictions[group] = estimator.predict(test[features])
            global_values = group_predictions[all_datasets]
            for plan in manifest['test_plans']:
                if plan['model'] != name:
                    continue
                strategy = plan['strategy']
                identifier = strategy_id(strategy)
                # Mix raw outputs first; clip just once after routing/blending.
                values = np.clip(route_predictions(global_values, group_predictions, test_labels, strategy), 0, 5)
                predictions[f'{name} | {identifier}'] = values
                cv_row = summary[(summary['model'] == name) & (summary['strategy'] == identifier)].iloc[0]
                row = {'model': name, 'strategy': identifier, 'alpha': strategy['alpha'],
                       'selected_within_model': plan['selected_within_model'],
                       'selected_overall': plan['selected_within_model'] and name == manifest['selected_model'],
                       'n_features': len(features), 'oof_all': cv_row['oof_all'],
                       **test_scores(test['gs'], values, test['dataset'])}
                rows.append(row)
                print(f'{name} {identifier}: test ALL={row["test:ALL"]:.5f}', flush=True)
    atomic_csv(out_dir / 'model_results.csv', pd.DataFrame(rows))
    atomic_csv(out_dir / 'predictions_test.csv', predictions)
    atomic_json(marker, key)


def run(models=('hgb', 'lgbm'), params_path=DEFAULT_PARAMS, out_dir=DEFAULT_OUT,
        jobs=4, folds=10, seed=0, minimum=200, resume=False, test=False, dry_run=False):
    if jobs == 0 or folds < 2 or minimum < 1:
        raise ValueError('jobs != 0, folds >= 2 and min-samples >= 1 are required')
    if not models or len(set(models)) != len(models):
        raise ValueError('Specify unique models')
    source = json.loads(Path(params_path).read_text())
    features = source['features']
    parameters = {name: source['models'][name]['best_params'] for name in models}
    if not features or len(features) != len(set(features)) or set(features) & set(META_COLUMNS):
        raise ValueError('Invalid frozen feature list')
    train = load_features('train')
    if train['dataset'].value_counts().min() < folds:
        raise ValueError('Each training dataset must contain at least one row per fold')
    if set(features) - set(train.columns):
        raise ValueError('Some frozen features are unavailable')
    labels, gold = train['dataset'].to_numpy(), train['gs'].to_numpy(dtype=float)
    strategies = build_strategies(dataset_names=tuple(sorted(set(labels))))
    groups = required_groups(strategies)
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(train, labels))
    all_datasets = tuple(sorted(set(labels)))
    per_model = sum(group == all_datasets or len(group_indices(fit, labels, group)) >= minimum
                    for fit, _ in splits for group in groups)
    total = len(models) * per_model
    print(f'Train datasets: {train["dataset"].value_counts().to_dict()}', flush=True)
    print(f'{len(features)} frozen features; {len(strategies)} strategies per model; '
          f'{len(groups)} distinct training groups; {folds} stratified folds.', flush=True)
    print(f'{total} CV fits across {list(models)}; no parameter grid. '
          'Unseen datasets always use the global model.', flush=True)
    if dry_run:
        print('Dry run complete: no fitting, NLP preparation, test access or output files.', flush=True)
        return {'fits': total, 'strategies': len(strategies) * len(models), 'features': len(features)}
    out_dir = Path(out_dir)
    if out_dir.resolve() == Path(params_path).resolve().parent:
        raise ValueError('Use a separate output directory to preserve the parameter search')
    signature = fingerprint(train, features, {name: [params] for name, params in parameters.items()}, folds, seed)
    signature.update(splitter='StratifiedKFold(dataset)', strategies=strategies, minimum=minimum,
                     domain_code={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                  for name in ('domain_models.py', 'domain_experts.py')})
    initialize_output(out_dir, signature, resume)
    matrices = prepare_fold_matrices(train, features, splits, out_dir)
    Parallel(n_jobs=jobs)(
        delayed(fold_experts)(name, params, fold, fit, valid, matrices[fold - 1], features,
                             gold, labels, groups, minimum,
                             out_dir / 'checkpoints' / f'{name}_fold_{fold:02}.npz')
        for name, params in parameters.items()
        for fold, (fit, valid) in enumerate(splits, start=1))
    summary = collect_oof(train, features, parameters, strategies, groups, splits, out_dir)
    winners = {}
    for name, params in parameters.items():
        choice = choose_strategy(summary[summary['model'] == name])
        winners[name] = {'strategy': choice['strategy'], 'oof_all': float(choice['oof_all']),
                         'best_params': params}
    selected = choose_strategy(summary)
    summary['selected_within_model'] = [row['strategy'] == winners[row['model']]['strategy']
                                        for _, row in summary.iterrows()]
    manifest = {
        'features': features, 'models': winners, 'selected_model': selected['model'],
        'selected_strategy': selected['strategy'], 'selected_oof_all': float(selected['oof_all']),
        'strategies': strategies, 'test_plans': evaluation_plans(strategies, winners),
        'folds': folds, 'seed': seed, 'minimum': minimum, 'tie_tolerance': TOLERANCE,
        'protocol': 'Strategies and model chosen on pooled train OOF Pearson ALL. '
                    'Baseline and experts share the same StratifiedKFold(dataset) splits. '
                    'A/C IDF is shared across experts and fitted on all outer-fit rows, '
                    'never validation. Original cached IDF uses all train. '
                    'Features and model parameters were selected previously; this is '
                    'conditional selection CV, not fully nested. Unknown or undersized '
                    'groups use the global regressor. Raw outputs are mixed in CV; '
                    'test is clipped once after mixing. All choices frozen before test.',
    }
    atomic_csv(out_dir / 'cv_results.csv', summary)
    atomic_json(out_dir / 'selected_strategy.json', manifest)
    print(summary[['model', 'strategy', 'oof_all', 'cv_mean']].round(5).to_string(index=False), flush=True)
    print(f'Frozen train choice: {selected["model"]}, {selected["strategy"]}.', flush=True)
    if test:
        evaluate_test(out_dir, train, features, parameters, groups, minimum, manifest, summary)
    print(f'Results saved in {out_dir}', flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=['hgb', 'lgbm'], default=['hgb', 'lgbm'])
    parser.add_argument('--params', type=Path, default=DEFAULT_PARAMS)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--min-samples', type=int, default=200)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--evaluate-test', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    run(args.models, args.params, args.out, args.jobs, args.folds, args.seed,
        args.min_samples, args.resume, args.evaluate_test, args.dry_run)
