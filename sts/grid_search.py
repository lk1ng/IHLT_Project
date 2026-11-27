"""Resumable parameter search on a frozen feature list; no test-based selection.

    python -m sts.grid_search --grid wide --jobs 4 --resume --evaluate-test
    python -m sts.grid_search --grid wide --dry-run

The default manifest contains the selected 44 features. New A/C IDF is fitted
inside every CV fold; original cached features retain their train-wide weights.
CV is conditional on the previous feature selection, not a nested estimate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .feature_experiments import NEW_FEATURES, extra_features, fit_weights, prepare_pairs
from .models import META_COLUMNS, MODELS, RESULTS_DIR, load_features, pearson, predict, test_scores
from .search_grids import get_candidates

DEFAULT_MANIFEST = RESULTS_DIR / 'predicate_extensions' / 'selected_features.json'
DEFAULT_OUT = RESULTS_DIR / 'wide_grid'
SOURCE_FILES = ('grid_search.py', 'search_grids.py', 'models.py', 'preprocessing.py',
                'weighting.py', 'alignment.py', 'wordnet_similarities.py',
                'contextual_numbers.py', 'feature_experiments.py')


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_csv(path, frame):
    temporary = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def versions():
    names = ('numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm', 'spacy',
             'nltk', 'joblib', 'threadpoolctl', 'en-core-web-sm')
    result = {'python': platform.python_version()}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def fingerprint(train, features, candidates, folds, seed):
    columns = features + META_COLUMNS
    content = pd.util.hash_pandas_object(train[columns], index=True).values.tobytes()
    return {
        'features': features, 'candidates': candidates, 'folds': folds, 'seed': seed,
        'train_hash': hashlib.sha256(content).hexdigest(), 'versions': versions(),
        'source_hashes': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in SOURCE_FILES},
        'estimators': {name: repr(MODELS[name][0]) for name in candidates},
    }


def initialize_output(out_dir, signature, resume):
    protected = ('feature_selection', 'feature_extensions', 'predicate_extensions',
                 'predicate_lightgbm', 'lightgbm')
    if out_dir.resolve() in {RESULTS_DIR.resolve(), *( (RESULTS_DIR / name).resolve()
                                                     for name in protected )}:
        raise ValueError('Choose a separate output directory, such as results/wide_grid')
    manifest = out_dir / 'search_manifest.json'
    if manifest.exists():
        if not resume:
            raise FileExistsError(f'{manifest} exists: use --resume or a different --out')
        previous = json.loads(manifest.read_text())
        if previous != signature:
            changed = [key for key in signature if previous.get(key) != signature[key]]
            raise ValueError(f'Cannot resume: changed {", ".join(changed)}. Use a new --out directory.')
    elif out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'{out_dir} contains unrelated files; choose a different --out')
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest, signature)
    (out_dir / 'checkpoints').mkdir(exist_ok=True)
    (out_dir / 'fold_features').mkdir(exist_ok=True)


def prepare_fold_matrices(train, features, splits, out_dir):
    paths = [out_dir / 'fold_features' / f'fold_{fold:02}.npy'
             for fold in range(1, len(splits) + 1)]
    missing = [index for index, path in enumerate(paths) if not path.exists()]
    if not missing:
        print('Reusing saved fold feature matrices.', flush=True)
        return paths
    base = train[features].to_numpy(dtype=float)
    refit_idf = bool({'semantic_alignment_idf', 'content_coverage_min'} & set(features))
    with threadpool_limits(limits=1):
        if refit_idf:
            first, second, problems, numbers = prepare_pairs(train, 'train')
        for index in missing:
            matrix = base.copy()
            if refit_idf:
                weights = fit_weights(first, second, splits[index][0])
                extra = extra_features(problems, numbers, weights)
                for column, name in enumerate(NEW_FEATURES):
                    if name in features:
                        matrix[:, features.index(name)] = extra[:, column]
            temporary = paths[index].with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.save(stream, matrix, allow_pickle=False)
            temporary.replace(paths[index])
            print(f'Prepared fold {index + 1}/{len(splits)} with fit-only IDF.', flush=True)
    return paths


def load_checkpoint(path, count, fold=None):
    if not path.exists():
        return {}
    rows = pd.read_csv(path, keep_default_na=False).to_dict('records')
    records = {}
    for row in rows:
        candidate = int(row['candidate'])
        if float(row['candidate']) != candidate or candidate < 0 or candidate >= count or candidate in records:
            raise ValueError(f'Invalid candidate IDs in checkpoint {path}')
        if fold is not None and row['fold'] != fold:
            raise ValueError(f'Wrong fold in checkpoint {path}')
        if row['status'] not in {'ok', 'failed'}:
            raise ValueError(f'Invalid status in checkpoint {path}')
        if row['status'] == 'ok':
            score = float(row['pearson'])
            if not np.isfinite(score) or not -1 <= score <= 1:
                raise ValueError(f'Invalid score in checkpoint {path}')
        records[candidate] = row
    return records


def search_fold(name, fold, fit, valid, matrix_path, features, gold, candidates, checkpoint,
                log_every):
    records = load_checkpoint(checkpoint, len(candidates), fold)
    done = {key for key, row in records.items() if row['status'] == 'ok'}
    if len(done) == len(candidates):
        print(f'{name} fold {fold}: reused {len(done)} completed candidates.', flush=True)
        return
    matrix = np.load(matrix_path, mmap_mode='r', allow_pickle=False)
    if matrix.shape != (len(gold), len(features)):
        raise ValueError(f'Unexpected shape in {matrix_path}')
    frame = pd.DataFrame(matrix, columns=features)
    print(f'{name} fold {fold}: {len(done)}/{len(candidates)} already complete.', flush=True)
    with threadpool_limits(limits=1):
        for candidate, params in enumerate(candidates):
            if candidate in done:
                continue
            start = time.monotonic()
            error, status, score = '', 'ok', float('nan')
            try:
                estimator = clone(MODELS[name][0]).set_params(**params)
                estimator.fit(frame.iloc[fit], gold[fit])
                score = float(pearson(gold[valid], estimator.predict(frame.iloc[valid])))
                if not np.isfinite(score):
                    raise ValueError('Pearson is not finite')
            except Exception as exc:
                status, error = 'failed', f'{type(exc).__name__}: {exc}'
                print(f'{name} fold {fold} candidate {candidate}: {error}', flush=True)
            records[candidate] = {
                'candidate': candidate, 'fold': fold, 'pearson': score, 'status': status,
                'fit_seconds': round(time.monotonic() - start, 4), 'error': error,
            }
            atomic_csv(checkpoint, pd.DataFrame(records.values()).sort_values('candidate'))
            if (candidate + 1) % log_every == 0 or candidate + 1 == len(candidates):
                print(f'{name} fold {fold}: processed {candidate + 1}/{len(candidates)}.', flush=True)


def summarize(scores, candidates, folds):
    rows = []
    for candidate, params in enumerate(candidates):
        records = scores[scores['candidate'] == candidate]
        valid = records[(records['status'] == 'ok') & np.isfinite(records['pearson'])]
        complete = len(valid) == folds and set(valid['fold']) == set(range(1, folds + 1))
        rows.append({'candidate': candidate, 'params': json.dumps(params, sort_keys=True),
                     'complete': complete, 'completed_folds': len(valid),
                     'cv_mean': float(valid['pearson'].mean()) if complete else np.nan,
                     'cv_std': float(valid['pearson'].std()) if complete else np.nan})
    summary = pd.DataFrame(rows)
    eligible = summary[summary['complete']]
    if eligible.empty:
        raise RuntimeError('No candidate completed every fold successfully; inspect the checkpoints')
    winner = int(eligible.loc[eligible['cv_mean'].idxmax(), 'candidate'])
    summary['selected'] = summary['candidate'] == winner
    return summary, winner


def evaluate_winners(out_dir, train, features, winners):
    evaluation_key = {'features': features, 'winners': winners}
    completed = out_dir / 'evaluation_manifest.json'
    if completed.exists() and json.loads(completed.read_text()) == evaluation_key:
        if all((out_dir / name).exists() for name in ('model_results.csv', 'predictions_test.csv')):
            print('Final test evaluation is already complete; reusing its files.', flush=True)
            return
    # best_models.json is written for every model before this function is called.
    test = load_features('test')
    predictions, rows = test[META_COLUMNS].copy(), []
    with threadpool_limits(limits=1):
        for name, choice in winners.items():
            estimator = clone(MODELS[name][0]).set_params(**choice['best_params'])
            estimator.fit(train[features], train['gs'])
            values = predict(estimator, test[features])
            predictions[name] = values
            rows.append({'model': name, 'n_features': len(features), 'cv_mean': choice['cv_mean'],
                         **test_scores(test['gs'], values, test['dataset']),
                         'best_params': json.dumps(choice['best_params'], sort_keys=True)})
            print(f'{name}: train CV={choice["cv_mean"]:.5f}, test ALL={rows[-1]["test:ALL"]:.5f}',
                  flush=True)
    atomic_csv(out_dir / 'model_results.csv', pd.DataFrame(rows))
    atomic_csv(out_dir / 'predictions_test.csv', predictions)
    atomic_json(completed, evaluation_key)


def run(models=tuple(MODELS), profile='wide', manifest=DEFAULT_MANIFEST,
        out_dir=DEFAULT_OUT, jobs=4, folds=10, seed=0, resume=False,
        evaluate_test=False, dry_run=False, log_every=25):
    if folds < 2 or jobs == 0 or log_every < 1:
        raise ValueError('folds >= 2, jobs != 0 and log_every >= 1 are required')
    if not models or len(set(models)) != len(models):
        raise ValueError('Specify unique model names')
    source = json.loads(Path(manifest).read_text())
    features = source['features']
    if not features or len(set(features)) != len(features) or set(features) & set(META_COLUMNS):
        raise ValueError('The manifest must contain a unique, nonempty feature list without metadata')
    train = load_features('train')
    if folds > len(train):
        raise ValueError('The number of folds exceeds the number of training pairs')
    missing = set(features) - set(train.columns)
    if missing:
        raise ValueError(f'Missing features: {sorted(missing)}')
    candidates = {name: get_candidates(name, profile) for name in models}
    for name, grid in candidates.items():
        print(f'{name:5}: {len(grid):5} configurations x {folds} folds = {len(grid) * folds:6} fits')
    total = sum(len(grid) * folds for grid in candidates.values())
    print(f'Total: {total} CV fits, {len(features)} frozen features, {jobs} workers.', flush=True)
    if dry_run:
        print('Dry run complete. No fitting, NLP preparation, test loading or output files.', flush=True)
        return {'fits': total, 'features': len(features), 'candidates': {n: len(g) for n, g in candidates.items()}}
    out_dir = Path(out_dir)
    signature = fingerprint(train, features, candidates, folds, seed)
    initialize_output(out_dir, signature, resume)
    splits = list(KFold(folds, shuffle=True, random_state=seed).split(train))
    paths = prepare_fold_matrices(train, features, splits, out_dir)
    gold = train['gs'].to_numpy(dtype=float)
    Parallel(n_jobs=jobs)(
        delayed(search_fold)(name, fold, fit, valid, paths[fold - 1], features, gold, grid,
                             out_dir / 'checkpoints' / f'{name}_fold_{fold:02}.csv', log_every)
        for name, grid in candidates.items()
        for fold, (fit, valid) in enumerate(splits, start=1))
    winners = {}
    for name, grid in candidates.items():
        scores = pd.concat([pd.read_csv(out_dir / 'checkpoints' / f'{name}_fold_{fold:02}.csv')
                            for fold in range(1, folds + 1)], ignore_index=True)
        summary, winner = summarize(scores, grid, folds)
        atomic_csv(out_dir / f'{name}_cv_scores_folds.csv', scores)
        atomic_csv(out_dir / f'{name}_cv_results.csv', summary)
        incomplete = int((~summary['complete']).sum())
        if incomplete:
            print(f'{name}: excluding {incomplete} candidates with failed/incomplete folds.', flush=True)
        winners[name] = {'best_params': grid[winner], 'candidate': winner,
                         'cv_mean': float(summary.loc[summary['candidate'] == winner, 'cv_mean'].iloc[0])}
        print(f'{name}: best CV={winners[name]["cv_mean"]:.5f}, params={grid[winner]}', flush=True)
    atomic_json(out_dir / 'best_models.json', {'features': features, 'folds': folds, 'models': winners,
                'protocol': 'Parameters chosen on train only. All winners frozen before test. '
                            'New A/C IDF fitted per fold; original cached IDF fitted on all train. '
                            'CV is conditional on the previously selected feature list.'})
    if evaluate_test:
        evaluate_winners(out_dir, train, features, winners)
    print(f'Results saved in {out_dir}', flush=True)
    return winners


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
    parser.add_argument('--grid', choices=['original', 'wide'], default='wide')
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log-every', type=int, default=25)
    parser.add_argument('--resume', action='store_true', help='reuse compatible checkpoints and fold matrices')
    parser.add_argument('--evaluate-test', action='store_true', help='score each train-CV winner on test at the end')
    parser.add_argument('--dry-run', action='store_true', help='print search sizes without fitting or extracting features')
    args = parser.parse_args()
    run(args.models, args.grid, args.manifest, args.out, args.jobs, args.folds,
        args.seed, args.resume, args.evaluate_test, args.dry_run, args.log_every)
