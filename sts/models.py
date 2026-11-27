"""Train and evaluate regressors on the precomputed features.

    python -m sts.models [--sets "all features" ...] [--models ridge svr hgb lgbm]

Reads results/features_{train,test}.csv (written by `python -m sts.evaluate`), so no
NLP runs here. For every (feature set, model):
  1. Grid search with 10-fold CV on train (Pearson), refitting the best configuration.
  2. Leave-one-dataset-out on train with those settings: train on two datasets,
     score the third. Estimates robustness to unseen domains, like the surprise sets.
  3. One final score on test, per dataset and ALL.

Choices are made on train only (1 and 2); test is reported, never used for selection.
The CV score of the best configuration is slightly optimistic (no nested CV), which is
fine for comparing configurations. Writes model_results.csv and predictions_test.csv
to results/ by default; use --out to keep a separate experiment.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .data import PROJECT_DIR
from .features import build_metrics, feature_info
from .weighting import WordWeights

RESULTS_DIR = PROJECT_DIR / 'results'
META_COLUMNS = ['s1', 's2', 'gs', 'dataset']
TARGET_ALL = 0.7562  # 10th place on ALL: full marks for results

# ---------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------

# One or two representatives per family, chosen from train correlations (see
# metric_correlations.csv). Near-duplicates (r > 0.9 with each other) and dominated
# variants (all _min aggregates, NaN-heavy 3/4-gram __nostop features) are left out.
CURATED = {
    'lexical': [
        'tfidf_cosine_lemma_1gram', 'tfidf_cosine_lemma_1gram__nostop',
        'weighted_overlap_lemma_1gram', 'weighted_overlap_lemma_1gram__nostop',
        'tfidf_cosine_word_1gram',
        'tfidf_cosine_lemma_2gram_sum', 'tfidf_cosine_lemma_3gram_sum', 'jaccard_lemma_4gram',
        'jaccard_lemma__nostop', 'jaccard_lemmas_plus_ne__nostop',
        'gst_char_mm3', 'gst_char_mm5__nostop', 'gst_word_mm1__nostop',
        'negation_mismatch',
    ],
    'syntactic': [
        'jaccard_pos_lemma__nostop', 'jaccard_dependency',
        'pos_1gram_upos_jaccard', 'pos_2gram_upos_jaccard',
    ],
    'semantic': [
        'wordnet_overlap_path', 'wordnet_overlap_wup', 'jaccard_words_senses_plus_ne',
    ],
}


def feature_groups() -> pd.Series:
    """Feature name -> group, from the metric registry (no NLP or weights needed)."""
    empty = WordWeights(Counter(), Counter(), 0, 'lemma')
    return feature_info(build_metrics(empty, empty))['group']


def feature_sets() -> Dict[str, List[str]]:
    """The spec's experiments (lexical, syntactic, combined, + semantic), plus all features."""
    groups = feature_groups()
    sets = {
        'lexical': CURATED['lexical'],
        'syntactic': CURATED['syntactic'],
        'lexical+syntactic': CURATED['lexical'] + CURATED['syntactic'],
        'curated (all groups)': CURATED['lexical'] + CURATED['syntactic'] + CURATED['semantic'],
        'all lexical': list(groups[groups == 'lexical'].index),
        'all features': list(groups.index),
    }
    selected_path = RESULTS_DIR / 'feature_selection' / 'selected_features.json'
    if selected_path.exists():
        sets['permutation selected'] = json.loads(selected_path.read_text())['features']
    extended_path = RESULTS_DIR / 'feature_extensions' / 'selected_features.json'
    if extended_path.exists():
        extended = json.loads(extended_path.read_text())
        sets['extended selected'] = extended['features']
        sets['selected + all three'] = extended['baseline_features'] + extended['new_features']
    predicate_path = RESULTS_DIR / 'predicate_extensions' / 'selected_features.json'
    if predicate_path.exists():
        predicate = json.loads(predicate_path.read_text())
        sets['predicate selected'] = predicate['features']
        sets['selected + all five'] = predicate['baseline_features'] + predicate['new_features']
    return sets


# ---------------------------------------------------------------------------
# Models and grids
# ---------------------------------------------------------------------------

def _impute_scale(model):
    # Undefined scores (e.g. no bigrams) count as 0 similarity, as in evaluate.py.
    return make_pipeline(SimpleImputer(strategy='constant', fill_value=0), StandardScaler(), model)


MODELS = {
    'ridge': (_impute_scale(Ridge()), {'ridge__alpha': [0.1, 1, 10, 100, 1000]}),
    'svr': (_impute_scale(SVR(kernel='rbf')), {
        'svr__C': [0.1, 1, 10, 100],
        'svr__gamma': ['scale', 0.01, 0.1],
        'svr__epsilon': [0.1, 0.3, 0.5],
    }),
    # Handles NaN natively; early stopping replaces tuning the number of trees.
    'hgb': (HistGradientBoostingRegressor(max_iter=1000, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=20, random_state=0), {
        'learning_rate': [0.03, 0.1],
        'max_leaf_nodes': [7, 15, 31],
        'min_samples_leaf': [10, 30],
        'l2_regularization': [0.0, 1.0],
    }),
    # Native NaN handling; tune the tree count using train CV. One thread per fit
    # avoids nested parallelism with GridSearchCV.
    'lgbm': (LGBMRegressor(objective='regression', random_state=0, n_jobs=1, verbosity=-1), {
        'learning_rate': [0.03, 0.1],
        'n_estimators': [200, 500],
        'num_leaves': [7, 15, 31],
        'min_child_samples': [10, 30],
        'reg_lambda': [0.0, 1.0],
    }),
}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def pearson(y_true, y_pred) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # constant predictions -> NaN
        return pearsonr(y_true, y_pred)[0]


def predict(model, X: pd.DataFrame) -> np.ndarray:
    # Gold scores lie in [0, 5].
    return np.clip(model.predict(X), 0, 5)


def leave_one_dataset_out(model, X: pd.DataFrame, y: pd.Series, datasets: pd.Series) -> Dict[str, float]:
    scores = {}
    for held_out in datasets.unique():
        test = datasets == held_out
        fitted = clone(model).fit(X[~test], y[~test])
        scores[f'lodo:{held_out}'] = pearson(y[test], predict(fitted, X[test]))
    scores['lodo:mean'] = float(np.mean(list(scores.values())))
    return scores


def test_scores(y: pd.Series, pred: np.ndarray, datasets: pd.Series) -> Dict[str, float]:
    scores = {f'test:{d.replace("surprise.", "")}': pearson(y[datasets == d], pred[(datasets == d).values])
              for d in datasets.unique()}
    scores['test:mean'] = float(np.mean(list(scores.values())))
    scores['test:ALL'] = pearson(y, pred)
    return scores


def load_features(split: str) -> pd.DataFrame:
    frame = pd.read_csv(RESULTS_DIR / f'features_{split}.csv', keep_default_na=True)
    for extension_dir in ('feature_extensions', 'predicate_extensions'):
        extension_path = RESULTS_DIR / extension_dir / f'new_features_{split}.csv'
        if extension_path.exists():
            extra = pd.read_csv(extension_path, keep_default_na=True)
            pd.testing.assert_frame_equal(frame[META_COLUMNS], extra[META_COLUMNS],
                                          check_exact=False, rtol=0, atol=1e-12)
            new_columns = [column for column in extra if column not in frame]
            frame = frame.join(extra[new_columns])
    return frame


def run(set_names: List[str], model_names: List[str], folds: int = 10,
        out_dir: Path = RESULTS_DIR, jobs: int = -1) -> pd.DataFrame:
    train, test = load_features('train'), load_features('test')
    sets = feature_sets()
    cv = KFold(folds, shuffle=True, random_state=0)
    scorer = make_scorer(pearson)

    rows, predictions = [], test[META_COLUMNS].copy()
    for set_name in set_names:
        features = sets[set_name]
        missing = [f for f in features if f not in train.columns]
        if missing:
            raise KeyError(f'{set_name}: features missing from features_train.csv: {missing}')
        X_train, X_test = train[features], test[features]

        for model_name in model_names:
            start = time.time()
            estimator, grid = MODELS[model_name]
            search = GridSearchCV(estimator, grid, scoring=scorer, cv=cv, n_jobs=jobs)
            search.fit(X_train, train['gs'])

            pred = predict(search.best_estimator_, X_test)
            predictions[f'{set_name} | {model_name}'] = pred
            row = {'feature_set': set_name, 'model': model_name, 'n_features': len(features),
                   'cv10': search.best_score_,
                   **leave_one_dataset_out(search.best_estimator_, X_train, train['gs'], train['dataset']),
                   **test_scores(test['gs'], pred, test['dataset']),
                   'best_params': search.best_params_, 'secs': round(time.time() - start, 1)}
            rows.append(row)
            print(f'{set_name:22} {model_name:6} cv10={row["cv10"]:.3f} lodo={row["lodo:mean"]:.3f} '
                  f'test ALL={row["test:ALL"]:.3f}  ({row["secs"]}s)')

    results = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(out_dir / 'model_results.csv', index=False)
    predictions.to_csv(out_dir / 'predictions_test.csv', index=False)
    return results


if __name__ == '__main__':
    all_sets = list(feature_sets())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sets', nargs='+', default=all_sets, choices=all_sets, metavar='SET',
                        help=f'feature sets to run (default: all): {all_sets}')
    parser.add_argument('--models', nargs='+', default=list(MODELS), choices=list(MODELS))
    parser.add_argument('--out', type=Path, default=RESULTS_DIR,
                        help='output directory (input features are always read from results/)')
    parser.add_argument('--jobs', type=int, default=-1, help='parallel grid-search workers (default: all CPUs)')
    args = parser.parse_args()

    results = run(args.sets, args.models, out_dir=args.out, jobs=args.jobs)
    cols = ['feature_set', 'model', 'n_features', 'cv10', 'lodo:mean', 'test:mean', 'test:ALL']
    print(f'\nWritten to {args.out}. Target on test ALL: {TARGET_ALL}')
    print(results[cols].round(3).to_string(index=False))
