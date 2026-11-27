"""Original and wider parameter grids for the four existing STS regressors.

The wider tree grids use separate blocks for slower learning, regularization and
sampling, keeping the search in hundreds rather than multiplying every option.
This module defines candidates only; importing it never starts training.
"""
from __future__ import annotations

from sklearn.model_selection import ParameterGrid

from .models import MODELS

GRID_PROFILES = ('original', 'wide')
WIDE_GRIDS = {
    'ridge': {
        'ridge__alpha': [1e-4, 1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0,
                         30.0, 100.0, 1000.0, 1e4, 1e5],
    },
    'svr': {
        'svr__C': [0.1, 1, 10, 100, 1000],
        'svr__gamma': ['scale', 0.001, 0.003, 0.01, 0.03, 0.1],
        'svr__epsilon': [0.05, 0.1, 0.3, 0.5, 0.7, 1.0],
    },
    'hgb': [
        {  # Main grid, including every original setting.
            'learning_rate': [0.03, 0.1], 'max_leaf_nodes': [7, 15, 31, 63],
            'min_samples_leaf': [5, 10, 30], 'l2_regularization': [0.0, 1.0, 10.0],
        },
        {  # Slower learning gets a larger iteration budget; early stopping stays on.
            'learning_rate': [0.01], 'max_iter': [2000],
            'max_leaf_nodes': [15, 31, 63], 'min_samples_leaf': [5, 10, 30],
            'l2_regularization': [0.0, 1.0, 10.0],
        },
        {  # Feature sampling, without crossing it with every slow-learning setting.
            'learning_rate': [0.03, 0.1], 'max_features': [0.6, 0.8],
            'max_leaf_nodes': [15, 31, 63], 'min_samples_leaf': [10, 30],
            'l2_regularization': [0.0, 1.0, 10.0],
        },
        {
            'learning_rate': [0.03, 0.1], 'max_leaf_nodes': [15, 31, 63],
            'min_samples_leaf': [10, 30], 'l2_regularization': [100.0],
        },
    ],
    'lgbm': [
        {  # Includes all original configurations, plus more trees and leaves.
            'learning_rate': [0.03, 0.1], 'n_estimators': [200, 500, 1000],
            'num_leaves': [7, 15, 31, 63], 'min_child_samples': [10, 30],
            'reg_lambda': [0.0, 1.0],
        },
        {
            'learning_rate': [0.01], 'n_estimators': [1000, 2000],
            'num_leaves': [15, 31, 63], 'min_child_samples': [10, 30],
            'reg_lambda': [0.0, 1.0, 10.0],
        },
        {  # Extend both ends of the leaf-size range with several penalty strengths.
            'learning_rate': [0.03], 'n_estimators': [500, 1000],
            'num_leaves': [15, 31], 'min_child_samples': [5, 50],
            'reg_lambda': [0.0, 1.0, 10.0, 100.0],
        },
        {
            'learning_rate': [0.03], 'n_estimators': [500, 1000],
            'num_leaves': [15, 31, 63], 'min_child_samples': [10, 30],
            'reg_lambda': [10.0, 100.0],
        },
        {  # Column sampling alone.
            'learning_rate': [0.03], 'n_estimators': [500, 1000],
            'num_leaves': [15, 31, 63], 'min_child_samples': [10, 30],
            'reg_lambda': [0.0, 1.0], 'colsample_bytree': [0.7, 0.9],
        },
        {  # subsample_freq > 0 is necessary to activate row sampling.
            'learning_rate': [0.03], 'n_estimators': [500, 1000],
            'num_leaves': [15, 31, 63], 'min_child_samples': [10, 30],
            'reg_lambda': [0.0, 1.0], 'subsample': [0.8], 'subsample_freq': [1],
        },
        {  # Row and column sampling together.
            'learning_rate': [0.03], 'n_estimators': [500, 1000],
            'num_leaves': [15, 31, 63], 'min_child_samples': [10, 30],
            'reg_lambda': [0.0, 1.0], 'colsample_bytree': [0.7, 0.9],
            'subsample': [0.8], 'subsample_freq': [1],
        },
        {
            'learning_rate': [0.03], 'n_estimators': [500, 1000],
            'num_leaves': [15, 31], 'min_child_samples': [10, 30],
            'reg_lambda': [0.0, 1.0], 'reg_alpha': [0.1, 1.0],
        },
    ],
}


def get_candidates(model_name: str, profile: str = 'wide') -> list[dict]:
    """Return stable candidates; wide blocks share keys filled from model defaults.

    Default filling makes omitted and explicitly specified default values count
    as the same configuration. Original grids retain exactly their original keys.
    """
    if model_name not in MODELS:
        raise ValueError(f'Unknown model {model_name!r}; choose from {list(MODELS)}')
    if profile not in GRID_PROFILES:
        raise ValueError(f'Unknown grid profile {profile!r}; choose from {GRID_PROFILES}')
    estimator, original = MODELS[model_name]
    if profile == 'original':
        return list(ParameterGrid(original))
    if model_name not in WIDE_GRIDS:
        raise ValueError(f'No wide grid is defined for model {model_name!r}')
    raw = list(ParameterGrid(WIDE_GRIDS[model_name]))
    keys = sorted(set().union(*(params.keys() for params in raw)))
    defaults, seen, candidates = estimator.get_params(), set(), []
    for params in raw:
        effective = {key: params.get(key, defaults[key]) for key in keys}
        fingerprint = tuple(effective.items())
        if fingerprint not in seen:
            seen.add(fingerprint)
            candidates.append(effective)
    return candidates
