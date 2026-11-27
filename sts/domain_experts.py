"""Pure domain grouping and prediction routing for the three known STS domains.

Training and minimum sample counts belong to the experiment runner. Omit an
expert from ``group_predictions`` when it cannot be fitted: routing then keeps
the global prediction for its rows, just as for an unseen domain.
"""
from __future__ import annotations

import math

import numpy as np

KNOWN_DATASETS = ('MSRpar', 'MSRvid', 'SMTeuroparl')
DEFAULT_ALPHAS = (0.25, 0.5, 0.75, 1.0)


def _alpha(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError('alpha must be a finite number between 0 and 1') from error
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('alpha must be a finite number between 0 and 1')
    return value


def _groups(strategy) -> list[tuple[str, ...]]:
    """Canonicalize groups and reject ambiguous membership."""
    groups, seen = [], set()
    for group in strategy['groups']:
        labels = list(group)
        if not labels or any(label not in KNOWN_DATASETS for label in labels):
            raise ValueError('Groups must contain known dataset labels')
        if len(labels) != len(set(labels)) or seen.intersection(labels):
            raise ValueError('A dataset label must occur in at most one group per strategy')
        seen.update(labels)
        groups.append(tuple(sorted(labels)))
    return groups


def build_strategies(alphas=DEFAULT_ALPHAS, dataset_names=KNOWN_DATASETS) -> list[dict]:
    """Global baseline, then individual and grouped experts at each blend weight."""
    names = list(dataset_names)
    if len(names) != len(KNOWN_DATASETS) or set(names) != set(KNOWN_DATASETS):
        raise ValueError('dataset_names must contain each of the three known datasets once')
    alphas = [_alpha(value) for value in alphas]
    if len(alphas) != len(set(alphas)):
        raise ValueError('Blend weights must be unique')
    strategies = [{'name': 'global', 'groups': [names], 'alpha': 0.0}]
    for family in ('individual', 'grouped'):
        for alpha in alphas:
            groups = ([[name] for name in names] if family == 'individual' else
                      [['MSRpar', 'SMTeuroparl'], ['MSRvid']])
            strategies.append({'name': f'{family}_{alpha:g}', 'groups': groups, 'alpha': alpha})
    return strategies


def required_groups(strategies) -> list[tuple[str, ...]]:
    """Return each training pool once, always including the global fallback pool."""
    groups = [tuple(sorted(KNOWN_DATASETS))]
    seen = set(groups)
    for strategy in strategies:
        _alpha(strategy['alpha'])
        for group in _groups(strategy):
            if group not in seen:
                seen.add(group)
                groups.append(group)
    return groups


def route_predictions(global_pred, group_predictions, datasets, strategy) -> np.ndarray:
    """Blend the relevant expert into each known domain; absent experts fall back.

    Expert keys are canonical sorted dataset tuples, and their one-dimensional
    arrays cover all input rows. Inputs are never mutated or clipped.
    """
    alpha, groups = _alpha(strategy['alpha']), _groups(strategy)
    global_values, labels = np.asarray(global_pred), np.asarray(datasets)
    if global_values.ndim != 1 or labels.ndim != 1 or len(global_values) != len(labels):
        raise ValueError('Global predictions and dataset labels must be equally sized vectors')
    if alpha == 0:
        return global_values.copy()
    result = np.asarray(global_values, dtype=float).copy()
    for group in groups:
        expert = group_predictions.get(group)
        if expert is None:
            continue
        expert = np.asarray(expert, dtype=float)
        if expert.ndim != 1 or len(expert) != len(result):
            raise ValueError('Each available expert must predict all input rows')
        mask = np.isin(labels, group)
        if alpha == 1:
            result[mask] = expert[mask]
        else:
            result[mask] = (1 - alpha) * global_values[mask] + alpha * expert[mask]
    return result
