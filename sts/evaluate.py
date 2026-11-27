"""Score every feature against the gold standard, per dataset and on ALL.

    python -m sts.evaluate [--out results]

Writes to the output directory:
    metric_correlations.csv   one row per feature: Pearson r per split/dataset, ALL,
                              the mean over datasets, and the number of NaN pairs
    features_train.csv        raw feature matrices (plus s1, s2, gs, dataset), ready
    features_test.csv         for training a regressor

Select features on the train columns only; the test columns are for reporting.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr

from .data import PROJECT_DIR, load_split
from .features import build_metrics, compute_features, feature_info
from .preprocessing import preprocess_many
from .weighting import WordWeights

SPLITS = ('train', 'test')


def pearson(gold: pd.Series, scores: pd.Series) -> float:
    # Undefined scores count as 0 (no evidence of similarity), as in the labs.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # constant input -> NaN, which is the right answer
        return pearsonr(gold, scores.fillna(0))[0]


def correlation_table(features: pd.DataFrame, gold: pd.Series, datasets: pd.Series, prefix: str) -> pd.DataFrame:
    """Pearson r of every feature on each dataset, on ALL, and averaged over datasets."""
    out = {}
    for name in datasets.unique():
        mask = datasets == name
        out[f'{prefix}:{name.replace("surprise.", "")}'] = features[mask].apply(lambda col: pearson(gold[mask], col))
    table = pd.DataFrame(out)
    table[f'{prefix}:mean'] = table.mean(axis=1)
    table[f'{prefix}:ALL'] = features.apply(lambda col: pearson(gold, col))
    table[f'{prefix}:nan'] = features.isna().sum()
    return table


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    data = {}
    for split in SPLITS:
        df = load_split(split)
        df['p1'] = preprocess_many(df['s1'])
        df['p2'] = preprocess_many(df['s2'])
        data[split] = df
    print(f'Preprocessed {sum(len(d) for d in data.values())} pairs in {time.time() - start:.0f}s')

    # IDF weights come from train sentences only (no external data, no test leakage).
    train_sentences = list(data['train']['p1']) + list(data['train']['p2'])
    metrics = build_metrics(WordWeights.fit(train_sentences, unit='word'),
                            WordWeights.fit(train_sentences, unit='lemma'))

    tables = [feature_info(metrics)]
    for split, df in data.items():
        print(f'Computing features on {split}:')
        features = compute_features(df, metrics)
        features.join(df[['s1', 's2', 'gs', 'dataset']]).to_csv(out_dir / f'features_{split}.csv', index=False)
        tables.append(correlation_table(features, df['gs'], df['dataset'], split[:2]))

    results = pd.concat(tables, axis=1).sort_values('tr:ALL', ascending=False)
    results.round(4).to_csv(out_dir / 'metric_correlations.csv', index_label='feature')
    print(f'\n{len(results)} features written to {out_dir}. Top 15 by train ALL:')
    cols = ['group', 'stopwords', 'tr:MSRpar', 'tr:MSRvid', 'tr:SMTeuroparl', 'tr:mean', 'tr:ALL']
    print(results[cols].head(15).round(3).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=PROJECT_DIR / 'results')
    main(parser.parse_args().out)
