"""Loading the SemEval 2012 Task 6 data into DataFrames with columns s1, s2, gs, dataset."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

SPLIT_DIRS = {'train': 'train', 'test': 'test-gold'}
DATASETS = {
    'train': ['MSRpar', 'MSRvid', 'SMTeuroparl'],
    'test': ['MSRpar', 'MSRvid', 'SMTeuroparl', 'surprise.OnWN', 'surprise.SMTnews'],
}


def load_dataset(split: str, name: str, data_dir: Optional[Path] = None) -> pd.DataFrame:
    base = (data_dir or PROJECT_DIR) / SPLIT_DIRS[split]
    # Sentences contain quote characters, so quoting must be disabled.
    df = pd.read_csv(base / f'STS.input.{name}.txt', sep='\t', header=None,
                     names=['s1', 's2'], quoting=csv.QUOTE_NONE, keep_default_na=False)
    df['gs'] = pd.read_csv(base / f'STS.gs.{name}.txt', header=None)[0]
    df['dataset'] = name
    return df


def load_split(split: str, datasets: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """All datasets of a split concatenated, in the official order (needed for the ALL score)."""
    names = datasets or DATASETS[split]
    return pd.concat([load_dataset(split, n) for n in names], ignore_index=True)
