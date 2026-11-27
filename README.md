# STS: SemEval 2012 Task 6

Predict the semantic similarity (0–5) of sentence pairs, scored by Pearson correlation on **ALL** (all five test sets pooled). Target: **0.7562** (10th place). Baseline: 0.311.

No pretrained embeddings and no external corpora: only the provided data, plus NLTK/spaCy resources (WordNet, Brown IC).

## Structure

```
Project/
├── sts/                      # the package
│   ├── data.py               # load_split('train'|'test') -> DataFrame[s1, s2, gs, dataset]
│   ├── preprocessing.py      # normalisation, one spaCy parse per sentence, s.nostop view
│   ├── jaccard_similarities.py  # word/lemma/n-gram/NE/sense Jaccard, dependency triples
│   ├── weighting.py          # IDF weights (from train sentences), weighted overlap, tf-idf cosine
│   ├── string_sim.py         # greedy string tiling, LCS, longest common substring, char n-grams
│   ├── surface.py            # number and length features
│   ├── negation.py           # negation feature
│   ├── syntactic.py          # POS n-grams, subject/verb/object roles
│   ├── wordnet_similarities.py  # synset measures, Lesk, WordNet-augmented overlap
│   ├── features.py           # registry of every metric + feature-matrix builder
│   ├── evaluate.py           # computes all features, per-feature correlations
│   └── models.py             # Ridge / SVR / gradient boosting, CV, test scoring
├── results/                  # outputs (see below)
├── train/ test-gold/ trial/  # SemEval data
├── task6-submissions/        # official 2012 system outputs
└── top_papers/               # UKP, TakeLab, UNT papers
```

Every metric takes two `ProcessedSentence`s. Metrics that depend on stopwords run twice, on `(s1, s2)` and `(s1.nostop, s2.nostop)`, giving features `<name>` and `<name>__nostop`.

## Running

From `Project/`, using the LABS venv (`../LABS/.venv/bin/python`):

```bash
python -m sts.evaluate     # ~10 min: computes all 148 features (WordNet is the slow part)
python -m sts.models       # ~4 min: grid search + evaluation for every feature set × model
python -m sts.models --sets "all features" --models hgb   # a subset
```

`sts.models` reads the saved feature CSVs, so it never re-runs NLP. To add a metric: write it in the relevant module, register it in `features.py`, re-run both commands.

## Results (`results/`)

| file | contents |
|---|---|
| `metric_correlations.csv` | Pearson r of every single feature, per dataset and ALL, train and test |
| `features_{train,test}.csv` | raw feature matrices (+ `s1, s2, gs, dataset`) |
| `model_results.csv` | per (feature set, model): 10-fold CV, leave-one-dataset-out, test per dataset + ALL, best params |
| `predictions_test.csv` | test predictions of every configuration, for error analysis |

**Protocol:** choose features and hyperparameters on train only (10-fold CV; leave-one-dataset-out as a robustness check). Test is scored once and never used for selection.

**Current best** (all 148 features, chosen on 10-fold CV): gradient boosting, CV 0.881, **test ALL 0.782**. Ridge 0.779, SVR 0.784. UKP (1st) scored 0.823.

## Next steps

1. **Reduce the feature set** with permutation importance from the all-features gradient-boosting model (CV on train), then rebuild `CURATED` in `models.py`. Aim for ~20–30 features matching the all-features score.
2. **Per-dataset models** (as UKP): train on MSRpar for MSRpar test, etc.; all-train model for OnWN and SMTnews. We roughly match UKP per dataset but trail on ALL.
3. **Widen the grids** where the best value sits on the boundary (Ridge α, gradient boosting learning rate / leaves, SVR C).
4. **More features:** relation-only dependency overlap `(head POS, rel, child POS)`, IDF-weighted WordNet aggregation and Resnik (UKP), word n-gram containment.
5. **Speed up WordNet:** cache `word_similarity` with symmetric keys.
6. **Analysis:** rank against `task6-submissions/`, error analysis from `predictions_test.csv`, importance plots.
7. **Tidy:** `negation_mismatch` currently returns 1.0 when negation *agrees*; rename it or flip it back.
