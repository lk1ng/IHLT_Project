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
│   ├── alignment.py          # exclusive IDF-weighted alignment and content coverage
│   ├── contextual_numbers.py # quantity/referent/unit overlap
│   ├── predicate_features.py # semantic predicate/argument matching and local contradictions
│   ├── features.py           # registry of every metric + feature-matrix builder
│   ├── evaluate.py           # computes all features, per-feature correlations
│   ├── select_features.py    # train-only permutation importance and subset selection
│   ├── feature_experiments.py # ablations of three additions to the frozen 40-feature set
│   ├── predicate_experiments.py # remaining additions on the 42-feature set, optional HGB tuning
│   ├── validate_lightgbm.py   # LightGBM validation of the frozen predicate subset
│   ├── search_grids.py       # original and wider deduplicated parameter grids
│   ├── grid_search.py        # resumable four-model parameter search on frozen features
│   ├── domain_experts.py     # dataset grouping and global/expert prediction routing
│   ├── domain_models.py      # compare global, individual and pooled experts using OOF
│   └── models.py             # Ridge / SVR / gradient boosting / LightGBM, CV, test scoring
├── results/                  # outputs (see below)
├── train/ test-gold/ trial/  # SemEval data
├── task6-submissions/        # official 2012 system outputs
└── top_papers/               # UKP, TakeLab, UNT papers
```

Every metric takes two `ProcessedSentence`s. Metrics that depend on stopwords run twice, on `(s1, s2)` and `(s1.nostop, s2.nostop)`, giving features `<name>` and `<name>__nostop`.

## Running

From the project root, using a Python environment with `requirements.txt` installed:

```bash
python -m sts.evaluate     # computes all 153 registered features (WordNet is the slow part)
python -m sts.models       # grid search + evaluation for every feature set × model
python -m sts.models --sets "all features" --models hgb   # a subset
python -m sts.models --sets "all features" --models lgbm --jobs 4 --out results/lightgbm
python -m sts.select_features --jobs 4   # select and evaluate a compact HGB subset
python -m sts.feature_experiments --jobs 4 --out results/feature_extensions
python -m sts.predicate_experiments --jobs 4 --tune --out results/predicate_extensions
python -m sts.validate_lightgbm --jobs 4 --out results/predicate_lightgbm
python -m sts.grid_search --grid wide --jobs 4 --resume --evaluate-test --out results/wide_grid
python -m sts.domain_models --jobs 4 --resume --evaluate-test --out results/domain_models
python -m unittest discover -s tests -v
```

`sts.models` reads the saved feature CSVs, so it never re-runs NLP. To add a metric: write it in the relevant module, register it in `features.py`, re-run both commands.

Feature extraction requires spaCy's `en_core_web_sm` pipeline and the NLTK WordNet
resources. The extension run used spaCy 3.8.18, `en_core_web_sm` 3.8.0, NLTK 3.10.4,
and WordNet's existing local resources. It computes only the three new columns;
the original 148-feature CSVs stay unchanged. `sts.models` merges the cached
columns from `results/feature_extensions/new_features_{train,test}.csv` after
checking row metadata, and exposes `extended selected` and `selected + all three`
feature sets alongside the original 40-feature `permutation selected` set.
The next experiment adds its two cached columns from `results/predicate_extensions/`
and exposes `predicate selected` and `selected + all five`; all caches are checked
against the original row metadata before merging.

LightGBM requires the `lightgbm` dependency in `requirements.txt`. It handles missing
feature values directly. Its grid searches 48 configurations on train: learning rate,
tree count, leaves, minimum samples per leaf, and L2 regularization. `--jobs` controls
parallel grid-search workers; each LightGBM fit uses one thread. `--out` changes only
the destination of model results and predictions, keeping the input features in `results/`.

`sts.select_features` uses the previously CV-selected HGB parameters. In each of
10 outer train folds, a separate internal 25% holdout measures permutation
importance with Pearson and five repeats. It also permutes groups of features
with absolute Spearman correlation >= 0.98 together (complete linkage) to diagnose
shared signal. Subset rankings use individual importances; correlated columns
are not discarded automatically.

The outer folds compare 20, 30, 40, 60, 80, 100, 120, and all 148 features. The
smallest size within 0.005 mean Pearson of the full reference is chosen. Mean
importance across the internal holdouts determines the final frozen list, which
is saved before test is loaded. Results, fold scores, importances, and the feature
list go to `results/feature_selection/`. Once that list exists, it is available as
`--sets "permutation selected"` in `sts.models`.

The curve measures the feature-selection procedure, with a different list per
fold; it is not an independent CV score for the final fixed list. Subset size and
the original HGB parameters were selected using train. Precomputed IDF weights
also use all train sentences, as in the original runs. LODO after subset selection
is a descriptive robustness check, not domain-nested feature selection.

## Results (`results/`)

| file | contents |
|---|---|
| `metric_correlations.csv` | Pearson r of every single feature, per dataset and ALL, train and test |
| `features_{train,test}.csv` | raw feature matrices (+ `s1, s2, gs, dataset`) |
| `model_results.csv` | per (feature set, model): 10-fold CV, leave-one-dataset-out, test per dataset + ALL, best params |
| `predictions_test.csv` | test predictions of every configuration, for error analysis |
| `feature_selection/permutation_importance.csv` | mean importance, fold variability, selection frequency, and final membership |
| `feature_selection/selection_curve.csv` | train-only CV comparison of the candidate subset sizes |
| `feature_selection/selected_features.json` | frozen feature list, model settings, selection rule, protocol, and versions |
| `feature_extensions/cv_results.csv` | eight train-only ablations of the three additions, with paired baseline differences |
| `feature_extensions/new_features_{train,test}.csv` | three cached new columns and row metadata |
| `feature_extensions/features_{train,test}.csv` | complete 151-feature matrices, preserving the original 148 columns |
| `feature_extensions/selected_features.json` | extension selected on train before test was read |

**Protocol:** choose features and hyperparameters on train only (10-fold CV; leave-one-dataset-out as a robustness check). Test is scored once and never used for selection.

**Original all-features reference** (148 features, chosen on 10-fold CV): LightGBM, CV **0.8824**,
**test ALL 0.7857**. The previous results are gradient boosting 0.7818, Ridge 0.7788,
and SVR 0.7837. UKP (1st) scored 0.823.

The separate LightGBM run is saved in `results/lightgbm/model_results.csv` and
`results/lightgbm/predictions_test.csv`; the original result files are preserved.
The winning settings are `learning_rate=0.03`, `n_estimators=500`, `num_leaves=15`,
`min_child_samples=10`, and `reg_lambda=1.0`. The run used 48 configurations,
10-fold CV (`shuffle=True`, `random_state=0`), and took 245.6 seconds with four
workers. Leave-one-dataset-out mean Pearson is 0.4903, versus 0.4967 for the
previous gradient boosting model. Test was evaluated after selection on train.
Runtime: Python 3.13.9, LightGBM 4.7.0, scikit-learn 1.9.1, NumPy 2.5.5,
pandas 3.1.1, and SciPy 1.18.1. Earlier saved runs did not record library versions.

**Permutation-selected HGB:** 40 features (26 lexical, 10 syntactic, 4 semantic),
reducing the feature count by 73%. The selection CV curve gives 0.8771 for 40
features versus 0.8801 for 148, a loss of 0.0030 within the predefined 0.005
tolerance. Sizes 20 and 30 lost 0.0088 and 0.0066, respectively. After freezing
the 40-feature list, test ALL was **0.7872**, versus **0.7818** for the full HGB
reference fitted in the same environment. The list was not changed after test.
Descriptive post-selection LODO mean is 0.5397 versus 0.4964 for the reference.
The full selection and evaluation took 69.3 seconds with four workers.

The strongest permutation signals are lemma TF-IDF cosine, mean sentence length,
character bigrams, number agreement, and WordNet path overlap. Inspect the full
ranking and the frozen list in `results/feature_selection/`. To retrain/tune this
fixed subset using the existing model runner:

```bash
python -m sts.models --sets "permutation selected" --models hgb --jobs 4 --out results/selected_hgb
```

That command evaluates a list already selected using all train data; its CV score
is conditional on that selection, unlike the fold-specific selection curve.

**Three additional features:** `semantic_alignment_idf` (A), `content_coverage_min`
(C), and `contextual_number_overlap` (N). A and C share exact lemma/POS matches
followed by maximum-weight one-to-one WordNet path alignment. An edge has weight
`(IDF_left + IDF_right) * similarity`. A divides matched weight by total IDF on
both sides; C is the minimum of the two directional IDF coverages. Proper names
are excluded consistently with the existing WordNet content-word policy. Empty
content on both sides produces NaN; content on only one side produces zero.
Canonical sentence ordering makes matching tie-breaking symmetric.

N uses multiset Dice over `(normalized quantity, referent lemma, normalized unit)`
tuples. It handles common cardinal expressions, units, percentages, and currencies
using dependency-based referents. It is a syntactic heuristic, not a complete
interpreter of dates, ranges, fractions, or financial expressions. With no numbers
on either side it returns 1; with numbers on only one side it returns 0.

The eight HGB ablations use identical 10-fold splits and fixed settings. New IDF
weights are fitted inside each fold and the assignment is recomputed with those
weights. The cached original columns retain their original train-wide IDF. The
40-feature list is fixed here, so these CV scores are conditional on its previous
selection and differ from the earlier fold-specific feature-selection curve.

| additions to 40 | features | CV Pearson | test ALL |
|---|---:|---:|---:|
| none | 40 | 0.8808 | 0.7872 |
| A | 41 | 0.8816 | — |
| C | 41 | 0.8827 | — |
| N | 41 | 0.8814 | — |
| A + C | 42 | 0.8813 | — |
| A + N | 42 | 0.8826 | — |
| **C + N (chosen on train)** | **42** | **0.8837** | **0.7915** |
| A + C + N | 43 | 0.8835 | 0.7928 |

The 42-feature list was frozen before reading test. Only the chosen combination,
the baseline, and the predeclared all-three diagnostic were scored on test; the
test result did not change the choice. The full experiment took 72.7 seconds with
four workers. Both the chosen subset and the all-three diagnostic are reusable:

```bash
python -m sts.models --sets "extended selected" --models hgb --jobs 4 --out results/extended_hgb
python -m sts.models --sets "selected + all three" --models hgb --jobs 4 --out results/all_three_hgb
```

Those commands tune the models again using cached train-wide IDF. Use
`sts.feature_experiments` to reproduce the fixed-model comparison with fold-fitted
IDF for the new columns. The 26 test pairs with no content words in either sentence
keep NaN for A/C, handled natively by HGB.

**Remaining predicate features:** `predicate_argument_similarity` (P) and
`local_contradiction` (L). P extracts each lexical VERB with its own logical
subjects and objects, normalizes passive voice, and compares verbs/arguments with
exclusive WordNet path matches. Missing roles on both sides are ignored; a role
missing on one side scores zero. Predicate pairs are matched one-to-one and the
sum is normalized by the total predicate count. P is NaN if neither sentence has
a VERB, and zero if only one does.

L is a binary heuristic: corresponding predicates with identical/synonymous
verbs and different local negation, or unnegated antonym verbs. Every available
argument role must occur on both sides and reach semantic overlap >= 0.5; at
least one role must be known. Proper names and pronouns match exactly. Negation
is scoped to each verb and its auxiliaries. These rules do not resolve pronouns,
complex control, or AUX-only copulas, and do not constitute full inference.

`sts.predicate_experiments` uses the previously train-selected 42-feature list as
its reference. It tests eight combinations of A/P/L, recomputing baseline C and
optional A with IDF fitted inside each train fold. Optional `--tune` then compares
the existing 24 HGB parameter configurations on the chosen feature combination.
Both decisions are frozen before reading test. Fixed baseline, selected fixed,
selected tuned, and all-five fixed runs are predeclared test comparisons,
deduplicated when their features and parameters coincide. CV remains conditional
on earlier feature choices and is not an independent nested estimate.

The predicate experiment selected **44 features**: the previous 42 plus A and P.
CV Pearson increased from 0.8837 to 0.8845; test ALL increased from **0.7915 to
0.7963**. All five additions (45 features) produced the same scores. L activates
for only 7/2234 train pairs and 8/3108 test pairs, and did not affect the HGB fits;
the grid's minimum leaf sizes are 10 and 30. P is undefined for 38 train pairs
and 264 test pairs without a lexical verb in either sentence.

All 24 HGB settings were compared on train for the selected combination. The
winner retained the previous settings: learning rate 0.03, 31 leaves, minimum
10 samples per leaf, and no L2 regularization. The full run took 140.3 seconds.
Artifacts are in `results/predicate_extensions/`, including ablation and tuning
fold scores, the frozen manifest, 153-feature matrices, and predictions. The
chosen features are available as `--sets "predicate selected"`; the 45-feature
comparison is `--sets "selected + all five"`.

`sts.validate_lightgbm` checks the same frozen 44-feature list with LightGBM. It
compares the existing 48 configurations on the same ten folds, fitting A/C IDF
inside each fold and reusing the label-independent predicate cache. The winning
parameters are saved before loading test. Its artifacts are separate in
`results/predicate_lightgbm/`; the HGB feature selection and results are preserved.
On these 44 features, LightGBM reached CV **0.8874** and test ALL **0.7957**.
The train-selected settings were learning rate 0.03, 500 trees, 31 leaves,
minimum 10 samples per leaf, and L2 regularization 0. The run took 93.0 seconds.
The highest observed test result remains HGB at **0.7963**; the 0.8 target has
not been reached. This comparison did not change the frozen feature lists.

## Wider parameter search

The earlier runs already searched 24 HGB settings and 48 LightGBM settings on the
44-feature subset. A wider search is prepared in `sts.grid_search`; it has not
been trained as part of its preparation. Preview it without fitting, parsing NLP,
reading test, or creating output files:

```bash
.venv/bin/python -m sts.grid_search --grid wide --dry-run
```

Run from the project root:

```bash
.venv/bin/python -u -m sts.grid_search --models ridge svr hgb lgbm --grid wide --jobs 4 --resume --evaluate-test --out results/wide_grid
```

| model | original configurations | wider configurations |
|---|---:|---:|
| Ridge | 5 | 13 |
| SVR | 36 | 180 |
| HGB | 24 | 183 |
| LightGBM | 48 | 340 |

The wider profile contains 716 unique configurations, or **7160 CV fits** with
10 folds. It retains the previous configurations and adds stronger/weaker
regularization, slower learning, more trees/leaves, and row/column sampling in
separate grid blocks. The blocks avoid a full Cartesian product of every option.
Ridge/SVR imputation and scaling are fitted inside each fold. HGB/LightGBM keep
native NaN handling; each fit uses one thread and `--jobs` controls parallel fits.

The default feature manifest freezes the same 44 columns. New A/C IDF weights
are refitted inside each fold, with fold matrices cached once and shared by all
models. Original cached columns still use the original train-wide IDF, and CV
remains conditional on the earlier feature selection. `--grid original` restores
the smaller parameter ranges; `--models hgb lgbm` searches just the two tree models.

Progress is printed every 25 configurations per model/fold. Checkpoints are saved
atomically after every attempted fit. Repeat the **same command** after an
interruption to reuse completed fits and fold matrices; `--jobs` may change.
Failed or incomplete candidates cannot win. Changes to train data, feature order,
folds, seed, grids, library versions or search code require a new output directory.

Each model gets `<model>_cv_results.csv` and `<model>_cv_scores_folds.csv`.
`best_models.json` freezes all model winners before any test access. With
`--evaluate-test`, the winners are then fitted on full train and scored once,
producing `model_results.csv` and `predictions_test.csv`; completed evaluation is
reused on resume. Omit that flag for a train-only search. Old experiment files are
preserved.

## Dataset specialists

The specialist comparison is prepared for manual execution, using the same 44
features and fixed HGB/LightGBM parameters from `results/wide_grid/best_models.json`.
It does not repeat the parameter grid. Preview or run it from the project root:

```bash
.venv/bin/python -m sts.domain_models --dry-run
.venv/bin/python -u -m sts.domain_models --jobs 4 --resume --evaluate-test --out results/domain_models
```

The experiment compares a global regressor, three independent specialists
(MSRpar, MSRvid, SMTeuroparl), and a grouped variant (MSRpar+SMTeuroparl versus
MSRvid). It also tests partial pooling:
`prediction = (1 - alpha) * global + alpha * specialist`, with alpha in
`[0.25, 0.5, 0.75, 1]`. Alpha zero is the single global baseline. There are nine
strategies per model and 18 in total. Grouping the two longer-text sources is a
predeclared comparison, not an assumption that their distributions are identical.

Ten folds are stratified by dataset. Global and specialists share each fold's
feature representation, with A/C IDF fitted on all outer-fit sentences and no
validation rows. Each expert regressor itself uses only the labels of its own
training group. The five distinct training pools are fitted once per model/fold,
reusing the video expert across strategies. This requires **100 CV fits**, plus
at most ten full-train refits for the final test comparisons.

An expert with fewer than `--min-samples 200` fit rows is skipped, and its route
uses the global model. The current 750/750/734 training pairs do not trigger that
guard. OnWN and SMTnews always use the global model: neither has training labels.
Grouping test examples does not provide additional labeled training data.

Strategy selection uses Pearson on all concatenated out-of-fold predictions
(`oof_all`), matching the ALL objective. Mean/std over folds and per-dataset OOF
correlations are also reported. Near ties within 0.0001 favor weaker specialization
and fewer experts. The feature list and model parameters were selected earlier,
so this remains conditional selection CV rather than a fully nested evaluation.

All strategies reuse raw component predictions. Test predictions are clipped
once, after routing/mixing. The selected strategy per model and overall winner
are frozen in `selected_strategy.json` before test is read. With `--evaluate-test`,
global, pure individual, pure grouped, and train-selected mixed strategies are
reported as predeclared comparisons, with duplicate routes evaluated once.

Outputs in `results/domain_models/` include `cv_results.csv`, `oof_predictions.csv`,
`selected_strategy.json`, and, when test evaluation is enabled, `model_results.csv`
and `predictions_test.csv`. Checkpoints are saved after each fitted/skipped group;
repeat the same command with `--resume` after interruption. Old experiment files
are preserved. Omit `--evaluate-test` to run selection using train only.

## Next steps

1. **Extend the 42-feature train-selected baseline** with further complementary signals, choosing additions on train only. Keep the original `CURATED` and 40-feature sets for comparison.
2. **Per-dataset models** (as UKP): train on MSRpar for MSRpar test, etc.; all-train model for OnWN and SMTnews. We roughly match UKP per dataset but trail on ALL.
3. **Widen the grids** where the best value sits on the boundary (Ridge α, gradient boosting learning rate / leaves, SVR C).
4. **More features:** relation-only dependency overlap `(head POS, rel, child POS)`, IDF-weighted WordNet aggregation and Resnik (UKP), word n-gram containment.
5. **Speed up WordNet:** cache `word_similarity` with symmetric keys.
6. **Analysis:** rank against `task6-submissions/`, error analysis from `predictions_test.csv`, importance plots.
7. **Tidy:** `negation_mismatch` currently returns 1.0 when negation *agrees*; rename it or flip it back.
