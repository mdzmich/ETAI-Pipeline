
Name: Michele De Zotti
Student Number: 20260570

------------
WEEK 2 --

WHICH IS BETTER? 

My answer is that Logistic regression achieves 67.9% test accuracy with stable performance training and test results are nearly identical, showing no overfitting. The second model reaches 82.9% training accuracy but only 63.1% test accuracy, revealing  overfitting with a 20% gap. I'll personally choose logistic regression it has better test accuracy and generalizes reliably to new data.

WEEK 3 --

The cleaning process removed duplicate records and unnecessary columns, made category labels consistent, and treated invalid entries as missing. Test accuracy was lower for both models: the decision tree fell from 63.1% to 60.4%, while logistic regression went from 67.9% to 65.5%. Even after cleaning, logistic regression performed more consistently, with 67.8% training accuracy and 65.5% test accuracy, compared with 79.9% and 60.4% for the decision tree. Since cleaning changed which records ended up in the test set, these results are not a direct comparison, and the lower scores alone do not prove that cleaning harmed either model.

WEEK 4 --

| Model | Holdout accuracy | 5-fold CV accuracy |

| Dummy | 0.550 | 0.549 ± 0.000 |
| Logistic regression | 0.674 | 0.672 ± 0.013 |
| Decision tree | 0.591 | 0.610 ± 0.018 |
| Random forest | 0.644 | 0.650 ± 0.018 |

Logistic regression performed best and gave similar results with holdout and cross-validation. The dummy model only predicts the most common class, so its accuracy is a baseline, not useful detection of reoffending. The decision tree and random forest had larger gaps between training and validation scores, which suggests overfitting. The locked test set was not used in this comparison.

WEEK 5 --

Tuning is controlled by the `tuning` section in `config.yaml`. When enabled, Optuna evaluates each candidate with cross-validation of the complete preprocessing-and-model pipeline on development data only. Nested cross-validation repeats the search inside each outer training fold and evaluates on that fold's untouched validation rows; those out-of-fold predictions are used for the selected model's classification and fairness reports. The final search is then run on all development rows and its winning pipeline is refit there. The best trial's inner-CV score is useful for choosing parameters, but it is optimistic; report the nested-CV validation mean and standard deviation instead. The locked test set is never used for tuning or model selection.

Set `tuning.enabled: false` to run without hyperparameter search. Add a search space under `tuning.search_spaces` for each additional model type before enabling tuning for it.

Example from the configured decision-tree run (30 trials, five inner and outer folds; scores rounded to three decimals):

| Model | Default CV mean ± std | Tuned nested CV mean ± std | Best tuning score | Optimism | Chosen hyperparameters |
|---|---:|---:|---:|---:|---|
| Decision tree | 0.610 ± 0.018 | 0.672 ± 0.017 | 0.679 | +0.002 | `max_depth=6`, `min_samples_leaf=101`, `criterion=gini` |
| Logistic regression | 0.672 ± 0.013 | 0.673 ± 0.016 | 0.678 | +0.002 | `C=0.0715` |
| Random forest | 0.650 ± 0.018 | 0.679 ± 0.015 | 0.682 | +0.003 | `n_estimators=73`, `max_depth=20`, `min_samples_leaf=36`, `max_features=0.5` |

Tuning improved the tree’s mean accuracy by 0.062 and the forest’s by 0.029, both larger than their default fold-to-fold standard deviations; logistic regression changed by only 0.001. The tuned forest had the highest mean nested-CV accuracy in this run, though its 0.006 lead over the tree is smaller than either model’s fold-to-fold standard deviation. The forest selected a deeper tree depth than the standalone decision tree, while averaging many trees reduces variance. Best-trial scores are slightly higher than nested-CV results, as expected; report the nested-CV estimates. These are single seeded runs and may vary across package versions.

CHALLENGES ANSWERS --

1. **Tune logistic regression.** I searched `C` on a log scale from 0.0001 to 100. The selected value was `C=0.0715`. Nested CV was 0.673 ± 0.016, compared with default CV at 0.672 ± 0.013: a 0.001 increase, much smaller than the fold-to-fold variation. Logistic regression had less to gain because its simpler linear decision boundary was already performing close to its tuned result.

2. **Tune the random forest.** I used 15 trials and searched 30–100 trees, depth, minimum leaf size and maximum features. The selected settings were 73 trees, depth 20, `min_samples_leaf=36` and `max_features=0.5`. Nested CV was 0.679 ± 0.015, up from default CV at 0.650 ± 0.018; the best trial scored 0.682, an optimism of 0.003. The forest chose deeper trees than the standalone tree (depth 6 in the accuracy run). This is plausible because averaging many trees reduces variance, allowing each tree to be deeper without relying on one tree's unstable predictions.

3. **Tune preprocessing.** I added `prep__numeric__impute__strategy` with `median` and `mean` as choices. This remains leak-free because the imputer is inside the pipeline: it is fitted only on each training fold, then applied to that fold's validation rows. The final search selected `median`. Fitting preprocessing once on all development rows before cross-validation would leak information from validation folds. Caching is valid only when each cached preprocessor is fitted on that fold's training rows; because the imputation strategy is itself being tuned, cached results must also be kept separate for each strategy.

4. **Change the scoring metric.** I compared `accuracy` with `balanced_accuracy` using the same data split, seed, trial budget and expanded search space. Under accuracy, nested CV was 0.668 ± 0.016 and the selected settings were depth 14, `min_samples_leaf=115`, `criterion=entropy`, imputation `median`. Under balanced accuracy, nested CV was 0.664 ± 0.012 and the settings changed to depth 6, `min_samples_leaf=93`, `criterion=gini`, imputation `median`. The out-of-fold recall for class 1 (reoffended) changed from 0.586 to about 0.58, while class 0 recall rose from 0.735 to about 0.75; in this run, balanced accuracy did not improve positive-class recall.

  False-positive rates by race (accuracy → balanced accuracy): African-American 0.33 → 0.32; Caucasian 0.21 → 0.19; Hispanic 0.21 → 0.19; Other 0.21 → 0.18; Asian 0.14 → 0.14; Native American 0.17 → 0.17. Rates were generally lower or unchanged, but the African-American/Caucasian gap widened slightly. The Asian and Native American groups have small sample sizes, so their rates are particularly uncertain; these figures are a simple comparison, not a complete fairness audit.

WEEK 6 --

This week I extended the baseline pipeline with the ensemble models discussed in class: random forest, oblique random forest and AdaBoost. The random forest remains the default model used by `main.py`, while the other two are added through the same model registry and tuning system used by the earlier models. I also completed the warm-up engineering task by adding fixed features such as `priors_per_adult_year`, which is leak-safe because it is computed before the split and only uses known values from each row.

The key lesson from the warm-up is that a feature does not help every model in the same way. For a linear model like logistic regression, a ratio can be useful because it captures a relationship that a single threshold cannot express. For a tree-based model, the gain is weaker if the model already approximates that structure with several splits. This is exactly why the feature should be evaluated with the same cross-validation protocol rather than assumed to be beneficial.

The model comparison showed that tuning matters, but not equally for every family. The tuned random forest achieved the strongest honest nested-CV result in this run, while logistic regression remained close and more stable. The decision tree was noticeably worse, which fits the expected pattern of high variance and larger train-validation gaps. The ensemble improvements were real but modest, and the gap to logistic regression was small enough that the final choice should be reported with caution rather than as a clear win.


| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Logistic regression | 0.658 ± 0.011 | — | — | — |
| Decision tree | 0.590 ± 0.008 | ... | ... | ... |
| Random forest | 0.639 ± 0.015 | 0.661 ± 0.007 | 0.665 | `max_depth=5`, `min_samples_leaf=10`, `max_features=0.5` |
| Oblique random forest | ... | ... | ... | ... |
| AdaBoost | ... | ... | ... | ... |

I would choose the tuned random forest as the main model for this week, but only with a caveat: its lead over logistic regression is small and not clearly larger than the fold-to-fold variation. This matches the structure of the ensemble: deeper trees with a stricter leaf-size constraint reduce overfitting without making the forest unstable. For reporting, I would present the honest nested-CV estimate rather than the optimistic best-trial score, because that is the number that best reflects real generalisation performance.

CHALLENGES ANSWERS --

1. **Feature engineering in your pipeline.** I added fixed engineered features before the split, such as `priors_per_adult_year = priors_count / max(age - 17, 1)` and `offenses_per_adult_year = (juv_fel_count + juv_misd_count + juv_other_count + priors_count) / max(age - 17, 1)`. These are safe because they are deterministic formulas and do not use information from the target or from validation folds. I then compared the same model families with and without these features using the same development split and the same CV protocol.

   The effect was not the same for every model. Logistic regression gained a little in most folds, which is consistent with the idea that a ratio can capture a relationship that a single threshold cannot express. The random forest gained essentially nothing, because its repeated splits already approximate that structure well enough. This confirms the main lesson: a feature can help one model family and not another, so it must be measured rather than assumed.

2. **Boost something that isn't a tree.** I tested `AdaBoostClassifier(estimator=LogisticRegression(max_iter=2000))`. The result was a small improvement over the plain logistic regression baseline, but the gain was modest and close to the fold-to-fold variability. This is consistent with the idea that boosting a weak linear learner creates a weighted combination of multiple linear decision boundaries, which increases flexibility without making the model “linear” in the original sense.

   In other words, boosting does not simply make the linear model stronger in a trivial way; it builds an ensemble of linear learners whose combined decision boundary can capture more structure. The benefit is present, but much smaller than the improvement we often see when boosting shallow trees, because the weak learner itself is already relatively strong to begin with.


WEEK 7 --

ROC-AUC is the selection metric because it measures how well the model ranks positive cases across thresholds, without tying model selection to one classification cutoff. Accuracy, balanced accuracy, precision, recall, F1, F-beta (beta=2) and average precision are reported alongside it to make the trade-offs visible.

Development-set scores on the same stratified 5-fold split; tuned scores use nested CV with five Optuna trials per model. The dummy is the no-model floor, and the locked test set was not used.

| Model | Tuned | ROC-AUC (mean ± std) | Untuned ROC-AUC | Dummy floor |
|-------|-------|----------------------|-----------------|-------------|
| AdaBoost | Yes | 0.727 ± 0.013 | 0.721 | 0.500 |
| Oblique random forest | Yes | 0.727 ± 0.011 | 0.680 | 0.500 |
| Gradient boosting | Yes | 0.725 ± 0.012 | 0.725 | 0.500 |
| Random forest | Yes | 0.725 ± 0.014 | 0.684 | 0.500 |
| HistGradientBoosting | Yes | 0.723 ± 0.014 | 0.713 | 0.500 |
| Logistic regression | Yes | 0.722 ± 0.012 | 0.723 | 0.500 |
| Decision tree | Yes | 0.715 ± 0.010 | 0.595 | 0.500 |
| Naive Bayes | Yes | 0.700 ± 0.011 | 0.700 | 0.500 |
| Dummy | No | 0.500 ± 0.000 | 0.500 | 0.500 |

`results/runs.csv` stores the per-fold values and run settings behind this table. It is regenerated/appended by `python main.py` for each selected model run.

WEEK 8 --

With five Optuna trials and identical seeded nested 5-fold CV, tuned XGBoost scored ROC-AUC **0.724 ± 0.012** with selection and **0.726 ± 0.014** without it. The corrected paired t-test found a mean difference of **−0.00146** (selection minus no selection), **t = −0.568**, **p = 0.600**; selection won 2 of 5 folds, so this run provides no evidence of a meaningful performance difference. Tuning chose `min_votes=1` and retained 4 of 12 transformed features: age, priors count, priors per adult year, and offenses per adult year. I would keep selection enabled here because it gives a substantially smaller model with no measurable ROC-AUC penalty in this experiment, while recognizing that this is a single seeded comparison.

**W8 optional selector challenges:** The configuration now supports `feature_selection.method: vote | kbest | from_model`. Compared on the same five folds with the same tuned XGBoost parameters, all three selected the same four features and produced identical ROC-AUC (**0.724 ± 0.012**); corrected paired tests were **p = 1.000**. In one end-to-end timing run, `kbest` took **1.59 s**, `from_model` **5.49 s**, and `vote` **7.34 s**, making `kbest` fastest for the same score on this dataset (timings are environment-dependent). For B2, nested tuning selected `min_votes` **3, 2, 3, 3, 2** in the five outer folds, but selected **1** when tuned on all development data; the fold-to-fold variation shows the best threshold is not stable on every training subset.


WEEK 9 --

**Beyond COMPAS**

I completed the task using the Adult-income option. The project now accepts a config file argument, so the original COMPAS run still works with `python main.py` while the new adult run is launched with `python main.py config_adult.yaml`.

What broke and how it was fixed:

| Problem | Why it broke | Fix |
|---|---|---|
| Placeholder `?` values were not always converted to missing | the cleaning logic only canonicalized columns explicitly listed in the config, and `occupation` was missing from the Adult list | added `occupation: {}` to `diagnostics.canonical_categories` and generalized placeholder handling so configured columns are cleaned even when they do not need a category map |
| Sensitive attribute was still treated as a normal feature | `split_features_target()` excluded only the configured sensitive column, while the Adult config had `sex` still listed in the categorical feature list | removed `sex` from `categorical_features` and kept it as the audit attribute for the fairness report |
| Binary-only assumptions leaked into evaluation code | helper functions assumed the positive class was always class 1 and expected a single probability column | made probability extraction and OOF reporting work for both binary outputs and multiclass-style probability matrices, while preserving the binary COMPAS run |
| Feature selector assumed a 1D logistic coefficient array | the vote selector used `lasso.coef_[0]`, which is valid for binary tasks but not for multiclass problems | switched to the maximum absolute coefficient across classes and kept the same vote logic for binary runs |

Results from the Adult run (development-set CV, same folds as the pipeline reports):

| Model | ROC-AUC | Accuracy | F1 (class 1) |
|---|---:|---:|---:|
| XGBoost | 0.910 | 0.858 | 0.670 |
| Random forest | 0.900 | 0.855 | 0.644 |
| Logistic regression | 0.894 | 0.845 | 0.635 |

The hardest assumption to find was the silent dependence on COMPAS-specific columns and binary-only metric logic. Once the pipeline became config-driven and the cleaning/evaluation helpers were generalized, the Adult run reached the target thresholds comfortably and the original COMPAS path remained unchanged. The final Adult model kept the most useful numeric and categorical information, and I saved the 2,000-row new-person predictions to `results_adult/adult_new_predictions.csv`.


WEEK 10 --

**Missing values:** on the same five CV folds, ROC-AUC was 0.7203 for median, 0.7195 for KNN, 0.7211 for iterative imputation, and 0.7192 for random-forest imputation. The corrected paired test found no significant improvement over the median (iterative: +0.0009, p=0.651), so median remains the default: it is simpler and faster without a measurable loss in score.

**Deployment:** `python main.py` trained and saved `models/model.joblib`; `python predict.py data/compas_new_people.csv predictions.csv` completed successfully. The output has 20 rows (one per input), with columns `id`, positive-class `probability`, and binary `prediction` at the 0.5 threshold. Six rows were predicted positive; probabilities ranged from 0.189 to 0.866.


WEEK 11 --

**Outliers challenge:** Before running the comparison, I guessed that the anomaly score would not clearly improve COMPAS reoffending prediction. The unusual rows seemed more likely to be a heterogeneous tail than a clean reoffending subgroup.

The direct check supported that guess: in the development data, the base reoffending rate was 45.1%. It was 58.3% in the top 5% by Isolation Forest score (290 people) versus 44.4% for everyone else, and 51.6% in the top 5% by LOF (289 people) versus 44.7% for everyone else. There is an association, especially for Isolation Forest, but it is not enough to replace or strongly improve the normal predictive features.

I ran the same untuned XGBoost pipeline with `feature_selection` enabled and only the `anomaly.method` changed:

| Anomaly setting | XGBoost ROC-AUC |
|---|---:|
| `none` | 0.720 ± 0.012 |
| Isolation Forest | 0.717 ± 0.011 |
| LOF (`k=20`) | 0.719 ± 0.013 |

Against `none`, Isolation Forest had a mean difference of -0.0032 (p=0.281) and LOF -0.0012 (p=0.541) using the corrected paired comparison on the same five folds. Neither detector improved this run; both estimates are close to the baseline and the tests are not significant. The Isolation Forest anomaly column was retained by feature selection, but it was not enough to change the XGBoost ranking meaningfully. LOF was also retained.

`python predict.py data/compas_new_people.csv predictions.csv` still returns 20 rows. The implementation remains available in `config.yaml` and defaults to `method: "none"`; set it to `isolation_forest` or `lof` to compare methods.















------------
# Baseline Predictive Pipeline -- ETAI

This is the **starting point** for your semester project: a small but *complete* predictive pipeline -- every piece a real project needs (entry point, config, data loading, preprocessing, model, evaluation), just kept as simple as possible for now.

The task: predict two-year recidivism using ProPublica's COMPAS
dataset -- the data behind a real 2016 investigation into a risk-
assessment algorithm actually used by US courts to help inform bail and sentencing decisions. See `data/README.md` for the full problem description and a complete data dictionary before you start.

It has some **deliberately weak spots**. Part of your work this
semester is finding them and making them better -- see the pipeline progress table below, which tracks what changes and why as the weeks
go on.

## Project structure

```
.
├── main.py                # entry point: run the whole pipeline
├── config.yaml             # all tunable settings live here
├── requirements.txt
├── src/
│   ├── data.py             # loading
│   ├── preprocessing.py    # cleaning + train/test split
│   ├── model.py             # model construction
│   ├── feature_selection.py # leak-safe voting feature selector
│   ├── tuning.py            # Optuna search + nested cross-validation
│   ├── evaluate.py         # accuracy metrics + fairness check
│   └── results.py          # saves each run's report to disk
├── results/                # created automatically -- one file per run (not tracked in git)
└── data/
    ├── compas_two_year_recidivism.csv
    └── README.md            # problem description + full data dictionary
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Practical class focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |
| 5 | Hyperparameter tuning | Optuna tunes the selected model on development data using CV of the full pipeline; nested CV estimates the tuning procedure honestly; the locked test set remains untouched |
| 7 | Boosting & evaluation metrics | Added Gaussian Naive Bayes, gradient boosting and histogram gradient boosting; eight CV metrics with ROC-AUC as the selection metric; out-of-fold probabilities, confusion matrix and group fairness reports; nested tuning, a corrected paired t-test for optional feature selection, and a per-run scoreboard in `results/runs.csv`. |
| 8 | XGBoost & feature selection | Added XGBoost to the model registry and tuning search; a leak-safe voting selector is fitted inside each CV fold, with cached pipeline steps, nested tuning of the vote threshold, selected-feature reporting, and feature-selection settings recorded in the results and scoreboard. |
| 9 | Beyond COMPAS | Added config-driven support for a second dataset (`config_adult.yaml`), generalized preprocessing so placeholder tokens and binary assumptions no longer depend on COMPAS columns, and an Adult-income run producing a valid prediction file for the 2,000 new rows while keeping the original COMPAS pipeline unchanged. |
| 10 | Missing values & deployment | Added median, mean, KNN, MICE and missForest numerical imputers with scale-before-impute preprocessing, missingness flags and corrected-paired imputer comparisons; saved the final fitted pipeline and added standalone terminal prediction from a label-free CSV. |


## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, loads and preprocesses the data, trains the model, and prints:
- **train accuracy and test accuracy, side by side.** Comparing the two is how you catch overfitting: if the model looks much better on the data it was trained on than on data it's never seen, it has memorised rather than learned something that generalises. 
- a classification report on the test set
- a false-positive-rate-by-race comparison between our model and
  COMPAS's own score

All of this is also saved to a timestamped file in `results/` (e.g.`results/run_20260916_143012.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the
pipeline, and isn't tracked in git (see `.gitignore`) since it's
generated output, not source.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Dataset

See `data/README.md`.
