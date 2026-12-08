# Code for IJASEIT-22296

**Auditing Label Leakage in Student Stress-Level Classification: A Leakage-Free Evaluation of Random Forest–XGBoost Stacking on Lifestyle Data**

Riza Arifudin, Rizqi Fitriyani, Endang Sugiharti, Yahya Nur Ifriza, Ferda Ernawan.
*International Journal on Advanced Science, Engineering and Information Technology* (IJASEIT).

This repository reproduces every table and figure in the paper.

## Contents

| File | Purpose |
|---|---|
| `check_dataset.py` | Dataset checksum, label-rule audit (Section III.A), 24-hour identity, key correlations |
| `run_experiments.py` | Hyperparameter search, hold-out evaluation, repeated splits, robustness analysis, feature importance (Tables II–VII) |
| `make_figures.py` | Figs. 1–6 |
| `results/` | JSON outputs used in the published tables |
| `data/` | Download instructions; the CSV is not redistributed |
| `requirements.txt` | Pinned library versions |

## Steps

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. download the CSV into data/ (see data/README.md), then
python check_dataset.py data/student_lifestyle_dataset.csv

# 2. experiments (about 30–60 min on a 4-core laptop; tuning dominates)
python run_experiments.py data/student_lifestyle_dataset.csv results_new

# 3. figures
python make_figures.py data/student_lifestyle_dataset.csv results_new figures
```

Phases can be run separately, e.g. `python run_experiments.py data/... results_new main repeat`
(the `tune` phase must have been run first, because later phases read `tuned.json`).

## Where each result comes from

| Paper | Output |
|---|---|
| Label rule, 24-h identity, r(GPA, study) | `check_dataset.py`, `env.json` |
| Table II (search spaces, selected values, CV macro F1) | `tuned.json` |
| Tables III–IV, McNemar tests, Figs. 3–4 | `main.json` |
| Table V | `repeat.json` |
| Table VI, Fig. 5 | `robust.json` |
| Table VII, Fig. 6 | `importance.json` |

## Protocol summary

* Stratified 80:20 split (`random_state = 42`); the test set is never scaled with test statistics, resampled or used for tuning.
* StandardScaler → ADASYN (`sampling_strategy='not majority'`, `n_neighbors=5`) → RandomUnderSampler (`sampling_strategy='not minority'`) → classifier, refitted inside every training fold with `imblearn.pipeline.Pipeline`. SMOTE is used only if ADASYN cannot generate samples (perfectly separated input); the number of fallbacks is stored in the JSON files.
* RF: `GridSearchCV`, 324 combinations. XGBoost and meta-learner: `RandomizedSearchCV`, 40 combinations. Stratified 5-fold CV, macro F1.
* Stacking: 5-fold out-of-fold RF probabilities plus standardized predictors → XGBoost; Stack-P uses the probabilities only.
* Robustness: Gaussian noise N(0, σ²) on the five hourly predictors, clipped at 0; σ_test ∈ {0.1, 0.2, 0.3, 0.5}, 30 repetitions (seeds 1000–1029); σ_train ∈ {0, 0.2, 0.5}.

**Nesting.** All tuning and meta-feature generation use only the training partition of the primary split. The procedure is not fully nested: the meta-learner is tuned on out-of-fold features generated with RF hyperparameters selected on the same partition, and the repeated-split analysis (seeds 0–9) reuses the hyperparameters selected on the primary split (see Section II.D of the paper).

**Determinism.** RF results are identical across machines. `RandomizedSearchCV` can select different XGBoost combinations under other NumPy or Python versions, which changes the reduced-setting XGBoost and stacking numbers slightly; use the pinned versions to reproduce the published values exactly.

## Citation

If you use this code, please cite the paper (full reference to be added after publication).

## License

MIT (see `LICENSE`).
