"""Revised experiments for IJASEIT-22296.
Usage: python run_experiments.py data/student_lifestyle_dataset.csv OUTDIR [phase...]
Phases: tune, main, repeat, robust, importance  (default: all)
All resampling (ADASYN + RandomUnderSampler) is performed inside training folds only.
"""
import sys, os, json, time, platform
import numpy as np, pandas as pd, joblib
import sklearn, imblearn, xgboost, scipy
from scipy.stats import binomtest
from sklearn.model_selection import (train_test_split, StratifiedKFold, GridSearchCV,
                                     RandomizedSearchCV)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix, roc_curve)
from sklearn.inspection import permutation_importance
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import ADASYN
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier

DATA, OUT = sys.argv[1], sys.argv[2]
PHASES = sys.argv[3:] or ["tune", "main", "repeat", "robust", "importance"]
os.makedirs(OUT, exist_ok=True)
SEED = 42
ALL = ["Study_Hours_Per_Day", "Extracurricular_Hours_Per_Day", "Sleep_Hours_Per_Day",
       "Social_Hours_Per_Day", "Physical_Activity_Hours_Per_Day", "GPA"]
REDUCED = ["Extracurricular_Hours_Per_Day", "Social_Hours_Per_Day",
           "Physical_Activity_Hours_Per_Day", "GPA"]
SETS = {"full": ALL, "reduced": REDUCED}
HOURLY = [c for c in ALL if c != "GPA"]
CLASSES = ["Low", "Moderate", "High"]

d = pd.read_csv(DATA)
y_all = d["Stress_Level"].map({"Low": 0, "Moderate": 1, "High": 2}).values

def save(name, obj):
    with open(os.path.join(OUT, name), "w") as f: json.dump(obj, f, indent=1, default=float)

def load(name):
    with open(os.path.join(OUT, name)) as f: return json.load(f)

FALLBACK = {"count": 0}
class SafeADASYN(ADASYN):
    """ADASYN; falls back to SMOTE (same k) only when ADASYN cannot generate samples
    because no minority neighbour belongs to another class (perfectly separated input)."""
    def _fit_resample(self, X, y, **kw):
        try:
            return super()._fit_resample(X, y, **kw)
        except RuntimeError:
            from imblearn.over_sampling import SMOTE
            FALLBACK["count"] += 1
            return SMOTE(sampling_strategy=self.sampling_strategy, random_state=self.random_state,
                         k_neighbors=self.n_neighbors).fit_resample(X, y)

def resamplers():
    return [("ada", SafeADASYN(sampling_strategy="not majority", random_state=SEED)),
            ("rus", RandomUnderSampler(sampling_strategy="not minority", random_state=SEED))]

def rf_pipe(**p):
    return Pipeline([("sc", StandardScaler())] + resamplers() +
                    [("m", RandomForestClassifier(random_state=SEED, n_jobs=1, **p))])

def xgb_model(**p):
    return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                         random_state=SEED, n_jobs=1, **p)

def xgb_pipe(**p):
    return Pipeline([("sc", StandardScaler())] + resamplers() + [("m", xgb_model(**p))])

RF_GRID = {"m__n_estimators": [100, 200, 300], "m__max_depth": [5, 10, None],
           "m__min_samples_split": [2, 5, 10], "m__min_samples_leaf": [1, 5, 10],
           "m__max_features": ["sqrt", "log2"], "m__max_samples": [0.8, None]}
XGB_SPACE = {"m__n_estimators": [100, 200, 300, 400, 500], "m__max_depth": [3, 4, 5, 6],
             "m__learning_rate": [0.01, 0.05, 0.1, 0.2], "m__subsample": [0.6, 0.8, 1.0],
             "m__colsample_bytree": [0.6, 0.8, 1.0], "m__min_child_weight": [1, 5, 10, 15],
             "m__gamma": [0, 0.5, 1.0], "m__reg_lambda": [1, 5, 10, 15],
             "m__reg_alpha": [0, 0.5, 1.0, 5.0]}
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)

class Stacking(BaseEstimator, ClassifierMixin):
    """RF base learner (scaler+ADASYN+RUS inside every fit) -> XGBoost meta-learner.
    Meta-features = 5-fold OOF RF probabilities [+ standardized original predictors]."""
    def __init__(self, rf_params=None, meta_params=None, use_x=True):
        self.rf_params, self.meta_params, self.use_x = rf_params, meta_params, use_x
    def _meta(self, P, X):
        return np.hstack([P, self.sc_.transform(X)]) if self.use_x else P
    def oof(self, X, y):
        P = np.zeros((len(X), 3))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
            P[va] = rf_pipe(**self.rf_params).fit(X[tr], y[tr]).predict_proba(X[va])
        return P
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.sc_ = StandardScaler().fit(X)
        M = self._meta(self.oof(X, y), X)
        self.base_ = rf_pipe(**self.rf_params).fit(X, y)
        self.meta_ = Pipeline(resamplers() + [("m", xgb_model(**self.meta_params))]).fit(M, y)
        return self
    def predict_proba(self, X):
        return self.meta_.predict_proba(self._meta(self.base_.predict_proba(X), X))
    def predict(self, X):
        return self.predict_proba(X).argmax(1)

def split(cols, seed=SEED):
    return train_test_split(d[cols].values, y_all, test_size=0.2, stratify=y_all, random_state=seed)

def strip(p): return {k[3:]: v for k, v in p.items()}

def add_noise(X, cols, sigma, seed):
    if sigma == 0: return X.copy()
    r = np.random.default_rng(seed); Z = X.copy()
    idx = [cols.index(c) for c in HOURLY if c in cols]
    Z[:, idx] = np.clip(Z[:, idx] + r.normal(0, sigma, (len(Z), len(idx))), 0, None)
    return Z

def metrics(y, P):
    p = P.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"acc": accuracy_score(y, p), "macro_p": pr.mean(), "macro_r": rc.mean(),
            "macro_f1": f1.mean(), "w_f1": f1_score(y, p, average="weighted"),
            "per_class": {"precision": pr.tolist(), "recall": rc.tolist(), "f1": f1.tolist(),
                          "support": sup.tolist()},
            "auc_class": [roc_auc_score((y == k).astype(int), P[:, k]) for k in range(3)],
            "auc_macro": roc_auc_score(y, P, multi_class="ovr", average="macro"),
            "cm": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}

def wilson(k, n, z=1.959964):
    ph = k / n; den = 1 + z * z / n; c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]

def boot_auc(y, P, B=1000, seed=SEED):
    r = np.random.default_rng(seed); out = []
    for _ in range(B):
        i = r.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 3: continue
        out.append(roc_auc_score(y[i], P[i], multi_class="ovr", average="macro"))
    return np.percentile(out, [2.5, 97.5]).tolist()

def mcnemar(y, pa, pb):
    a, b = (pa == y), (pb == y)
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    pval = 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue
    return {"a_only_correct": n01, "b_only_correct": n10, "p": pval}

# ---------------------------------------------------------------- label audit + env
rule = np.where((d.Study_Hours_Per_Day > 8) | (d.Sleep_Hours_Per_Day < 6), 2,
                np.where(d.Study_Hours_Per_Day < 6, 0, 1))
save("env.json", {"python": platform.python_version(), "numpy": np.__version__,
                  "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                  "imbalanced-learn": imblearn.__version__, "xgboost": xgboost.__version__,
                  "scipy": scipy.__version__, "rule_match": float((rule == y_all).mean()),
                  "class_counts": np.bincount(y_all).tolist(),
                  "corr_gpa_study": float(d.GPA.corr(d.Study_Hours_Per_Day))})

# ---------------------------------------------------------------- tuning
if "tune" in PHASES:
    tuned = {}
    for name, cols in SETS.items():
        Xtr, Xte, ytr, yte = split(cols)
        t = time.time()
        g = GridSearchCV(rf_pipe(), RF_GRID, scoring="f1_macro", cv=CV, n_jobs=-1).fit(Xtr, ytr)
        x = RandomizedSearchCV(xgb_pipe(), XGB_SPACE, n_iter=40, scoring="f1_macro", cv=CV,
                               random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
        rfp = strip(g.best_params_)
        P = Stacking(rfp, {}, True).oof(Xtr, ytr)
        sc = StandardScaler().fit(Xtr); M = np.hstack([P, sc.transform(Xtr)])
        mp = Pipeline(resamplers() + [("m", xgb_model())])
        m = RandomizedSearchCV(mp, XGB_SPACE, n_iter=40, scoring="f1_macro", cv=CV,
                               random_state=SEED, n_jobs=-1).fit(M, ytr)
        tuned[name] = {"rf": rfp, "rf_cv_f1": g.best_score_,
                       "rf_cv_acc_at_best": None,
                       "xgb": strip(x.best_params_), "xgb_cv_f1": x.best_score_,
                       "meta": strip(m.best_params_), "meta_cv_f1": m.best_score_,
                       "n_rf_ties_at_best": int(np.sum(g.cv_results_["rank_test_score"] == 1)),
                       "seconds": time.time() - t}
        print(name, tuned[name], flush=True)
        save("tuned.json", tuned)

def build(name, kind, tuned):
    t = tuned[name]
    if kind == "RF": return rf_pipe(**t["rf"])
    if kind == "XGB": return xgb_pipe(**t["xgb"])
    if kind == "Stack": return Stacking(t["rf"], t["meta"], True)
    if kind == "Stack-P": return Stacking(t["rf"], t["meta"], False)

KINDS = ["RF", "XGB", "Stack", "Stack-P"]

# ---------------------------------------------------------------- main hold-out
if "main" in PHASES:
    tuned = load("tuned.json"); res = {}
    for name, cols in SETS.items():
        Xtr, Xte, ytr, yte = split(cols); res[name] = {}; preds = {}
        print(name, "train dist", np.bincount(ytr).tolist(), flush=True)
        for k in KINDS:
            mdl = build(name, k, tuned).fit(Xtr, ytr)
            P = mdl.predict_proba(Xte); preds[k] = P
            r = metrics(yte, P); r["acc_ci"] = wilson(int(round(r["acc"] * len(yte))), len(yte))
            r["auc_ci"] = boot_auc(yte, P)
            r["train_acc"] = accuracy_score(ytr, mdl.predict(Xtr))
            fpr = {}
            for c in range(3):
                f, tp, _ = roc_curve((yte == c).astype(int), P[:, c]); fpr[c] = [f.tolist(), tp.tolist()]
            r["roc"] = fpr; res[name][k] = r
            print(name, k, round(r["acc"], 4), round(r["macro_f1"], 4), round(r["auc_macro"], 4), flush=True)
        res[name]["mcnemar"] = {f"Stack_vs_{k}": mcnemar(yte, preds["Stack"].argmax(1), preds[k].argmax(1))
                                for k in ["RF", "XGB", "Stack-P"]}
        np.save(os.path.join(OUT, f"preds_{name}.npy"), np.stack([preds[k] for k in KINDS]))
    res["fallback_count"] = FALLBACK["count"]; save("main.json", res)

# ---------------------------------------------------------------- repeated splits
if "repeat" in PHASES:
    tuned = load("tuned.json"); rep = {}
    for name, cols in SETS.items():
        rep[name] = {k: [] for k in KINDS}
        for s in range(10):
            Xtr, Xte, ytr, yte = split(cols, seed=s)
            for k in KINDS:
                P = build(name, k, tuned).fit(Xtr, ytr).predict_proba(Xte)
                m = metrics(yte, P)
                rep[name][k].append([m["acc"], m["macro_f1"], m["auc_macro"]])
        rep[name] = {k: {"mean": np.mean(v, 0).tolist(), "sd": np.std(v, 0, ddof=1).tolist(), "all": v}
                     for k, v in rep[name].items()}
        print(name, {k: np.round(v["mean"], 4).tolist() for k, v in rep[name].items()}, flush=True)
    rep["fallback_count"] = FALLBACK["count"]; save("repeat.json", rep)

# ---------------------------------------------------------------- robustness (full set)
if "robust" in PHASES:
    tuned = load("tuned.json"); cols = ALL
    Xtr, Xte, ytr, yte = split(cols); rob = []
    for s_tr in [0.0, 0.2, 0.5]:
        Xtr_n = add_noise(Xtr, cols, s_tr, SEED)
        models = {k: build("full", k, tuned).fit(Xtr_n, ytr) for k in ["RF", "XGB", "Stack"]}
        for s_te in [0.0, 0.1, 0.2, 0.3, 0.5]:
            for k, mdl in models.items():
                acc, f1 = [], []
                for rep_ in range(30 if s_te > 0 else 1):
                    p = mdl.predict(add_noise(Xte, cols, s_te, 1000 + rep_))
                    acc.append(accuracy_score(yte, p)); f1.append(f1_score(yte, p, average="macro"))
                rob.append({"sigma_train": s_tr, "sigma_test": s_te, "model": k,
                            "acc_mean": np.mean(acc), "acc_sd": np.std(acc, ddof=1) if len(acc) > 1 else 0.0,
                            "f1_mean": np.mean(f1), "f1_sd": np.std(f1, ddof=1) if len(f1) > 1 else 0.0})
                print(rob[-1], flush=True)
    # analytic: share of test points within sigma of a rule threshold
    st, sl = Xte[:, 0], Xte[:, 2]
    near = {str(s): float(np.mean((np.abs(st - 8.05) < s) | (np.abs(st - 5.95) < s) | (np.abs(sl - 5.95) < s)))
            for s in [0.1, 0.2, 0.3, 0.5]}
    save("robust.json", {"rows": rob, "share_near_threshold": near})

# ---------------------------------------------------------------- importance
if "importance" in PHASES:
    tuned = load("tuned.json"); imp = {}
    for name, cols in SETS.items():
        Xtr, Xte, ytr, yte = split(cols)
        rf = build(name, "RF", tuned).fit(Xtr, ytr); xg = build(name, "XGB", tuned).fit(Xtr, ytr)
        st = build(name, "Stack", tuned).fit(Xtr, ytr)
        gain = xg.named_steps["m"].get_booster().get_score(importance_type="gain")
        gain = np.array([gain.get(f"f{i}", 0.0) for i in range(len(cols))])
        perm = permutation_importance(st, Xte, yte, scoring="f1_macro", n_repeats=30,
                                      random_state=SEED)
        imp[name] = {"features": cols,
                     "rf_mdi": (100 * rf.named_steps["m"].feature_importances_).tolist(),
                     "xgb_gain": (100 * gain / gain.sum()).tolist(),
                     "stack_perm_mean": perm.importances_mean.tolist(),
                     "stack_perm_sd": perm.importances_std.tolist()}
        print(name, imp[name], flush=True)
    save("importance.json", imp)
