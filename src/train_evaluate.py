"""
Naive baselines vs ML models with leak-free (group-aware) validation.

  * Two naive baselines: global mean, and per-temperature mean (a tough,
    physically sensible baseline: "rate depends on T only").
  * Models: Ridge, Random Forest, HistGradientBoosting (+ XGBoost / LightGBM
    automatically if installed).
  * GroupKFold CV on training catalysts -> held-out test catalysts.
  * Stress tests: leave-one-generation-out, error by temperature / support /
    QC status, and a top-k screening hit-rate.
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from scipy.stats import wilcoxon
from sklearn.metrics import (confusion_matrix, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C

warnings.filterwarnings("ignore", category=UserWarning)


# --------------------------------------------------------------------------
# Baseline that knows only the set temperature
# --------------------------------------------------------------------------
class TemperatureMeanBaseline(BaseEstimator, RegressorMixin):
    """Predict the training mean of the target at the same set temperature."""

    def __init__(self, temp_col: str = "temperature_C"):
        self.temp_col = temp_col

    def fit(self, X, y):
        s = pd.Series(np.asarray(y), index=X.index)
        self.means_ = s.groupby(X[self.temp_col]).mean().to_dict()
        self.global_ = float(s.mean())
        return self

    def predict(self, X):
        return X[self.temp_col].map(self.means_).fillna(self.global_).to_numpy()


def get_models() -> dict:
    models = {
        "Naive: global mean": DummyRegressor(strategy="mean"),
        "Naive: mean per temperature": TemperatureMeanBaseline(),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=C.RIDGE_ALPHA)),
        "Random Forest": RandomForestRegressor(**C.RF_PARAMS),
        "Gradient Boosting (HGB)": HistGradientBoostingRegressor(**C.HGB_PARAMS),
    }
    try:  # optional extras: used automatically if installed
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(**C.XGB_PARAMS)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = LGBMRegressor(**C.LGBM_PARAMS)
    except ImportError:
        pass
    return models


def tune_models(X_tr, y_tr, groups_tr):
    """Optimized models: random search over hyper-parameters, scored by GroupKFold
    RMSE on the TRAINING catalysts only (the test catalysts are never touched).
    Returns ({name: tuned estimator}, table of best params and CV RMSE)."""
    spaces = {"Random Forest (tuned)": (RandomForestRegressor(n_jobs=-1, random_state=C.RANDOM_SEED),
                                        C.RF_SEARCH_SPACE),
              "Gradient Boosting (tuned)": (HistGradientBoostingRegressor(random_state=C.RANDOM_SEED),
                                            C.HGB_SEARCH_SPACE)}
    tuned, rows = {}, []
    for name, (est, space) in spaces.items():
        search = RandomizedSearchCV(est, space, n_iter=C.N_TUNING_ITER,
                                    scoring="neg_root_mean_squared_error",
                                    cv=GroupKFold(n_splits=C.N_CV_FOLDS),
                                    random_state=C.RANDOM_SEED, n_jobs=1)
        search.fit(X_tr, y_tr, groups=groups_tr)
        tuned[name] = clone(search.best_estimator_)
        rows.append({"model": name, "best CV RMSE": -search.best_score_,
                     "best params": json.dumps(search.best_params_)})
    return tuned, pd.DataFrame(rows)


def metrics(y_true, y_pred) -> dict:
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred))}


# --------------------------------------------------------------------------
# Cross-validation & test
# --------------------------------------------------------------------------
def cross_validate(models, X, y, groups, n_folds=C.N_CV_FOLDS) -> pd.DataFrame:
    gkf = GroupKFold(n_splits=n_folds)
    rows = []
    for name, model in models.items():
        fold_scores = []
        for tr, va in gkf.split(X, y, groups):
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            fold_scores.append(metrics(y.iloc[va], m.predict(X.iloc[va])))
        fs = pd.DataFrame(fold_scores)
        rows.append({"model": name, **{f"CV {k} mean": fs[k].mean() for k in fs},
                     **{f"CV {k} std": fs[k].std() for k in fs}})
    return pd.DataFrame(rows)


def fit_and_test(models, X_tr, y_tr, X_te, y_te):
    fitted, rows, preds = {}, [], {}
    for name, model in models.items():
        m = clone(model).fit(X_tr, y_tr)
        p = m.predict(X_te)
        fitted[name], preds[name] = m, p
        rows.append({"model": name, **{f"Test {k}": v for k, v in metrics(y_te, p).items()}})
    return fitted, pd.DataFrame(rows), pd.DataFrame(preds, index=X_te.index)


def best_ml_model(cv_table: pd.DataFrame) -> str:
    ml = cv_table[~cv_table["model"].str.startswith("Naive")]
    return ml.sort_values("CV RMSE mean").iloc[0]["model"]


# --------------------------------------------------------------------------
# Stress tests
# --------------------------------------------------------------------------
def leave_one_generation_out(models, X, y, gens) -> pd.DataFrame:
    """Train on all other generations, predict the unseen generation."""
    rows = []
    for tr, te in LeaveOneGroupOut().split(X, y, gens):
        g = gens.iloc[te].iloc[0]
        for name, model in models.items():
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            rows.append({"held_out_generation": g, "model": name, "n_rows": len(te),
                         **metrics(y.iloc[te], m.predict(X.iloc[te]))})
    return pd.DataFrame(rows)


def subgroup_errors(test_df, y_te, preds: pd.DataFrame) -> pd.DataFrame:
    """MAE per sub-group for each model on the held-out catalysts."""
    out = []
    for col in [C.TEMP_COL, "Support", "qc_pass", C.GEN_COL]:
        for level, idx in test_df.groupby(col).groups.items():
            for name in preds.columns:
                out.append({"slice": col, "level": str(level), "model": name,
                            "n": len(idx),
                            "MAE": mean_absolute_error(y_te.loc[idx], preds.loc[idx, name])})
    return pd.DataFrame(out)


def topk_hit_rate(test_df, y_te, preds, k_frac=0.2) -> pd.DataFrame:
    """Screening view: of the truly top-20% runs, how many does each model rank
    in its own top-20%?  (Answers 'would this model pick the right catalysts?')"""
    k = max(1, int(round(k_frac * len(y_te))))
    true_top = set(y_te.sort_values(ascending=False).index[:k])
    rows = []
    for name in preds.columns:
        pred_top = set(preds[name].sort_values(ascending=False).index[:k])
        rows.append({"model": name, "k": k, "hit_rate": len(true_top & pred_top) / k})
    return pd.DataFrame(rows)


def significance_vs_baseline(test_df, y_te, preds, model_name,
                             base_name="Naive: mean per temperature") -> pd.DataFrame:
    """Is the model's improvement real or luck?
    Runs of one catalyst are not independent, so each CATALYST is one paired
    observation (its mean absolute error under each method).
      * Wilcoxon signed-rank test (one-sided: model error < baseline error)
      * 95% bootstrap CI of the RMSE reduction, resampling catalysts"""
    g = test_df[C.GROUP_COL]
    err = pd.DataFrame({"model": (y_te - preds[model_name]).abs(),
                        "base": (y_te - preds[base_name]).abs(), "g": g})
    per_cat = err.groupby("g")[["model", "base"]].mean()
    stat, p = wilcoxon(per_cat["model"], per_cat["base"], alternative="less")

    rng = np.random.default_rng(C.RANDOM_SEED)
    cats = per_cat.index.to_numpy()
    sq = pd.DataFrame({"m": (y_te - preds[model_name]) ** 2,
                       "b": (y_te - preds[base_name]) ** 2, "g": g})
    by_cat = sq.groupby("g").agg(m=("m", "sum"), b=("b", "sum"), n=("m", "size")).loc[cats]
    reductions = []
    for _ in range(C.N_BOOTSTRAP):
        s = by_cat.iloc[rng.integers(0, len(cats), len(cats))]
        rm, rb = np.sqrt(s.m.sum() / s.n.sum()), np.sqrt(s.b.sum() / s.n.sum())
        reductions.append(1 - rm / rb)
    lo, hi = np.percentile(reductions, [2.5, 97.5])
    rm_all = np.sqrt(((y_te - preds[model_name]) ** 2).mean())
    rb_all = np.sqrt(((y_te - preds[base_name]) ** 2).mean())
    return pd.DataFrame([{
        "model": model_name, "baseline": base_name, "n_test_catalysts": len(cats),
        "model RMSE": rm_all, "baseline RMSE": rb_all, "RMSE reduction": 1 - rm_all / rb_all,
        "RMSE reduction 95% CI low": lo, "RMSE reduction 95% CI high": hi,
        "catalysts where model is better": float((per_cat["model"] < per_cat["base"]).mean()),
        "Wilcoxon statistic": float(stat), "Wilcoxon p-value (one-sided)": float(p),
        "significant at alpha": bool(p < C.ALPHA)}])


def screening_confusion(y_tr, y_te, preds, names) -> tuple[pd.DataFrame, dict]:
    """Classification view of the regression: is a run a 'top performer'
    (rate >= 80th percentile of TRAINING rates)? Returns precision/recall table
    and the confusion matrices {name: 2x2 array [[TN, FP], [FN, TP]]}."""
    thr = float(np.quantile(y_tr, C.TOP_PERFORMER_QUANTILE))
    actual = (y_te >= thr).astype(int)
    rows, cms = [], {}
    for name in names:
        pred = (preds[name] >= thr).astype(int)
        cm = confusion_matrix(actual, pred, labels=[0, 1])
        cms[name] = cm
        tn, fp, fn, tp = cm.ravel()
        prec = precision_score(actual, pred, zero_division=0)
        rows.append({"model": name, "threshold (mol/h/gMetal)": thr, "TP": tp, "FP": fp,
                     "FN": fn, "TN": tn, "precision": prec,
                     "recall": recall_score(actual, pred, zero_division=0),
                     "base rate": actual.mean(),
                     "tests per real winner": (1 / prec) if prec > 0 else np.inf})
    return pd.DataFrame(rows), cms


def importance(model, X_te, y_te) -> pd.DataFrame:
    """Permutation importance on HELD-OUT catalysts (model-agnostic, honest)."""
    r = permutation_importance(model, X_te, y_te, n_repeats=C.PERMUTATION_REPEATS,
                               random_state=C.RANDOM_SEED, scoring="neg_root_mean_squared_error")
    return (pd.DataFrame({"feature": X_te.columns, "importance": r.importances_mean,
                          "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def shap_values(model, X):
    """SHAP for tree models if the `shap` package is installed, else None."""
    try:
        import shap
    except ImportError:
        return None
    try:
        explainer = shap.TreeExplainer(model)
        return explainer.shap_values(X)
    except Exception:
        return None


def save_artifacts(fitted, best_name, feature_cols, results: dict):
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": fitted[best_name], "baseline": fitted["Naive: mean per temperature"],
                 "features": feature_cols, "target": C.TARGET, "name": best_name},
                C.MODEL_DIR / "best_model.joblib")
    for key, df in results.items():
        if isinstance(df, pd.DataFrame):
            df.to_csv(C.TABLE_DIR / f"{key}.csv", index=False)
    (C.TABLE_DIR / "best_model.json").write_text(json.dumps({"best_model": best_name}, indent=2))
