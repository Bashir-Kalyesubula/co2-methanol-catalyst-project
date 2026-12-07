"""
End-to-end, deterministic pipeline.   Run:  python -m src.pipeline

raw CSVs -> clean/QC/cost -> features -> group split -> baselines vs models
-> CV + test + stress tests -> importance -> screening -> figures + tables
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config as C
from src import business, data_prep, features, screening, train_evaluate as te, visualizations as viz


def run(make_figures: bool = True, verbose: bool = True) -> dict:
    np.random.seed(C.RANDOM_SEED)

    # 1. Data ---------------------------------------------------------------
    df, cost_diag = data_prep.build_dataset()
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.DATA_PROCESSED / "runs_clean.csv", index=False)

    # 2. Features -----------------------------------------------------------
    X = features.engineer_features(df)
    y = df[C.TARGET]
    groups = df[C.GROUP_COL]

    # 3. Leak-free split ------------------------------------------------------
    train_df, test_df = data_prep.group_split(df)
    X_tr, X_te = X.loc[train_df.index], X.loc[test_df.index]
    y_tr, y_te = y.loc[train_df.index], y.loc[test_df.index]

    # 4. Models: CV on train catalysts, then test -------------------------------
    models = te.get_models()
    tuning = pd.DataFrame()
    if C.TUNE_MODELS:                          # optimized models (train catalysts only)
        tuned, tuning = te.tune_models(X_tr, y_tr, groups.loc[train_df.index])
        models.update(tuned)
    cv = te.cross_validate(models, X_tr, y_tr, groups.loc[train_df.index])
    fitted, test_tbl, preds = te.fit_and_test(models, X_tr, y_tr, X_te, y_te)
    best = te.best_ml_model(cv)

    # 5. Stress tests ---------------------------------------------------------
    stress_models = {k: models[k] for k in ["Naive: mean per temperature", "Ridge", best]}
    logo = te.leave_one_generation_out(stress_models, X, y, df[C.STRESS_GROUP_COL])
    sub = te.subgroup_errors(test_df, y_te, preds)
    hits = te.topk_hit_rate(test_df, y_te, preds)
    signif = te.significance_vs_baseline(test_df, y_te, preds, best)
    conf_tbl, cms = te.screening_confusion(y_tr, y_te, preds,
                                           ["Naive: mean per temperature", best])

    # 6. Drivers --------------------------------------------------------------
    imp = te.importance(fitted[best], X_te, y_te)

    # 7. Screening with out-of-fold predictions -------------------------------
    oof = screening.out_of_fold_predictions(models[best], X, y, groups)
    screen = screening.screening_table(df, oof)
    short = screening.shortlist(screen)

    # 8. Business translation ---------------------------------------------------
    final_model = fitted[best]
    effects = business.descriptor_effects(final_model, df, list(X.columns),
                                          cost_diag["implied_price_per_wt_pct"])
    ridge_coef = business.ridge_coefficients(fitted["Ridge"], list(X.columns))

    results = {"cv_metrics": cv, "test_metrics": test_tbl, "logo_stress": logo,
               "subgroup_errors": sub, "topk_hit_rate": hits, "feature_importance": imp,
               "screening_275C": screen, "shortlist": short,
               "data_audit": data_prep.audit_summary(df), "tuning": tuning,
               "significance": signif, "screening_confusion": conf_tbl,
               "descriptor_effects": effects, "ridge_coefficients": ridge_coef}
    te.save_artifacts(fitted, best, list(X.columns), results)
    test_df.assign(**{f"pred::{k}": preds[k] for k in preds}).to_csv(
        C.TABLE_DIR / "test_predictions.csv", index=False)

    summary = {
        "target": C.TARGET, "best_model": best, "n_rows": len(df),
        "n_catalysts": int(groups.nunique()), "n_features": X.shape[1],
        "dropped_zero_variance": X.attrs.get("dropped_zero_variance", []),
        "n_train_catalysts": int(train_df[C.GROUP_COL].nunique()),
        "n_test_catalysts": int(test_df[C.GROUP_COL].nunique()),
        "tos_temperature_corr": float(df["Time on Stream (h)"].corr(df[C.TEMP_COL])),
        "cost_model": cost_diag,
    }
    (C.TABLE_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    if make_figures:
        viz.plot_conversion_vs_methanol(df)
        viz.plot_rate_vs_temperature(df)
        viz.plot_data_quality(df)
        viz.plot_model_lift(cv, test_tbl)
        viz.plot_parity(test_df, y_te, preds, best)
        viz.plot_stress_logo(logo, best)
        viz.plot_importance(imp)
        viz.plot_cost_tradeoff(screen)
        viz.plot_subgroup(sub, best)
        viz.plot_screening_confusion(cms, conf_tbl)
        viz.plot_descriptor_effects(effects)

    if verbose:
        pd.set_option("display.width", 160, "display.max_columns", 20)
        print(json.dumps(summary, indent=2, default=str))
        print(cv.round(4).to_string(index=False))
        print(test_tbl.round(4).to_string(index=False))
        print(logo.pivot(index="held_out_generation", columns="model", values="RMSE").round(4))
        print(hits.to_string(index=False))
        print(imp.head(12).round(5).to_string(index=False))
        print(short.round(4).to_string(index=False))
        print(tuning.to_string(index=False))
        print(signif.T.to_string(header=False))
        print(conf_tbl.round(3).to_string(index=False))
        print(effects.round(4).to_string(index=False))
        print(ridge_coef.round(5).to_string(index=False))
    return {**results, "summary": summary, "df": df, "X": X, "fitted": fitted,
            "preds": preds, "test_df": test_df, "y_te": y_te}


if __name__ == "__main__":
    run()
