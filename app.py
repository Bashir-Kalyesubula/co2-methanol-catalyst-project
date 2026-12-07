"""
Streamlit app: CO2 -> methanol catalyst explorer Run:  streamlit run app.py
pipeline outputs in reports/). No synthetic rows are created; the "what-if"
panel edits a REAL catalyst's recipe and shows how the trained model responds,
labelled as a model prediction, next to the naive baseline.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config as C
from src import features, screening
from src.pipeline import run as run_pipeline

st.set_page_config(page_title="CO₂→MeOH Catalyst ML", layout="wide")
RATE = C.TARGET
RATE_SHORT = "MeOH rate [mol/(h·gMetal)]"


# ---------------------------------------------------------------- loading ----
def _artifacts_exist() -> bool:
    return (C.MODEL_DIR / "best_model.joblib").exists() and \
           (C.TABLE_DIR / "summary.json").exists()


@st.cache_resource(show_spinner="Loading model and tables …")
def load_all():
    if not _artifacts_exist():
        run_pipeline(make_figures=True, verbose=False)
    try:
        bundle = joblib.load(C.MODEL_DIR / "best_model.joblib")
    except Exception:            # e.g. saved with a different scikit-learn version
        run_pipeline(make_figures=True, verbose=False)
        bundle = joblib.load(C.MODEL_DIR / "best_model.joblib")
    tables = {p.stem: pd.read_csv(p) for p in C.TABLE_DIR.glob("*.csv")}
    summary = json.loads((C.TABLE_DIR / "summary.json").read_text())
    df = pd.read_csv(C.DATA_PROCESSED / "runs_clean.csv", dtype={C.GEN_COL: str})
    return bundle, tables, summary, df


bundle, T, summary, df = load_all()
model, baseline, feat_cols = bundle["model"], bundle["baseline"], bundle["features"]

# ---------------------------------------------------------------- sidebar ----
st.sidebar.title("Controls")
st.sidebar.caption(f"Target: **{summary['target']}**  \nBest model: **{summary['best_model']}**")
screen_T = st.sidebar.select_slider("Screening temperature (°C)", [225.0, 250.0, 275.0, 300.0],
                                    value=C.SCREEN_TEMPERATURE)
min_sel = st.sidebar.slider("Min MeOH selectivity (%)", 0.0, 80.0, C.MIN_MEOH_SELECTIVITY, 1.0)
max_cost = st.sidebar.slider("Max catalyst cost ($/kg)", 50.0, 7000.0, C.MAX_COST_PER_KG, 10.0)
top_n = st.sidebar.slider("Shortlist size", 3, 30, C.TOP_N_CANDIDATES)
if st.sidebar.button("🔁 Re-run full pipeline (uses src/config.py)"):
    with st.spinner("Re-training with group-aware CV … (~1–2 min)"):
        run_pipeline(make_figures=True, verbose=False)
    st.cache_resource.clear()
    st.rerun()

tabs = st.tabs(["① Data & QC", "② Baseline vs ML", "③ What-if predictor",
                "④ Drivers", "⑤ Cost vs performance"])

# ------------------------------------------------------------- tab 1: data ---
with tabs[0]:
    st.header("Real runs from the two CSVs")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Run rows", summary["n_rows"])
    c2.metric("Catalysts (barcodes)", summary["n_catalysts"])
    c3.metric("Cost imputed (2_NoCost)", summary["cost_model"]["n_catalysts_imputed"])
    c4.metric("Cost-model R² (Gens 1,3,4,5)", f"{summary['cost_model']['fit_r2']:.4f}")
    st.dataframe(T["data_audit"], hide_index=True, use_container_width=True)
    f1, f2, f3 = st.columns(3)
    gens = f1.multiselect("Generation", sorted(df[C.GEN_COL].unique()), sorted(df[C.GEN_COL].unique()))
    sups = f2.multiselect("Support", sorted(df["Support"].unique()), sorted(df["Support"].unique()))
    temps = f3.multiselect("Temperature (°C)", sorted(df[C.TEMP_COL].unique()), sorted(df[C.TEMP_COL].unique()))
    view = df[df[C.GEN_COL].isin(gens) & df["Support"].isin(sups) & df[C.TEMP_COL].isin(temps)]
    show = [C.ID_COL, C.GEN_COL, "Support", C.TEMP_COL, "Time on Stream (h)",
            *[f"{m} Loading [wt%]" for m in C.METALS], "cost_filled", "cost_imputed",
            "CO2 Conversion (%)", "MeOH Selectivity (%)", RATE,
            "selectivity_sum", "carbon_balance_pct", "qc_pass"]
    st.caption(f"{len(view)} rows shown")
    st.dataframe(view[show], hide_index=True, use_container_width=True)
    st.image(str(C.FIG_DIR / "02_data_quality.png"), caption="QC: selectivity closure and carbon balance")

# ------------------------------------------------------- tab 2: baseline/ML ---
with tabs[1]:
    st.header("Naive baseline vs ML (leak-free: whole catalysts held out)")
    perf = T["cv_metrics"].merge(T["test_metrics"], on="model")
    cols = ["model", "CV RMSE mean", "CV RMSE std", "CV R2 mean", "Test RMSE", "Test MAE", "Test R2"]
    st.dataframe(perf[cols].style.format(precision=4), hide_index=True, use_container_width=True)
    b = perf.set_index("model")
    lift = 1 - b.loc[summary["best_model"], "Test RMSE"] / b.loc["Naive: mean per temperature", "Test RMSE"]
    st.success(f"{summary['best_model']} cuts held-out RMSE by **{lift:.0%}** versus the "
               f"temperature-only baseline ({summary['n_test_catalysts']} unseen catalysts).")
    a1, a2 = st.columns(2)
    a1.image(str(C.FIG_DIR / "03_model_lift.png"))
    a2.image(str(C.FIG_DIR / "04_parity_baseline_vs_best.png"))
    st.subheader("Stress tests")
    s1, s2 = st.columns(2)
    s1.image(str(C.FIG_DIR / "05_stress_leave_one_generation_out.png"))
    s2.image(str(C.FIG_DIR / "08_error_by_temperature.png"))
    st.dataframe(T["logo_stress"].pivot(index="held_out_generation", columns="model",
                                        values="RMSE").style.format(precision=4),
                 use_container_width=True)
    st.dataframe(T["topk_hit_rate"], hide_index=True)
    if "significance" in T:
        st.subheader("Is the improvement statistically significant?")
        sig = T["significance"].iloc[0]
        st.markdown(
            f"Per-catalyst paired **Wilcoxon signed-rank** test ({int(sig['n_test_catalysts'])} held-out "
            f"catalysts): one-sided p = **{sig['Wilcoxon p-value (one-sided)']:.1e}**. RMSE reduction "
            f"**{sig['RMSE reduction']:.0%}** (95% bootstrap CI {sig['RMSE reduction 95% CI low']:.0%}–"
            f"{sig['RMSE reduction 95% CI high']:.0%}); model better on "
            f"{sig['catalysts where model is better']:.0%} of catalysts.")
    if "screening_confusion" in T:
        st.subheader("Screening view: does it find the top-20% catalysts?")
        st.image(str(C.FIG_DIR / "09_screening_confusion_matrix.png"))
        st.dataframe(T["screening_confusion"].style.format(precision=3), hide_index=True,
                     use_container_width=True)

# ---------------------------------------------------------- tab 3: what-if ---
with tabs[2]:
    st.header("What-if: start from a real catalyst, edit its recipe")
    st.caption("The starting point is a measured run. Edited recipes are MODEL "
               "PREDICTIONS (interpolation only; trust is lowest outside the "
               "training ranges shown on each slider).")
    cat_ids = df[C.ID_COL].unique()
    pick = st.selectbox("Real catalyst barcode", cat_ids,
                        format_func=lambda b: f"{b}  (Gen {df.loc[df[C.ID_COL] == b, C.GEN_COL].iloc[0]}, "
                                              f"{df.loc[df[C.ID_COL] == b, 'Support'].iloc[0]})")
    base_runs = df[df[C.ID_COL] == pick]
    T_pick = st.select_slider("Set temperature (°C)", sorted(base_runs[C.TEMP_COL].unique()),
                              value=base_runs[C.TEMP_COL].max())
    row = base_runs[base_runs[C.TEMP_COL] == T_pick].iloc[[0]].copy()
    cols = st.columns(len(C.METALS))
    for col, m in zip(cols, C.METALS):
        c = f"{m} Loading [wt%]"
        hi = float(df[c].max())
        row[c] = col.slider(f"{m} wt%", 0.0, round(hi, 2), float(row[c].iloc[0]), 0.01,
                            help=f"training range 0 – {hi:.2f}")
    row["Total Metal Loading [wt%]"] = row[[f"{m} Loading [wt%]" for m in C.METALS]].sum(axis=1)
    support = st.radio("Support", C.SUPPORTS, index=C.SUPPORTS.index(row["Support"].iloc[0]),
                       horizontal=True)
    row["Support"] = support
    Xr = features.engineer_features(row, feature_list=feat_cols)
    p_ml, p_base = float(model.predict(Xr)[0]), float(baseline.predict(Xr)[0])
    measured = float(base_runs.loc[base_runs[C.TEMP_COL] == T_pick, RATE].iloc[0])
    k1, k2, k3 = st.columns(3)
    k1.metric("Measured (original recipe)", f"{measured:.4f}")
    k2.metric("Naive baseline (T-mean)", f"{p_base:.4f}")
    k3.metric(f"ML: {summary['best_model']}", f"{p_ml:.4f}", delta=f"{p_ml - measured:+.4f} vs measured")
    from src.data_prep import _cost_design  # same price model as the pipeline
    cat = df.drop_duplicates(C.ID_COL)
    fit = cat[cat[C.GEN_COL].isin(C.COST_FIT_GENERATIONS) & cat["Cost [$/kg]"].notna()]
    from sklearn.linear_model import LinearRegression
    lr = LinearRegression().fit(_cost_design(fit), fit["Cost [$/kg]"])
    est_cost = float(lr.predict(_cost_design(row))[0])
    st.info(f"Estimated recipe cost from the refit price model: **${est_cost:,.0f}/kg** · "
            f"predicted productivity per $: "
            f"**{p_ml * row['Total Metal Loading [wt%]'].iloc[0] / 100 / (est_cost / 1000):.4f} mol/h/$**")
    if (support != "ZrO2"):
        st.warning("Non-ZrO₂ supports have only 4–8 catalysts (Gen 1). Expect large error.")

# ---------------------------------------------------------- tab 4: drivers ---
with tabs[3]:
    st.header("Feature drivers (held-out permutation importance)")
    st.image(str(C.FIG_DIR / "06_feature_importance.png"))
    if "descriptor_effects" in T:
        st.subheader("Business view: what each lever is worth")
        st.image(str(C.FIG_DIR / "10_descriptor_effects.png"))
        st.dataframe(T["descriptor_effects"].style.format(precision=3), hide_index=True,
                     use_container_width=True)
        with st.expander("Ridge coefficients (linear cross-check; features are correlated)"):
            st.dataframe(T["ridge_coefficients"].style.format(precision=5), hide_index=True)
    st.dataframe(T["feature_importance"].head(20).style.format(precision=5), hide_index=True)
    try:
        import shap  # optional
        import matplotlib.pyplot as plt
        X_all = features.engineer_features(df, feature_list=feat_cols)
        sv = shap.TreeExplainer(model).shap_values(X_all)
        fig = plt.figure()
        shap.summary_plot(sv, X_all, show=False, max_display=12)
        st.subheader("SHAP summary (all runs)")
        st.pyplot(fig)
    except Exception:
        st.caption("Install `shap` to add a SHAP beeswarm here; permutation importance "
                   "above is the model-agnostic default.")

# ------------------------------------------------------------- tab 5: cost ---
with tabs[4]:
    st.header("Cost vs methanol productivity – real catalysts")
    X_all = features.engineer_features(df, feature_list=feat_cols)
    # Out-of-fold predictions are precomputed for 275 °C; recompute for other T quickly
    if screen_T == C.SCREEN_TEMPERATURE and "screening_275C" in T:
        scr = T["screening_275C"].copy()
    else:
        oof = screening.out_of_fold_predictions(model, X_all, df[RATE], df[C.GROUP_COL])
        scr = screening.screening_table(df, oof, temperature=screen_T)
    scr["passes"] = (scr["MeOH Selectivity (%)"] >= min_sel) & (scr["cost_filled"] <= max_cost)
    scr["status"] = np.where(scr["cost_imputed"], "cost imputed (2_NoCost)",
                             np.where(scr["passes"], "passes screen", "fails screen"))
    st.scatter_chart(scr.assign(log10_cost=np.log10(scr["cost_filled"])),
                     x="log10_cost", y=RATE, color="status", size="MeOH Selectivity (%)",
                     height=480)
    st.caption("x = log10(cost $/kg). Out-of-fold ML predictions shown in the table as `pred_rate`.")
    short = scr[scr["passes"]].sort_values("mol_per_h_per_dollar", ascending=False).head(top_n)
    st.subheader(f"Shortlist: top {top_n} by measured mol MeOH/h per $ of catalyst")
    st.dataframe(short.drop(columns=["passes", "status"]).style.format(precision=4),
                 hide_index=True, use_container_width=True)
    fam = scr.groupby("family").agg(n=("family", "size"), median_cost=("cost_filled", "median"),
                                    median_rate=(RATE, "median"),
                                    median_sel=("MeOH Selectivity (%)", "median"))
    st.dataframe(fam.style.format(precision=3), use_container_width=True)
