"""
presentation-ready figures saved to reports/figures/.
Each function returns the matplotlib Figure and saves a PNG.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C

plt.rcParams.update({
    "font.size": C.FONT_SIZE, "axes.titlesize": C.FONT_SIZE + 3, "axes.titleweight": "bold",
    "axes.labelsize": C.FONT_SIZE + 1, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.grid": True, "grid.color": "#E6E6E6",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "text.color": C.PALETTE["text"], "axes.labelcolor": C.PALETTE["text"],
})

MODEL_COLORS = {
    "Naive: global mean": C.PALETTE["baseline"],
    "Naive: mean per temperature": C.PALETTE["baseline2"],
    "Ridge": C.PALETTE["ridge"], "Random Forest": C.PALETTE["rf"],
    "Gradient Boosting (HGB)": C.PALETTE["hgb"], "XGBoost": C.PALETTE["xgb"],
    "LightGBM": C.PALETTE["lgbm"],
    "Random Forest (tuned)": "#B5501F", "Gradient Boosting (tuned)": "#007A62",
}
RATE_LABEL = "MeOH rate [mol/(h·g metal)]"


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / f"{name}.png", dpi=C.FIG_DPI, bbox_inches="tight")
    return fig


# 0 ---------------------------------------------------------------------------
def plot_conversion_vs_methanol(df, temperature=275.0,
                                examples=(1000002013, 1000001625)):
    """Problem framing: CO2 conversion is a poor proxy for methanol output."""
    from src.screening import dominant_family
    d = df[df[C.TEMP_COL] == temperature].copy()
    d["family"] = d.apply(dominant_family, axis=1)
    fams = ["Cu-rich", "In-rich", "Co-rich", "Zn-rich", "Ce-rich", "Fe-rich"]
    cols = [C.PALETTE["ridge"], C.PALETTE["rf"], C.PALETTE["hgb"], C.PALETTE["xgb"],
            C.PALETTE["lgbm"], "#6A4CE2"]
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for fam, col in zip(fams, cols):
        s = d[d["family"] == fam]
        if len(s):
            ax.scatter(s["CO2 Conversion (%)"], s[C.TARGET], s=60, color=col, alpha=.85,
                       edgecolor="white", linewidth=.7, label=f"{fam} ({len(s)})")
    for bc, dx, dy in zip(examples, (-5.2, -6.2), (0.03, -0.004)):
        r = d[d[C.ID_COL] == bc].iloc[0]
        x, y = r["CO2 Conversion (%)"], r[C.TARGET]
        ax.scatter([x], [y], s=260, facecolor="none", edgecolor=C.PALETTE["text"], linewidth=2)
        ax.annotate(f"{bc}\nconv {x:.1f}% · MeOH sel {r['MeOH Selectivity (%)']:.1f}%\n"
                    f"rate {y:.4f}", xy=(x, y), xytext=(x + dx, y + dy), fontsize=11,
                    arrowprops=dict(arrowstyle="-", color="#666", lw=1.2))
    rho = d["CO2 Conversion (%)"].corr(d[C.TARGET], method="spearman")
    ax.set(xlabel="CO2 conversion (%)", ylabel=RATE_LABEL)
    band = d[d["CO2 Conversion (%)"].between(6, 9)][C.TARGET]
    ax.axvspan(6, 9, color="#E8EEF6", zorder=0)
    ax.text(7.5, -0.012, f"6–9% conversion: rate {band.min():.3f}–{band.max():.3f}",
            ha="center", fontsize=11, color=C.PALETTE["muted"])
    ax.set_ylim(bottom=-0.018)
    ax.set_title(f"Same conversion, very different methanol ({temperature:.0f} °C, "
                 f"{len(d)} catalysts, ρ = {rho:.2f})", pad=12)
    ax.legend(title="Dominant metal (n)", loc="upper left", fontsize=11, title_fontsize=11)
    return _save(fig, "00_conversion_vs_methanol")


# 1 ---------------------------------------------------------------------------
def plot_rate_vs_temperature(df):
    """EDA: methanol rate rises with T, but catalyst family matters more."""
    from src.screening import dominant_family
    d = df.assign(family=df.apply(dominant_family, axis=1))
    fams = d["family"].value_counts().index[:4]
    colors = [C.PALETTE["ridge"], C.PALETTE["rf"], C.PALETTE["hgb"], C.PALETTE["xgb"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    for fam, col in zip(fams, colors):
        g = d[d["family"] == fam].groupby(C.TEMP_COL)[C.TARGET]
        med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
        ax.plot(med.index, med.values, "-o", color=col, lw=2, ms=8,
                label=f"{fam} (n={d[d.family == fam][C.ID_COL].nunique()})")
        ax.fill_between(med.index, q1.values, q3.values, color=col, alpha=.07, lw=0)
    ax.set(xlabel="Set temperature (°C)", ylabel=RATE_LABEL, xticks=[225, 250, 275, 300],
           title="Methanol rate vs temperature by catalyst family")
    ax.legend(title="Median ± IQR", loc="upper left")
    return _save(fig, "01_rate_vs_temperature")


# 2 ---------------------------------------------------------------------------
def plot_data_quality(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, lo, hi, lab in [
        (axes[0], "selectivity_sum", C.SELECTIVITY_SUM_MIN, None, "Selectivity sum (%)"),
        (axes[1], "carbon_balance_pct", C.CARBON_BALANCE_MIN, C.CARBON_BALANCE_MAX,
         "Carbon balance (%) [outlet C / inlet CO2]")]:
        for t, c in C.TEMP_COLORS.items():
            s = df[df[C.TEMP_COL] == t]
            ax.scatter(s["CO2 Conversion (%)"], s[col], s=22, color=c, label=f"{int(t)} °C",
                       edgecolor="white", linewidth=.5)
        for v in (lo, hi):
            if v is not None:
                ax.axhline(v, color=C.PALETTE["highlight"], ls="--", lw=1.5)
        ax.set(xlabel="CO2 conversion (%)", ylabel=lab)
    axes[0].set_title("Incomplete product slates sit at low conversion")
    axes[1].set_title("Carbon closure: QC band")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, "02_data_quality")


# 3 ---------------------------------------------------------------------------
def plot_model_lift(cv_table, test_table):
    t = cv_table.merge(test_table, on="model")
    t = t.sort_values("CV RMSE mean", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(t))
    ax.barh(y + .2, t["CV RMSE mean"], height=.38, xerr=t["CV RMSE std"],
            color=[MODEL_COLORS.get(m, "#444") for m in t["model"]], alpha=.55,
            label="5-fold GroupKFold CV (±1 sd)", error_kw=dict(lw=1, capsize=3))
    ax.barh(y - .2, t["Test RMSE"], height=.38,
            color=[MODEL_COLORS.get(m, "#444") for m in t["model"]], label="Held-out catalysts")
    for yi, v in zip(y, t["Test RMSE"]):
        ax.text(v + 0.0006, yi - .2, f"{v:.4f}", va="center", fontsize=11)
    ax.set_yticks(y, t["model"])
    ax.set(xlabel=f"RMSE, {RATE_LABEL}  (lower is better)")
    ax.set_title("Model lift over naive baselines", pad=34)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    return _save(fig, "03_model_lift")


# 4 ---------------------------------------------------------------------------
def plot_parity(test_df, y_te, preds, best_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True)
    lim = [0, max(y_te.max(), preds.max().max()) * 1.05]
    for ax, name in zip(axes, ["Naive: mean per temperature", best_name]):
        for t, c in C.TEMP_COLORS.items():
            m = test_df[C.TEMP_COL] == t
            ax.scatter(y_te[m], preds.loc[m, name], s=40, color=c, edgecolor="white",
                       linewidth=.6, label=f"{int(t)} °C")
        ax.plot(lim, lim, color="#666", lw=1.2, ls="--")
        r2 = 1 - ((y_te - preds[name]) ** 2).sum() / ((y_te - y_te.mean()) ** 2).sum()
        ax.set(title=f"{name}\nR² = {r2:.2f}", xlabel=f"Measured {RATE_LABEL}", xlim=lim, ylim=lim)
    axes[0].set_ylabel("Predicted")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, "04_parity_baseline_vs_best")


# 5 ---------------------------------------------------------------------------
def plot_stress_logo(logo, best_name):
    keep = ["Naive: mean per temperature", "Ridge", best_name]
    keep = list(dict.fromkeys(keep))
    d = logo[logo["model"].isin(keep)].pivot(index="held_out_generation", columns="model",
                                              values="RMSE")[keep]
    fig, ax = plt.subplots(figsize=(10, 5))
    x, w = np.arange(len(d)), 0.8 / len(keep)
    for i, m in enumerate(keep):
        ax.bar(x + (i - (len(keep) - 1) / 2) * w, d[m], width=w * .92,
               color=MODEL_COLORS.get(m, "#444"), label=m)
    ax.set_xticks(x, [f"Gen {g}" for g in d.index])
    ax.set(ylabel=f"RMSE, {RATE_LABEL}")
    ax.set_title("Stress test: predict an entire unseen generation", pad=30)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3)
    return _save(fig, "05_stress_leave_one_generation_out")


# 6 ---------------------------------------------------------------------------
def plot_importance(imp, top=12, name="06_feature_importance", title=None):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(d["feature"], d["importance"], xerr=d["std"], color=C.PALETTE["ridge"],
            error_kw=dict(lw=1, capsize=2))
    ax.set(xlabel="Increase in test RMSE when feature is shuffled",
           title=title or "What drives methanol productivity?")
    return _save(fig, name)


# 7 ---------------------------------------------------------------------------
def plot_cost_tradeoff(screen):
    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(screen["cost_filled"], screen[C.TARGET], c=screen["MeOH Selectivity (%)"],
                    cmap="Blues", vmin=0, vmax=80, s=70, edgecolor="#333", linewidth=.5)
    imp = screen[screen["cost_imputed"]]
    ax.scatter(imp["cost_filled"], imp[C.TARGET], s=150, facecolor="none",
               edgecolor=C.PALETTE["rf"], linewidth=1.6, label="cost imputed (2_NoCost)")
    p = screen[screen["pareto"]].sort_values("cost_filled")
    ax.plot(p["cost_filled"], p[C.TARGET], "-", color=C.PALETTE["highlight"], lw=2,
            label=f"Pareto front (selectivity ≥ {C.MIN_MEOH_SELECTIVITY:.0f}%)")
    ax.axvline(C.MAX_COST_PER_KG, color="#666", ls=":", lw=1.5)
    ax.text(C.MAX_COST_PER_KG * 1.05, 1.01, f"cost cap ${C.MAX_COST_PER_KG:.0f}/kg",
            color="#666", fontsize=11, va="bottom", transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set(xlabel="Catalyst cost [$/kg]  (log scale)", ylabel=RATE_LABEL)
    ax.set_title(f"Cost vs methanol productivity at {C.SCREEN_TEMPERATURE:.0f} °C", pad=22)
    cb = fig.colorbar(sc, ax=ax, pad=.01)
    cb.set_label("MeOH selectivity (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
    return _save(fig, "07_cost_vs_performance")


def plot_subgroup(sub, best_name):
    d = sub[(sub["slice"] == C.TEMP_COL) & sub["model"].isin(
        ["Naive: mean per temperature", best_name])]
    d = d.pivot(index="level", columns="model", values="MAE")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(d))
    for i, m in enumerate(["Naive: mean per temperature", best_name]):
        ax.bar(x + (i - .5) * .4, d[m], width=.37, color=MODEL_COLORS.get(m), label=m)
    ax.set_xticks(x, [f"{float(l):.0f} °C" for l in d.index])
    ax.set(ylabel="MAE on held-out catalysts", title="Error by temperature")
    ax.legend(loc="upper left")
    return _save(fig, "08_error_by_temperature")


# 9 ---------------------------------------------------------------------------
def plot_screening_confusion(cms: dict, table: pd.DataFrame):
    """Side-by-side confusion matrices: 'top performer' yes/no on held-out runs."""
    names = list(cms)
    fig, axes = plt.subplots(1, len(names), figsize=(5.6 * len(names), 5))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        cm = cms[name]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum())
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=22, fontweight="bold",
                    color="white" if v > cm.sum() * .5 else C.PALETTE["text"])
        r = table.set_index("model").loc[name]
        ax.set_xticks([0, 1], ["predicted\nnot top", "predicted\ntop 20%"])
        ax.set_yticks([0, 1], ["actual\nnot top", "actual\ntop 20%"])
        ax.grid(False)
        ax.set_title(f"{name}\nprecision {r['precision']:.0%} · recall {r['recall']:.0%}")
    fig.tight_layout()
    return _save(fig, "09_screening_confusion_matrix")


# 10 --------------------------------------------------------------------------
def plot_descriptor_effects(eff: pd.DataFrame):
    """Two business views of each lever: reactor throughput and value per dollar."""
    d = eff.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    series = [("Δ rate per g catalyst %", "MeOH per kg catalyst (throughput)", C.PALETTE["ridge"], .2),
              ("Δ MeOH per $ %", "MeOH per $ of catalyst", C.PALETTE["rf"], -.2)]
    for col, lab, colr, off in series:
        ax.barh(y + off, d[col], height=.38, color=colr, label=lab)
        for yi, v in zip(y, d[col]):
            ax.text(v + (1.5 if v >= 0 else -1.5), yi + off, f"{v:+.0f}%", va="center",
                    ha="left" if v >= 0 else "right", fontsize=11)
    ax.axvline(0, color="#666", lw=1)
    ax.set_yticks(y, d["scenario"])
    lo = min(d[c].min() for c, *_ in series); hi = max(d[c].max() for c, *_ in series)
    ax.set_xlim(lo - 18, hi + 18)
    ax.set(xlabel="Change vs current recipe (%), mean over Cu-rich ZrO₂ catalysts")
    ax.set_title("What each lever is worth (optimized model, what-if)", pad=34)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    return _save(fig, "10_descriptor_effects")
