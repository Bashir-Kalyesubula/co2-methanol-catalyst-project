"""
Cost-vs-performance screening of REAL catalysts.

Productivity per dollar:
    rate_per_gcat  [mol MeOH / (h * g catalyst)] = rate_per_gMetal * TotalMetal[wt%] / 100
    cost_per_gcat  [$ / g catalyst]               = cost_filled [$/kg] / 1000
    mol_per_h_per_$                               = rate_per_gcat / cost_per_gcat
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from src import config as C


def out_of_fold_predictions(model, X, y, groups, n_folds=C.N_CV_FOLDS) -> np.ndarray:
    """Every catalyst predicted by a model that never saw ANY of its runs."""
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=n_folds).split(X, y, groups):
        oof[va] = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[va])
    return oof


def dominant_family(row) -> str:
    loads = {m: row[f"{m} Loading [wt%]"] for m in C.METALS if m != "K"}
    return max(loads, key=loads.get) + "-rich"


def pareto_front(cost: pd.Series, perf: pd.Series) -> pd.Series:
    """True for catalysts (among those passed in) not beaten on BOTH lower cost and higher performance."""
    order = np.argsort(cost.to_numpy())
    best, flags = -np.inf, np.zeros(len(cost), dtype=bool)
    for i in order:
        if perf.iloc[i] > best:
            flags[i], best = True, perf.iloc[i]
    return pd.Series(flags, index=cost.index)


def screening_table(df: pd.DataFrame, oof_pred: np.ndarray,
                    temperature: float = C.SCREEN_TEMPERATURE) -> pd.DataFrame:
    d = df.assign(pred_rate=oof_pred)
    d = d[d[C.TEMP_COL] == temperature].copy()
    d["family"] = d.apply(dominant_family, axis=1)
    frac = d["Total Metal Loading [wt%]"] / 100
    d["meas_rate_per_gcat"] = d[C.TARGET] * frac
    d["pred_rate_per_gcat"] = d["pred_rate"] * frac
    d["mol_per_h_per_dollar"] = d["meas_rate_per_gcat"] / (d["cost_filled"] / 1000)
    sel_ok = d["MeOH Selectivity (%)"] >= C.MIN_MEOH_SELECTIVITY
    d["pareto"] = False
    d.loc[sel_ok, "pareto"] = pareto_front(d.loc[sel_ok, "cost_filled"], d.loc[sel_ok, C.TARGET])
    d["passes_screen"] = ((d["MeOH Selectivity (%)"] >= C.MIN_MEOH_SELECTIVITY)
                          & (d["cost_filled"] <= C.MAX_COST_PER_KG))
    keep = [C.ID_COL, C.GEN_COL, "Support", "family", "Total Metal Loading [wt%]",
            *[f"{m} Loading [wt%]" for m in C.METALS], "cost_filled", "cost_imputed",
            "MeOH Selectivity (%)", "CO2 Conversion (%)", C.TARGET, "pred_rate",
            "meas_rate_per_gcat", "mol_per_h_per_dollar", "pareto", "passes_screen"]
    return d[keep].sort_values("mol_per_h_per_dollar", ascending=False).reset_index(drop=True)


def shortlist(screen: pd.DataFrame, n: int = C.TOP_N_CANDIDATES) -> pd.DataFrame:
    return screen[screen["passes_screen"]].head(n)
