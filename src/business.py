"""
Business justification: translate the model into "change this lever -> this
much more (or less) methanol, at this cost".

Two complementary views:
  1. descriptor_effects(): model-based what-if on REAL catalysts. Change one
     recipe/operating input (e.g. +0.5 wt% Cu), rebuild every engineered feature,
     and compare the optimized model's predictions before vs after. Changes are
     clipped to the ranges seen in training.
  2. ridge_coefficients(): the linear model's coefficients converted to
     "effect per 1 unit of the raw descriptor" (an interpretable cross-check).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src.features import engineer_features

RATE = C.TARGET

# (label, column to change, change, which catalysts it applies to)
SCENARIOS = [
    ("+0.5 wt% Cu", "Cu Loading [wt%]", 0.5, "cu_rich"),
    ("+0.5 wt% Zn", "Zn Loading [wt%]", 0.5, "cu_rich"),
    ("+0.2 wt% K", "K Loading [wt%]", 0.2, "cu_rich"),
    ("+0.5 wt% In", "In Loading [wt%]", 0.5, "cu_rich"),
    ("+0.5 wt% Ce", "Ce Loading [wt%]", 0.5, "cu_rich"),
    ("+25 °C (250 → 275 °C)", C.TEMP_COL, 25.0, "cu_rich_250"),
]


def _subset(df: pd.DataFrame, which: str) -> pd.DataFrame:
    zr = df["Support"] == "ZrO2"
    cu_rich = df["Cu Loading [wt%]"] >= 1.5
    if which == "cu_rich":
        return df[zr & cu_rich & (df[C.TEMP_COL] == C.SCREEN_TEMPERATURE)]
    if which == "cu_rich_250":
        return df[zr & cu_rich & (df[C.TEMP_COL] == 250.0)]
    raise ValueError(which)


def descriptor_effects(model, df: pd.DataFrame, feature_cols: list,
                       price_per_wt_pct: dict) -> pd.DataFrame:
    """Average change in predicted MeOH rate per scenario, three ways:
      per g METAL (the model target), per g CATALYST (reactor throughput),
      and per $ of catalyst (median mol/h/$)."""
    metal_cols = [f"{m} Loading [wt%]" for m in C.METALS]
    rows = []
    for label, col, delta, which in SCENARIOS:
        base = _subset(df, which).copy()
        new = base.copy()
        new[col] = (new[col] + delta).clip(upper=df[col].max())        # stay in range
        new["Total Metal Loading [wt%]"] = new[metal_cols].sum(axis=1)
        p0 = model.predict(engineer_features(base, feature_cols))
        p1 = model.predict(engineer_features(new, feature_cols))
        # cost change from the refit price model ($/kg per wt% of each metal)
        metal = col.split()[0]
        dcost = price_per_wt_pct.get(col, 0.0) * delta if metal in C.METALS else 0.0
        cost0 = base["cost_filled"].to_numpy()
        frac0 = base["Total Metal Loading [wt%]"].to_numpy() / 100
        frac1 = new["Total Metal Loading [wt%]"].to_numpy() / 100
        per_dollar0 = p0 * frac0 / (cost0 / 1000)
        per_dollar1 = p1 * frac1 / ((cost0 + dcost) / 1000)
        rows.append({
            "scenario": label, "applies to": f"{len(base)} Cu-rich ZrO2 runs",
            "mean predicted rate before": p0.mean(), "mean predicted rate after": p1.mean(),
            "Δ rate (mol/h/gMetal)": (p1 - p0).mean(),
            "Δ rate %": 100 * (p1 - p0).mean() / p0.mean(),
            "Δ rate per g catalyst %": 100 * ((p1 * frac1).mean() / (p0 * frac0).mean() - 1),
            "share of catalysts improved": float((p1 > p0).mean()),
            "Δ cost ($/kg)": dcost,
            "Δ MeOH per $ %": 100 * (np.median(per_dollar1) / np.median(per_dollar0) - 1),
        })
    return pd.DataFrame(rows)


def ridge_coefficients(ridge_pipeline, feature_cols: list, top: int = 12) -> pd.DataFrame:
    """Ridge coefficients on standardized inputs -> effect per raw unit."""
    scaler, ridge = ridge_pipeline[0], ridge_pipeline[-1]
    per_sd = ridge.coef_
    per_unit = per_sd / scaler.scale_
    out = pd.DataFrame({"feature": feature_cols, "effect per 1 SD": per_sd,
                        "1 SD of feature": scaler.scale_, "effect per 1 unit": per_unit})
    return out.reindex(out["effect per 1 SD"].abs().sort_values(ascending=False).index) \
              .head(top).reset_index(drop=True)
