"""
Feature engineering: formulation, molar ratios, dispensing deviation, operating
conditions. Every feature is computable BEFORE a reactor run (no outcome leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C

R_GAS = 8.314  # J/(mol K)


def _atomic_weights() -> dict:
    aw = pd.read_csv(C.CSV_ATOMIC_WEIGHTS)
    return dict(zip(aw["element"], aw["atomic_weight_g_per_mol"]))


def engineer_features(df: pd.DataFrame, feature_list: list | None = None) -> pd.DataFrame:
    """Return a new frame of model features, row-aligned with df.

    feature_list: pass the training feature names when scoring new / edited rows
    (e.g. in the app) so columns match exactly and nothing is dropped."""
    aw = _atomic_weights()
    F = pd.DataFrame(index=df.index)

    # ---- 1. Formulation (as designed) ------------------------------------
    for m in C.METALS:
        F[f"{m}_wt"] = df[f"{m} Loading [wt%]"]
    F["total_metal_wt"] = df["Total Metal Loading [wt%]"]
    for s in C.SUPPORTS:
        F[f"support_{s}"] = (df["Support"] == s).astype(int)

    # ---- 2. Molar composition (uses external IUPAC atomic weights) -------
    mol = pd.DataFrame({m: df[f"{m} Loading [wt%]"] / aw[m] for m in C.METALS})
    mol_total = mol.sum(axis=1).replace(0, np.nan)
    for m in C.METALS:
        F[f"{m}_molfrac"] = (mol[m] / mol_total).fillna(0)
    F["n_metals"] = (mol > 1e-6).sum(axis=1)
    # Classic methanol-chemistry ratios (bounded, so no division blow-ups)
    F["Cu_Zn_balance"] = (mol["Cu"] - mol["Zn"]) / (mol["Cu"] + mol["Zn"] + 1e-9)
    F["In_share_of_active"] = mol["In"] / (mol["In"] + mol["Cu"] + mol["Co"] + mol["Fe"] + 1e-9)
    F["K_promoter_ratio"] = mol["K"] / (mol_total.fillna(0) + 1e-9)

    # ---- 3. Synthesis dispensing deviation (actual - specified) ----------
    # Liquid dispensing deviation is 0 for every row in this dataset (audited);
    # support-mass deviation is real (±2 mg) and kept.
    F["liquid_dispense_dev_mL"] = df["ActualAmount [mL]"] - df["SpecifiedAmount [mL]"]
    # NOTE: SpecifiedAmount [mL] (impregnation volume) maps 1:1 to Support
    # (ZrO2 0.190, TiO2 0.360, Al2O3 0.445, SiO2 0.675) -> redundant with the
    # support one-hots, so it is deliberately NOT used (avoids split importance).
    support_dev = 0.0
    for name in ["Alumina Support  HAS", "Silica Support ", "Titania Support ",
                 "Zirconia Support "]:
        spec, act = f"{name} Specified [mg]", f"{name} Actual [mg]"
        if spec in df and act in df:
            support_dev = support_dev + (df[act] - df[spec])
    F["support_mass_dev_mg"] = support_dev

    # ---- 4. Operating conditions -----------------------------------------
    T_K = df[C.TEMP_COL] + 273.15
    F["temperature_C"] = df[C.TEMP_COL]
    F["inv_T_1000_per_K"] = 1000.0 / T_K                      # Arrhenius axis
    F["H2_CO2_ratio"] = df["H2_in (ml/min)"] / df["CO2_in (ml/min)"]
    if C.INCLUDE_TIME_ON_STREAM:
        F["time_on_stream_h"] = df["Time on Stream (h)"]
    # Temperature x key-metal interactions (help linear models)
    for m in ["Cu", "In", "Co", "K"]:
        F[f"T_x_{m}"] = (df[C.TEMP_COL] - 250) / 25 * F[f"{m}_wt"]

    if feature_list is not None:                      # scoring mode
        return F.reindex(columns=feature_list, fill_value=0)
    # drop zero-variance columns (e.g. liquid_dispense_dev_mL) but log them
    zero_var = [c for c in F.columns if F[c].nunique() <= 1]
    F = F.drop(columns=zero_var)
    F.attrs["dropped_zero_variance"] = zero_var
    _assert_no_leakage(F)
    return F


def _assert_no_leakage(F: pd.DataFrame) -> None:
    bad = [c for c in F.columns for s in C.LEAKAGE_SUBSTRINGS if s.lower() in c.lower()]
    assert not bad, f"Leakage columns in features: {bad}"


FEATURE_GROUPS = {
    "formulation": lambda c: c.endswith("_wt") or c.startswith("support_") and "dev" not in c,
    "molar ratios": lambda c: "molfrac" in c or c in ("n_metals", "Cu_Zn_balance",
                                                     "In_share_of_active", "K_promoter_ratio"),
    "dispensing": lambda c: "dispense" in c or "impregnation" in c or "mass_dev" in c,
    "operating": lambda c: c.startswith("T") or "temperature" in c or "inv_T" in c
                           or "H2_CO2" in c or "time_on" in c,
}
