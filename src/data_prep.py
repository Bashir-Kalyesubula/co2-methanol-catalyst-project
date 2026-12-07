"""
Loading, cleaning, QC flagging, cost imputation and group-aware splitting.

Flow:  load_raw() -> clean() -> add_qc_flags() -> add_cost_model() -> group_split()
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit

from src import config as C

COST = "Cost [$/kg]"


# --------------------------------------------------------------------------
# 1. Load
# --------------------------------------------------------------------------
def normalize_generation(s: pd.Series) -> pd.Series:
    """The multi-T file stores Generation as '1', '2', '3.0', '2_NoCost' ...
    Normalise to clean strings: '1','2','2_NoCost','3','4','5'."""
    return s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (df_275, df_all) with tidy Generation and integer barcodes."""
    df275 = pd.read_csv(C.CSV_275C)
    dfall = pd.read_csv(C.CSV_ALL)
    for df in (df275, dfall):
        df[C.GEN_COL] = normalize_generation(df[C.GEN_COL])
        df[C.ID_COL] = df[C.ID_COL].astype("int64")
    return df275, dfall


# --------------------------------------------------------------------------
# 2. Merge & clean
# --------------------------------------------------------------------------
def clean(df275: pd.DataFrame, dfall: pd.DataFrame) -> pd.DataFrame:
    """One tidy run-level table (545 rows) 
    to run on and off 
    """
    merit = df275[[C.ID_COL, C.GEN_COL, "Merit"]]
    df = dfall.merge(merit, on=[C.ID_COL, C.GEN_COL], how="left", validate="many_to_one")
    df = df.drop(columns=[c for c in df.columns if c.lower() == "index"])

    # integrity check: the 275 C slice must reproduce the 275 C file
    chk = df[df[C.TEMP_COL] == 275].merge(df275[[C.ID_COL, C.TARGET]], on=C.ID_COL,
                                         suffixes=("", "_275file"))
    max_diff = (chk[C.TARGET] - chk[C.TARGET + "_275file"]).abs().max()
    assert len(chk) == 143 and max_diff < 1e-6, f"275 C slice mismatch ({max_diff})"

    # numeric coercion for any mixed column
    for col in df.columns:
        if df[col].dtype == object and col not in (C.GEN_COL, "Support", "Unit Reactor"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Support"] = df["Support"].str.strip()
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. QC flags (selectivity closure, carbon balance)
# --------------------------------------------------------------------------
_C_ATOMS = {"CO2": 1, "CO": 1, "CH4": 1, "MeOH": 1, "C2H6": 2, "C2H4": 2, "EtOH": 2,
            "C3H8": 3, "C3H6": 3, "1_PrOH": 3, "2_PrOH": 3, "n_C4H10": 4,
            "i_C4H10": 4, "1_C4H8": 4, "i_C4H8": 4, "1_3_C4H6": 4, "1_BuOH": 4}


def add_qc_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sel_cols = ["MeOH Selectivity (%)", "CH4 Selectivity(%)", "CO Selectivity(%)",
                "C2-C4 Selectivity(%)"]
    df["selectivity_sum"] = df[sel_cols].sum(axis=1)
    c_out = sum(n * df[f"{sp}_fr (ml/min)"] for sp, n in _C_ATOMS.items())
    df["carbon_balance_pct"] = 100 * c_out / df["CO2_in (ml/min)"]
    df["qc_selectivity_ok"] = df["selectivity_sum"] >= C.SELECTIVITY_SUM_MIN
    df["qc_carbon_ok"] = df["carbon_balance_pct"].between(C.CARBON_BALANCE_MIN,
                                                          C.CARBON_BALANCE_MAX)
    df["qc_pass"] = df["qc_selectivity_ok"] & df["qc_carbon_ok"]
    return df


# --------------------------------------------------------------------------
# 4. Cost: refit the price model, impute 2_NoCost, flag Gen 2 inconsistency
# --------------------------------------------------------------------------
def _cost_design(df: pd.DataFrame) -> pd.DataFrame:
    X = df[[f"{m} Loading [wt%]" for m in C.METALS]].copy()
    for s in C.SUPPORTS:
        X[f"support_{s}"] = (df["Support"] == s).astype(float)
    return X


def add_cost_model(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fit Cost ~ metal loadings + support on generations whose reported cost is
    internally consistent, then:
      cost_model      = model prediction for every catalyst
      cost_filled     = reported cost, or cost_model where missing (2_NoCost)
      cost_imputed    = True where filled
    Returns the frame and a dict of fit diagnostics for the memo/app."""
    df = df.copy()
    cat = df.drop_duplicates(C.ID_COL)
    fit_mask = cat[C.GEN_COL].isin(C.COST_FIT_GENERATIONS) & cat[COST].notna()
    X, y = _cost_design(cat[fit_mask]), cat.loc[fit_mask, COST]
    lr = LinearRegression().fit(X, y)

    df["cost_model"] = lr.predict(_cost_design(df))
    df["cost_imputed"] = df[COST].isna()
    df["cost_filled"] = df[COST].fillna(df["cost_model"])

    g2 = cat[cat[C.GEN_COL] == "2"]
    diag = {
        "fit_generations": C.COST_FIT_GENERATIONS,
        "fit_n_catalysts": int(fit_mask.sum()),
        "fit_r2": float(lr.score(X, y)),
        "implied_price_per_wt_pct": dict(zip(X.columns, np.round(lr.coef_, 1))),
        "gen2_r2_vs_model": float(1 - ((g2[COST] - lr.predict(_cost_design(g2))) ** 2).sum()
                                  / ((g2[COST] - g2[COST].mean()) ** 2).sum()),
        "n_catalysts_imputed": int(cat[COST].isna().sum()),
    }
    return df, diag


# --------------------------------------------------------------------------
# 5. Group-aware split
# --------------------------------------------------------------------------
def group_split(df: pd.DataFrame, group_col: str = C.GROUP_COL,
                test_size: float = C.TEST_SIZE, seed: int = C.RANDOM_SEED):
    """Hold out whole catalysts: no barcode appears in both train and test."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, groups=df[group_col]))
    train, test = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
    assert set(train[group_col]).isdisjoint(test[group_col]), "group leakage!"
    return train, test


def build_dataset() -> tuple[pd.DataFrame, dict]:
    """Convenience: raw CSVs -> clean, QC-flagged, cost-filled run table."""
    df275, dfall = load_raw()
    df = add_qc_flags(clean(df275, dfall))
    df, cost_diag = add_cost_model(df)
    if C.DROP_QC_FAILURES:
        df = df[df["qc_pass"]].reset_index(drop=True)
    return df, cost_diag


def audit_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Small table used in the memo, slide 4 and the app 'Data' tab."""
    cat = df.drop_duplicates(C.ID_COL)
    rows = {
        "run rows": len(df),
        "unique catalysts (barcodes)": df[C.ID_COL].nunique(),
        "rows per catalyst (min/max)": f"{df.groupby(C.ID_COL).size().min()}/"
                                       f"{df.groupby(C.ID_COL).size().max()}",
        "temperatures (°C)": ", ".join(str(int(t)) for t in sorted(df[C.TEMP_COL].unique())),
        "catalysts missing reported cost": int(cat[COST].isna().sum()),
        "catalysts missing Merit": int(cat["Merit"].isna().sum()),
        "rows failing selectivity-sum QC": int((~df["qc_selectivity_ok"]).sum()),
        "rows failing carbon-balance QC": int((~df["qc_carbon_ok"]).sum()),
        "rows with zero MeOH": int((df[C.TARGET] == 0).sum()),
    }
    return pd.DataFrame({"check": rows.keys(), "value": [str(v) for v in rows.values()]})
