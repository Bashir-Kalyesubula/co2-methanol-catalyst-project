"""
Central configuration for the CO2-to-methanol catalyst project

EVERY tunable value lives here so it can be changed
Change a value and re-run `python -m src.pipeline` (or click "Re-run" in my streamlit app) all metrics, tables and figures regenerate from the raw CSVs.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_EXT = ROOT / "data" / "external"
DATA_PROCESSED = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"
MODEL_DIR = ROOT / "reports" / "models"

CSV_275C = DATA_RAW / "A1_AllGen_275CDataProcessed_Merged.csv"      # 143 rows, has Cost/Merit
CSV_ALL = DATA_RAW / "A1_AllGen_AllDataProcessed_Merged.csv"        # 545 rows, 225-300 C
CSV_ATOMIC_WEIGHTS = DATA_EXT / "atomic_weights.csv"                # IUPAC constants (external data)

# --------------------------------------------------------------------------
# Keys & research target
# --------------------------------------------------------------------------
ID_COL = "Impregnation Vial Number Barcode"   # one physical catalyst
GEN_COL = "Generation"
TEMP_COL = "Temperature Set (°C)"

# Primary target: methanol productivity per gram of metal.
TARGET = "MeOH Formation Rate [mol/(h*gMetal)]"
# Alternatives you can swap around in the app:
#   "MeOH Selectivity (%)", "CO2 Conversion (%)"

# Grouping for leak-free validation. Every row of one catalyst stays together.
GROUP_COL = ID_COL
# Stress test: hold out one entire design generation at a time.
STRESS_GROUP_COL = GEN_COL

# --------------------------------------------------------------------------
# Reproducibility & split
# --------------------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.20          # fraction of CATALYSTS (not the rows) held out
N_CV_FOLDS = 5            # GroupKFold folds on the training catalysts

# --------------------------------------------------------------------------
# Data-quality rules
# --------------------------------------------------------------------------
SELECTIVITY_SUM_MIN = 95.0      # % ; below this the product slate is incomplete
CARBON_BALANCE_MIN = 80.0       # % ; recomputed from outlet/inlet carbon flows
CARBON_BALANCE_MAX = 110.0
DROP_QC_FAILURES = False        # True -> train only on rows passing both QC rules
                                # (the MeOH rate itself is measured directly, so
                                #  default keeps rows and reports QC as a stress test)

# Cost handling: Cost [$/kg] is a near-exact linear function of metal loadings
# in these generations (R^2 >= 0.9998). We refit that price model on them and
# use it to fill 2_NoCost. Gen 2 costs do NOT follow it and are reported as-is.
COST_FIT_GENERATIONS = ["1", "3", "4", "5"]

# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
METALS = ["Fe", "In", "Ce", "Co", "Cu", "Zn", "K"]
SUPPORTS = ["ZrO2", "Al2O3", "TiO2", "SiO2"]
INCLUDE_TIME_ON_STREAM = False  # TOS is aliased with the 225->300 C ramp (Pearson r = 0.94 in this data).
                                # Keep False to avoid double-counting temperature.
# Columns that are outcomes or derived from outcomes -> NEVER features.
LEAKAGE_SUBSTRINGS = ["Selectivity", "Conversion", "Formation Rate", "_fr (",
                      "Sumcarbon", "Merit", "Pressure (barg)"]
# Aliased bookkeeping columns (Run == generation block, reactor positions)
NON_FEATURE_COLS = ["Run", "Block", "Unit Reactor", "Catalysis Vial Number Barcode",
                    "Combinational Vial Number", "Impregnation Vial Number", "index"]

# --------------------------------------------------------------------------
# Models & hyper-parameters
# --------------------------------------------------------------------------
RIDGE_ALPHA = 1.0
RF_PARAMS = dict(n_estimators=500, min_samples_leaf=2, max_features=0.5,
                 n_jobs=-1, random_state=RANDOM_SEED)
HGB_PARAMS = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
                  min_samples_leaf=8, l2_regularization=1.0, random_state=RANDOM_SEED)
XGB_PARAMS = dict(n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.8,
                  colsample_bytree=0.8, random_state=RANDOM_SEED)      # used only if installed
LGBM_PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=15,
                   min_child_samples=8, random_state=RANDOM_SEED, verbose=-1)
PERMUTATION_REPEATS = 20

# Hyper-parameter tuning (RandomizedSearchCV, GroupKFold on TRAIN catalysts only)
TUNE_MODELS = True              # False -> skip tuning (fast live demo)
N_TUNING_ITER = 20              # random configurations tried per model
RF_SEARCH_SPACE = {"n_estimators": [300, 500, 800], "max_depth": [None, 8, 12, 16],
                   "min_samples_leaf": [1, 2, 3, 5], "max_features": [0.3, 0.5, 0.7, 1.0]}
HGB_SEARCH_SPACE = {"learning_rate": [0.03, 0.05, 0.1], "max_leaf_nodes": [7, 15, 31],
                    "min_samples_leaf": [4, 8, 16], "l2_regularization": [0.0, 0.5, 1.0, 3.0],
                    "max_iter": [200, 400, 800]}

# Statistical test vs the naive baseline
N_BOOTSTRAP = 2000              # catalyst-level bootstrap resamples for the RMSE CI
ALPHA = 0.05

# Screening classification view ("is this run a top performer?")
TOP_PERFORMER_QUANTILE = 0.80   # top 20% of TRAINING rates defines a "high performer"

# --------------------------------------------------------------------------
# Candidate screening thresholds (cost vs performance)
# --------------------------------------------------------------------------
SCREEN_TEMPERATURE = 275.0         # °C at which candidates are ranked
MIN_MEOH_SELECTIVITY = 30.0        # %   measured selectivity floor
MAX_COST_PER_KG = 500.0            # $/kg catalyst ceiling
TOP_N_CANDIDATES = 10

# --------------------------------------------------------------------------
# Plot style
# --------------------------------------------------------------------------
FIG_DPI = 200
FONT_SIZE = 13
PALETTE = {"baseline": "#8A8A8A", "baseline2": "#5E5E5E",
           "ridge": "#257DE0", "rf": "#F47230", "hgb": "#00B894",
           "xgb": "#F2A600", "lgbm": "#EE7FAC",
           "highlight": "#EC4647", "text": "#191919", "muted": "#666666"}
TEMP_COLORS = {225.0: "#A9CBF2", 250.0: "#6FA6E8", 275.0: "#257DE0", 300.0: "#0B3F7F"}
