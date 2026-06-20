"""
Configuration for Credit Scoring XAI — Home Credit Default Risk.
Uses ALL features from the main table for maximum ROC-AUC.
"""
from pathlib import Path

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# ─── Data ────────────────────────────────────────────────────────────────────
RAW_DATA_FILE = DATA_RAW / "train.csv"
PROCESSED_DATA_FILE = DATA_PROCESSED / "home_credit_processed.csv"
TARGET_COL = "TARGET"

# ─── Column Groups ───────────────────────────────────────────────────────────
# We use ALL columns from the dataset except ID
# Categorical features (will be ordinal-encoded)
CATEGORICAL_FEATURES = [
    "NAME_CONTRACT_TYPE", "GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "NAME_TYPE_SUITE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE",
    "WEEKDAY_APPR_PROCESS_START", "ORGANIZATION_TYPE",
    "HOUSETYPE_MODE", "WALLSMATERIAL_MODE",
]

# We use ALL numeric features (the preprocessor will auto-detect)
# No manual feature selection — let the tree models figure it out

# Features used for fairness analysis
FAIRNESS_FEATURES = ["GENDER", "DAYS_AGE", "NAME_FAMILY_STATUS"]

# ─── Model Hyperparameters ───────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2
DECISION_THRESHOLD = 0.5