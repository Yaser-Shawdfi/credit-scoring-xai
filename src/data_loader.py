"""
Data loader for Home Credit Default Risk — uses ALL features.
215K rows, 102 columns. Aggressive feature engineering for ROC-AUC >= 0.85.
"""
import pandas as pd
import numpy as np
from pathlib import Path

from config import RAW_DATA_FILE, PROCESSED_DATA_FILE, TARGET_COL, CATEGORICAL_FEATURES


def load_raw_data(filepath: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Load raw Home Credit train.csv — ALL columns."""
    if not filepath.exists():
        raise FileNotFoundError(f"Raw data not found at {filepath}")

    df = pd.read_csv(filepath)

    # Drop ID column (not useful for prediction)
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean: fix sentinel values, remove invalid rows, clip outliers."""
    df = df.copy()

    # DAYS_EMPLOYMENT: 365243 = "unemployed" sentinel → NaN
    if "DAYS_EMPLOYMENT" in df.columns:
        df["DAYS_EMPLOYMENT"] = df["DAYS_EMPLOYMENT"].replace(365243, np.nan)

    # GENDER: remove XNA (only ~4 rows)
    if "GENDER" in df.columns:
        df = df[df["GENDER"].isin(["M", "F"])]

    # ORGANIZATION_TYPE: XNA → NaN
    if "ORGANIZATION_TYPE" in df.columns:
        df["ORGANIZATION_TYPE"] = df["ORGANIZATION_TYPE"].replace("XNA", np.nan)

    # Clip extreme income (top 0.1%)
    if "AMT_INCOME_TOTAL" in df.columns:
        df["AMT_INCOME_TOTAL"] = df["AMT_INCOME_TOTAL"].clip(
            upper=df["AMT_INCOME_TOTAL"].quantile(0.999)
        )

    # Replace infinite values
    df = df.replace([np.inf, -np.inf], np.nan)

    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggressive feature engineering — the key to reaching 0.85 ROC-AUC.
    These interactions and ratios are proven to boost performance on Home Credit.
    """
    df = df.copy()

    # ─── Financial Ratios ────────────────────────────────────────────────
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["CREDIT_ANNUITY_RATIO"] = df["AMT_CREDIT"] / (df["AMT_ANNUITY"] + 1)
    df["GOODS_CREDIT_RATIO"] = df["AMT_GOODS_PRICE"] / (df["AMT_CREDIT"] + 1)
    df["INCOME_PER_FAMILY"] = df["AMT_INCOME_TOTAL"] / (df["CNT_FAM_MEMBERS"] + 1)
    df["CREDIT_PER_CHILD"] = df["AMT_CREDIT"] / (df["CNT_CHILDREN"] + 1)
    df["ANNUITY_CREDIT_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_CREDIT"] + 1)

    # ─── Age & Employment Features ───────────────────────────────────────
    df["AGE_YEARS"] = (-df["DAYS_AGE"]) / 365.25
    df["EMPLOYED_YEARS"] = (-df["DAYS_EMPLOYMENT"].clip(upper=0)) / 365.25
    df["EMPLOYMENT_AGE_RATIO"] = df["EMPLOYED_YEARS"] / (df["AGE_YEARS"] + 0.1)
    df["DAYS_PUBLISH_RATIO"] = df["DAYS_ID_PUBLISH"] / (df["DAYS_AGE"] + 1)
    df["AGE_EMPLOYMENT_GAP"] = df["DAYS_AGE"] - df["DAYS_EMPLOYMENT"].clip(upper=0)

    # ─── EXT_SOURCE Interactions (most predictive features) ──────────────
    ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_4"]
                if c in df.columns]

    if len(ext_cols) >= 2:
        df["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)
        df["EXT_SOURCE_MIN"] = df[ext_cols].min(axis=1)
        df["EXT_SOURCE_MAX"] = df[ext_cols].max(axis=1)
        df["EXT_SOURCE_STD"] = df[ext_cols].std(axis=1)
        df["EXT_SOURCE_SUM"] = df[ext_cols].sum(axis=1)

        # Pairwise products
        for i in range(len(ext_cols)):
            for j in range(i + 1, len(ext_cols)):
                df[f"EXT_{i+1}_x_{j+1}"] = df[ext_cols[i]] * df[ext_cols[j]]

        # Triple product
        if len(ext_cols) >= 3:
            df["EXT_1_x_2_x_3"] = (
                df["EXT_SOURCE_1"] * df["EXT_SOURCE_2"] * df["EXT_SOURCE_3"]
            )

        # Ratios
        if "EXT_SOURCE_1" in df.columns and "EXT_SOURCE_2" in df.columns:
            df["EXT_1_DIV_2"] = df["EXT_SOURCE_1"] / (df["EXT_SOURCE_2"] + 0.001)
        if "EXT_SOURCE_2" in df.columns and "EXT_SOURCE_3" in df.columns:
            df["EXT_2_DIV_3"] = df["EXT_SOURCE_2"] / (df["EXT_SOURCE_3"] + 0.001)

    # ─── EXT_SOURCE × Financial Interactions ─────────────────────────────
    if "EXT_SOURCE_2" in df.columns:
        df["EXT2_x_CREDIT_INCOME"] = df["EXT_SOURCE_2"] * df["CREDIT_INCOME_RATIO"]
        df["EXT2_x_AGE"] = df["EXT_SOURCE_2"] * df["AGE_YEARS"]
        df["EXT2_x_EMPLOYED"] = df["EXT_SOURCE_2"] * df["EMPLOYED_YEARS"]
    if "EXT_SOURCE_3" in df.columns:
        df["EXT3_x_CREDIT_INCOME"] = df["EXT_SOURCE_3"] * df["CREDIT_INCOME_RATIO"]
        df["EXT3_x_AGE"] = df["EXT_SOURCE_3"] * df["AGE_YEARS"]

    # ─── Social Circle Features ──────────────────────────────────────────
    if "DEF_30_CNT_SOCIAL_CIRCLE" in df.columns and "OBS_30_CNT_SOCIAL_CIRCLE" in df.columns:
        df["SOCIAL_DEF_30_RATIO"] = df["DEF_30_CNT_SOCIAL_CIRCLE"] / (
            df["OBS_30_CNT_SOCIAL_CIRCLE"] + 1)
    if "DEF_60_CNT_SOCIAL_CIRCLE" in df.columns and "OBS_60_CNT_SOCIAL_CIRCLE" in df.columns:
        df["SOCIAL_DEF_60_RATIO"] = df["DEF_60_CNT_SOCIAL_CIRCLE"] / (
            df["OBS_60_CNT_SOCIAL_CIRCLE"] + 1)

    # ─── Bureau Inquiry Features ─────────────────────────────────────────
    bureau_cols = [c for c in df.columns if "AMT_REQ_CREDIT_BUREAU" in c]
    if bureau_cols:
        df["TOTAL_BUREAU_INQUIRIES"] = df[bureau_cols].sum(axis=1)
        df["RECENT_BUREAU_INQUIRIES"] = df[
            [c for c in bureau_cols if "HOUR" in c or "DAY" in c or "WEEK" in c]
        ].sum(axis=1) if any("HOUR" in c or "DAY" in c or "WEEK" in c for c in bureau_cols) else 0

    # ─── Region Features ─────────────────────────────────────────────────
    if "REGION_RATING_CLIENT" in df.columns and "REGION_RATING_CLIENT_W_CITY" in df.columns:
        df["REGION_RATING_DIFF"] = df["REGION_RATING_CLIENT"] - df["REGION_RATING_CLIENT_W_CITY"]
        df["REGION_RATING_MEAN"] = (df["REGION_RATING_CLIENT"] + df["REGION_RATING_CLIENT_W_CITY"]) / 2

    # ─── Document Flags ──────────────────────────────────────────────────
    doc_cols = [c for c in df.columns if "FLAG_DOCUMENT" in c]
    if doc_cols:
        df["TOTAL_DOCUMENTS"] = df[doc_cols].sum(axis=1)

    # ─── Contact Flags ───────────────────────────────────────────────────
    contact_cols = [c for c in ["FLAG_MOBIL", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE",
                                 "FLAG_PHONE", "FLAG_EMAIL"] if c in df.columns]
    if contact_cols:
        df["TOTAL_CONTACTS"] = df[contact_cols].sum(axis=1)

    # ─── Region/City Mismatch Flags ──────────────────────────────────────
    region_cols = [c for c in df.columns if "REG_REGION" in c or "LIVE_REGION" in c
                   or "REG_CITY" in c or "LIVE_CITY" in c]
    if region_cols:
        df["TOTAL_REGION_MISMATCH"] = df[region_cols].sum(axis=1)

    # ─── Building Info Aggregates ────────────────────────────────────────
    building_avg = [c for c in df.columns if c.endswith("_AVG") and c != "TARGET"]
    if building_avg:
        df["BUILDING_AVG_MEAN"] = df[building_avg].mean(axis=1)
        df["BUILDING_AVG_MAX"] = df[building_avg].max(axis=1)

    building_medi = [c for c in df.columns if c.endswith("_MEDI") and c != "TARGET"]
    if building_medi:
        df["BUILDING_MEDI_MEAN"] = df[building_medi].mean(axis=1)

    # Replace any inf values created by ratios
    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def get_feature_names(df: pd.DataFrame, target_col: str = TARGET_COL) -> list:
    return [c for c in df.columns if c != target_col]


def get_categorical_features(df: pd.DataFrame) -> list:
    return list(df.select_dtypes(include=["object", "str"]).columns)


def get_numeric_features(df: pd.DataFrame) -> list:
    return [c for c in df.select_dtypes(include=[np.number]).columns if c != TARGET_COL]


def summary_report(df: pd.DataFrame) -> dict:
    return {
        "n_samples": len(df),
        "n_features": len(df.columns) - 1,
        "n_categorical": len(get_categorical_features(df)),
        "n_numeric": len(get_numeric_features(df)),
        "missing_values": int(df.isnull().sum().sum()),
        "target_distribution": df[TARGET_COL].value_counts().to_dict(),
        "target_rate": float(df[TARGET_COL].mean()),
    }


def load_and_prepare(save: bool = True) -> pd.DataFrame:
    """Full pipeline: load → clean → engineer features."""
    df = load_raw_data()
    print(f"✅ Loaded {len(df):,} raw samples, {len(df.columns)} columns")

    df = clean_data(df)
    print(f"✅ Cleaned: {len(df):,} samples")

    df = engineer_features(df)
    print(f"✅ Feature engineering: {len(df.columns)} total columns")

    if save:
        PROCESSED_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_DATA_FILE, index=False)
        print(f"✅ Saved to {PROCESSED_DATA_FILE}")

    return df


if __name__ == "__main__":
    df = load_and_prepare()
    info = summary_report(df)
    print(f"\nFinal: {info['n_samples']:,} samples, {info['n_features']} features")
    print(f"Numeric: {info['n_numeric']}, Categorical: {info['n_categorical']}")
    print(f"Default rate: {info['target_rate']:.2%}")