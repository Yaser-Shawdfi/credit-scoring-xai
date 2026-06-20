"""
Preprocessing pipeline for Home Credit dataset.
Handles missing values, encoding, scaling, and train/test split.
Uses LightGBM-native handling of categoricals for best performance.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
from pathlib import Path

from config import (
    RANDOM_STATE, TEST_SIZE, PROCESSED_DATA_FILE, MODELS_DIR, TARGET_COL,
)
from data_loader import get_categorical_features, get_numeric_features


def preprocess_data(df: pd.DataFrame, save: bool = True):
    """
    Split data, encode categoricals, handle missing values.
    Returns X_train, X_test, y_train, y_test, feature_names, preprocessor.
    """
    categorical_features = get_categorical_features(df)
    numeric_features = get_numeric_features(df)
    feature_names = numeric_features + categorical_features

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].values

    # Reorder: numeric first, then categorical
    X = X[feature_names]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # For tree-based models (XGBoost, LightGBM), we only need ordinal encoding
    # No scaling needed — trees are scale-invariant
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-1,
            ), categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Fill remaining NaNs with -999 (tree models handle this well)
    X_train_processed = np.nan_to_num(X_train_processed, nan=-999.0)
    X_test_processed = np.nan_to_num(X_test_processed, nan=-999.0)

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")
        print(f"✅ Saved preprocessor to {MODELS_DIR / 'preprocessor.joblib'}")

    print(f"✅ Train shape: {X_train_processed.shape}")
    print(f"✅ Test shape: {X_test_processed.shape}")
    print(f"✅ Train default rate: {y_train.mean():.2%}")
    print(f"✅ Test default rate: {y_test.mean():.2%}")

    return (
        X_train_processed, X_test_processed, y_train, y_test,
        feature_names, preprocessor,
    )


if __name__ == "__main__":
    from data_loader import load_and_prepare
    df = load_and_prepare(save=False)
    X_train, X_test, y_train, y_test, features, prep = preprocess_data(df)
    print(f"\nFeatures ({len(features)}): {features[:10]}...")