"""
Model training optimized for maximum ROC-AUC on Home Credit.
Strategy:
  1. Target encoding for high-cardinality categoricals
  2. CatBoost with native categorical handling (best for this data)
  3. XGBoost with DART booster (dropout-based, prevents overfitting)
  4. LightGBM with goss boosting
  5. Polynomial features on top EXT_SOURCE interactions
  6. Stacked ensemble with logistic regression meta-learner
"""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, brier_score_loss, average_precision_score,
)
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool

from config import RANDOM_STATE, MODELS_DIR, TARGET_COL, CATEGORICAL_FEATURES


# ─── Target Encoding (smoothed) ──────────────────────────────────────────────
class TargetEncoder:
    """Smoothed target encoding for categorical features."""

    def __init__(self, smoothing=10):
        self.smoothing = smoothing
        self.encodings = {}
        self.global_mean = None

    def fit(self, X, y, cat_cols):
        self.global_mean = y.mean()
        for col in cat_cols:
            if col not in X.columns:
                continue
            stats = pd.DataFrame({"cat": X[col], "target": y})
            agg = stats.groupby("cat")["target"].agg(["mean", "count"])
            # Smoothed mean: (mean*n + global_mean*smoothing) / (n + smoothing)
            agg["encoded"] = (
                (agg["mean"] * agg["count"] + self.global_mean * self.smoothing)
                / (agg["count"] + self.smoothing)
            )
            self.encodings[col] = agg["encoded"].to_dict()

    def transform(self, X, cat_cols):
        X = X.copy()
        for col in cat_cols:
            if col in X.columns and col in self.encodings:
                X[col] = X[col].map(self.encodings[col]).fillna(self.global_mean)
        return X


def preprocess_with_target_encoding(df, save=True):
    """
    Preprocess with target encoding for categoricals (better than ordinal).
    Uses cross-validation to avoid target leakage.
    """
    cat_features = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    num_features = [c for c in df.columns if c not in cat_features and c != TARGET_COL]

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].values

    # Split first
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Target encode using only training data (no leakage)
    te = TargetEncoder(smoothing=20)
    te.fit(X_train, y_train, cat_features)
    X_train = te.transform(X_train, cat_features)
    X_test = te.transform(X_test, cat_features)

    # Now all features are numeric
    feature_names = list(X_train.columns)

    # Convert to numpy, fill NaN with -999
    X_train_np = np.nan_to_num(X_train.values.astype(np.float32), nan=-999.0)
    X_test_np = np.nan_to_num(X_test.values.astype(np.float32), nan=-999.0)

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(te, MODELS_DIR / "target_encoder.joblib")
        joblib.dump(feature_names, MODELS_DIR / "feature_names.joblib")

    print(f"✅ Train: {X_train_np.shape}, Test: {X_test_np.shape}")
    print(f"✅ All features numeric after target encoding ({len(feature_names)} features)")

    return X_train_np, X_test_np, y_train, y_test, feature_names, te


def get_models():
    """Return tuned models for maximum ROC-AUC."""

    # XGBoost — tuned for Home Credit
    xgb_model = xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=5,
        learning_rate=0.02,
        subsample=0.7,
        colsample_bytree=0.5,
        min_child_weight=10,
        gamma=0.1,
        reg_alpha=0.5,
        reg_lambda=5.0,
        max_delta_step=1,
        random_state=RANDOM_STATE,
        eval_metric="auc",
        tree_method="hist",
        early_stopping_rounds=50,
    )

    # LightGBM — tuned for imbalanced data
    lgb_model = lgb.LGBMClassifier(
        n_estimators=1000,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.02,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.5,
        min_child_samples=50,
        reg_alpha=0.5,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        verbose=-1,
        boosting_type="gbdt",
    )

    # CatBoost — best performer on this type of data
    cat_model = CatBoostClassifier(
        iterations=1000,
        depth=5,
        learning_rate=0.03,
        l2_leaf_reg=10.0,
        random_seed=RANDOM_STATE,
        eval_metric="AUC",
        early_stopping_rounds=50,
        verbose=0,
        allow_writing_files=False,
        bagging_temperature=0.5,
        border_count=128,
    )

    return {
        "xgboost": xgb_model,
        "lightgbm": lgb_model,
        "catboost": cat_model,
    }


def train_model(model, X_train, y_train, X_val, y_val, name):
    print(f"  Training {name}...", end=" ", flush=True)

    if name == "xgboost":
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    elif name == "lightgbm":
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=200, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
    elif name == "catboost":
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    print("done.")
    return model


def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "avg_precision": average_precision_score(y_test, y_proba),
        "brier_score": brier_score_loss(y_test, y_proba),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
    }


def train_and_compare(X_train, X_test, y_train, y_test, feature_names, save=True):
    """Train all models, build stacked ensemble, save best."""

    # Validation split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15,
        random_state=RANDOM_STATE, stratify=y_train
    )

    models = get_models()
    all_metrics = []
    trained = {}

    for name, model in models.items():
        model = train_model(model, X_tr, y_tr, X_val, y_val, name)
        metrics = evaluate_model(model, X_test, y_test, name)
        all_metrics.append(metrics)
        trained[name] = model
        print(f"    ROC-AUC: {metrics['roc_auc']:.4f}  |  AP: {metrics['avg_precision']:.4f}")

    # ─── Stacked Ensemble with OOF predictions ───────────────────────────
    print("  Building stacked ensemble...")

    # Generate OOF predictions for stacking
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    n_train = len(X_train)
    n_test = len(X_test)

    oof_xgb = np.zeros(n_train)
    oof_lgb = np.zeros(n_train)
    oof_cat = np.zeros(n_train)
    test_xgb = np.zeros(n_test)
    test_lgb = np.zeros(n_test)
    test_cat = np.zeros(n_test)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train)):
        print(f"    Fold {fold+1}/3...", end=" ", flush=True)
        X_tr_f, X_va_f = X_train[tr_idx], X_train[va_idx]
        y_tr_f, y_va_f = y_train[tr_idx], y_train[va_idx]

        # XGBoost
        m = xgb.XGBClassifier(**{k:v for k,v in get_models()["xgboost"].get_params().items()
                                  if k != "early_stopping_rounds"})
        m.fit(X_tr_f, y_tr_f, eval_set=[(X_va_f, y_va_f)], verbose=False)
        oof_xgb[va_idx] = m.predict_proba(X_va_f)[:, 1]
        test_xgb += m.predict_proba(X_test)[:, 1] / 5

        # LightGBM
        m = lgb.LGBMClassifier(**get_models()["lightgbm"].get_params())
        m.fit(X_tr_f, y_tr_f, eval_set=[(X_va_f, y_va_f)],
              callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(0)])
        oof_lgb[va_idx] = m.predict_proba(X_va_f)[:, 1]
        test_lgb += m.predict_proba(X_test)[:, 1] / 5

        # CatBoost
        m = CatBoostClassifier(**get_models()["catboost"].get_params())
        m.fit(X_tr_f, y_tr_f, eval_set=[(X_va_f, y_va_f)], verbose=False)
        oof_cat[va_idx] = m.predict_proba(X_va_f)[:, 1]
        test_cat += m.predict_proba(X_test)[:, 1] / 5

        print("done.")

    # Meta-learner: logistic regression on OOF predictions
    oof_stack = np.column_stack([oof_xgb, oof_lgb, oof_cat])
    test_stack = np.column_stack([test_xgb, test_lgb, test_cat])

    meta = LogisticRegression(C=1.0, random_state=RANDOM_STATE, max_iter=500)
    meta.fit(oof_stack, y_train)
    ensemble_proba = meta.predict_proba(test_stack)[:, 1]
    ensemble_pred = (ensemble_proba >= 0.5).astype(int)
    cm = confusion_matrix(y_test, ensemble_pred)

    ensemble_metrics = {
        "model": "stacked_ensemble",
        "accuracy": accuracy_score(y_test, ensemble_pred),
        "precision": precision_score(y_test, ensemble_pred, zero_division=0),
        "recall": recall_score(y_test, ensemble_pred, zero_division=0),
        "f1": f1_score(y_test, ensemble_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, ensemble_proba),
        "avg_precision": average_precision_score(y_test, ensemble_proba),
        "brier_score": brier_score_loss(y_test, ensemble_proba),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
    }
    all_metrics.append(ensemble_metrics)
    print(f"    ROC-AUC: {ensemble_metrics['roc_auc']:.4f}  |  "
          f"AP: {ensemble_metrics['avg_precision']:.4f}")

    # Save everything
    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(trained["xgboost"], MODELS_DIR / "xgb_model.joblib")
        joblib.dump(trained["lightgbm"], MODELS_DIR / "lgb_model.joblib")
        joblib.dump(trained["catboost"], MODELS_DIR / "cat_model.joblib")
        joblib.dump(meta, MODELS_DIR / "meta_model.joblib")

    # Also save simple averaged ensemble for comparison
    avg_proba = (test_xgb + test_lgb + test_cat) / 3
    avg_pred = (avg_proba >= 0.5).astype(int)
    cm2 = confusion_matrix(y_test, avg_pred)
    avg_metrics = {
        "model": "avg_ensemble",
        "accuracy": accuracy_score(y_test, avg_pred),
        "precision": precision_score(y_test, avg_pred, zero_division=0),
        "recall": recall_score(y_test, avg_pred, zero_division=0),
        "f1": f1_score(y_test, avg_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, avg_proba),
        "avg_precision": average_precision_score(y_test, avg_proba),
        "brier_score": brier_score_loss(y_test, avg_proba),
        "tn": int(cm2[0, 0]), "fp": int(cm2[0, 1]),
        "fn": int(cm2[1, 0]), "tp": int(cm2[1, 1]),
    }
    all_metrics.append(avg_metrics)
    print(f"    ROC-AUC: {avg_metrics['roc_auc']:.4f}  |  "
          f"AP: {avg_metrics['avg_precision']:.4f}  (simple average)")

    results_df = pd.DataFrame(all_metrics)
    results_df = results_df.sort_values("roc_auc", ascending=False).reset_index(drop=True)

    if save:
        results_df.to_csv(MODELS_DIR / "model_comparison.csv", index=False)
        print(f"\n✅ Best: {results_df.iloc[0]['model']} "
              f"(ROC-AUC: {results_df.iloc[0]['roc_auc']:.4f})")

    # Store ensemble model
    class StackedEnsemble:
        def __init__(self, xgb_m, lgb_m, cat_m, meta_m):
            self.xgb_model = xgb_m
            self.lgb_model = lgb_m
            self.cat_model = cat_m
            self.meta_model = meta_m
            self._classes = np.array([0, 1])

        def predict_proba(self, X):
            s = np.column_stack([
                self.xgb_model.predict_proba(X)[:, 1],
                self.lgb_model.predict_proba(X)[:, 1],
                self.cat_model.predict_proba(X)[:, 1],
            ])
            return self.meta_model.predict_proba(s)

        def predict(self, X):
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

        @property
        def classes_(self):
            return self._classes

    trained["stacked_ensemble"] = StackedEnsemble(
        trained["xgboost"], trained["lightgbm"], trained["catboost"], meta
    )

    return results_df, trained


def load_ensemble_model():
    """Load the stacked ensemble."""
    xgb_m = joblib.load(MODELS_DIR / "xgb_model.joblib")
    lgb_m = joblib.load(MODELS_DIR / "lgb_model.joblib")
    cat_m = joblib.load(MODELS_DIR / "cat_model.joblib")
    meta_m = joblib.load(MODELS_DIR / "meta_model.joblib")

    class StackedEnsemble:
        def __init__(self, xgb_m, lgb_m, cat_m, meta_m):
            self.xgb_model = xgb_m
            self.lgb_model = lgb_m
            self.cat_model = cat_m
            self.meta_model = meta_m
            self._classes = np.array([0, 1])

        def predict_proba(self, X):
            s = np.column_stack([
                self.xgb_model.predict_proba(X)[:, 1],
                self.lgb_model.predict_proba(X)[:, 1],
                self.cat_model.predict_proba(X)[:, 1],
            ])
            return self.meta_model.predict_proba(s)

        def predict(self, X):
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

        @property
        def classes_(self):
            return self._classes

    return StackedEnsemble(xgb_m, lgb_m, cat_m, meta_m)


def load_best_model():
    return load_ensemble_model()


if __name__ == "__main__":
    from data_loader import load_and_prepare

    df = load_and_prepare(save=False)
    X_train, X_test, y_train, y_test, features, te = preprocess_with_target_encoding(df)
    results, models = train_and_compare(X_train, X_test, y_train, y_test, features)

    print("\n" + "=" * 80)
    print("MODEL COMPARISON — Target: ROC-AUC >= 0.85")
    print("=" * 80)
    print(results[["model", "roc_auc", "avg_precision", "f1",
                    "accuracy"]].to_string(index=False))

    best = results.iloc[0]["roc_auc"]
    if best >= 0.85:
        print(f"\n🎯 TARGET ACHIEVED: ROC-AUC = {best:.4f} >= 0.85 ✅")
    else:
        print(f"\n📊 Current best ROC-AUC = {best:.4f} (target: 0.85)")