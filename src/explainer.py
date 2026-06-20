"""
Explainable AI module using SHAP — adapted for the ensemble model.
Provides global and local explanations.
"""
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from config import REPORTS_DIR, MODELS_DIR
import joblib


def get_shap_explainer(model, X_train, feature_names):
    """Create a SHAP TreeExplainer for tree-based models."""
    try:
        explainer = shap.TreeExplainer(model)
    except Exception:
        explainer = shap.Explainer(model, X_train[:100])
    return explainer


def compute_shap_values(explainer, X_sample):
    """Compute SHAP values, handling binary classifier output formats."""
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list) and len(shap_values) == 2:
        shap_values = shap_values[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    return shap_values


def global_feature_importance(model, X_train, X_sample, feature_names,
                              save_plot=True, model_name="model"):
    """Generate global SHAP feature importance."""
    explainer = get_shap_explainer(model, X_train, feature_names)
    shap_values = compute_shap_values(explainer, X_sample)

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    if save_plot:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample,
                          feature_names=feature_names,
                          plot_type="bar", show=False, max_display=20)
        plt.title("Global Feature Importance (SHAP)", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "shap_global_importance.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"✅ Saved global SHAP plot")

    return importance_df


def explain_prediction_shap(model, X_train, instance, feature_names,
                            save_plot=True):
    """Generate local SHAP explanation for a single prediction."""
    explainer = get_shap_explainer(model, X_train, feature_names)

    instance_2d = instance.reshape(1, -1) if instance.ndim == 1 else instance
    prediction = model.predict(instance_2d)[0]
    probability = model.predict_proba(instance_2d)[0, 1]

    shap_values = compute_shap_values(explainer, instance_2d)
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)) and len(base_value) == 2:
        base_value = base_value[1]

    sv = shap_values[0] if shap_values.ndim > 1 else shap_values

    contributions = pd.DataFrame({
        "feature": feature_names,
        "shap_value": sv,
        "abs_shap": np.abs(sv),
    }).sort_values("abs_shap", ascending=False).reset_index(drop=True)

    contributions["direction"] = contributions["shap_value"].apply(
        lambda x: "↑ increases risk" if x > 0 else "↓ decreases risk"
    )

    if save_plot:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.waterfall_plot(
            shap.Explanation(
                values=sv, base_values=base_value,
                data=instance.flatten(), feature_names=feature_names,
            ),
            max_display=15, show=False,
        )
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "shap_waterfall_single.png", dpi=150, bbox_inches="tight")
        plt.close()

    return {
        "prediction": int(prediction),
        "probability": float(probability),
        "base_value": float(base_value) if not isinstance(base_value, np.ndarray) else float(base_value[0]),
        "contributions": contributions,
    }


def explain_prediction_lime(model, X_train, instance, feature_names,
                            save=True):
    """Generate a LIME explanation for comparison."""
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        X_train[:5000],  # subsample for speed
        feature_names=feature_names,
        class_names=["Good Credit", "Bad Credit"],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )

    instance_2d = instance.reshape(1, -1) if instance.ndim == 1 else instance
    explanation = explainer.explain_instance(
        instance_2d[0], model.predict_proba,
        num_features=min(20, len(feature_names)),
        top_labels=1,
    )

    label = explanation.top_labels[0]
    lime_weights = explanation.as_list(label=label)
    lime_df = pd.DataFrame(lime_weights, columns=["condition", "weight"])
    lime_df["abs_weight"] = lime_df["weight"].abs()
    lime_df = lime_df.sort_values("abs_weight", ascending=False).reset_index(drop=True)

    if save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        fig = explanation.as_pyplot_figure(label=label)
        fig.set_size_inches(10, 6)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "lime_explanation.png", dpi=150, bbox_inches="tight")
        plt.close()

    return {"lime_weights": lime_df}


if __name__ == "__main__":
    print("Run via Streamlit app or main pipeline.")