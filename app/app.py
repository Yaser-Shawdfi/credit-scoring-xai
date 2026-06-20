"""
Streamlit Web App — Credit Scoring with Explainable AI (Home Credit Edition)
6-page interactive dashboard for loan officers.
"""
import sys
import os
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from config import MODELS_DIR, REPORTS_DIR, TARGET_COL, CATEGORICAL_FEATURES
from data_loader import load_and_prepare, summary_report, get_categorical_features, get_numeric_features
from model import preprocess_with_target_encoding, train_and_compare, load_ensemble_model
from explainer import get_shap_explainer, compute_shap_values, global_feature_importance, explain_prediction_shap


# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Credit Scoring XAI", page_icon="🏦", layout="wide")


# ─── Cache data & model ──────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return load_and_prepare(save=False)


@st.cache_resource
def get_pipeline():
    """Load data, preprocess, train, return everything."""
    df = load_and_prepare(save=False)
    X_train, X_test, y_train, y_test, features, te = preprocess_with_target_encoding(df)
    results, models = train_and_compare(X_train, X_test, y_train, y_test, features)
    # Use the best single tree model for SHAP (faster than ensemble)
    best_single = models.get("catboost", models.get("xgboost"))
    return df, X_train, X_test, y_train, y_test, features, te, results, models, best_single


with st.spinner("Loading data and training models (this takes a few minutes)..."):
    df, X_train, X_test, y_train, y_test, feature_names, target_encoder, results, models, shap_model = get_pipeline()


# ─── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.title("🏦 Credit Scoring XAI")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "📊 Dashboard",
    "🔮 Predict & Explain",
    "📈 Model Comparison",
    "🔍 Global Explanations",
    "⚖️ Fairness Audit",
    "📋 Data Overview",
])
st.sidebar.markdown("---")
st.sidebar.markdown("**Final Year Project**")
st.sidebar.markdown("Credit Scoring with Explainable AI")
st.sidebar.markdown("Home Credit Default Risk (215K applicants)")


# ─── Risk gauge ──────────────────────────────────────────────────────────────
def risk_gauge(probability):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100,
        domain={"x": [0, 1], "y": [0, 1]}, title={"text": "Default Risk Score"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#1f77b4"},
            "steps": [
                {"range": [0, 30], "color": "#2ecc71"},
                {"range": [30, 60], "color": "#f39c12"},
                {"range": [60, 100], "color": "#e74c3c"},
            ],
            "threshold": {"line": {"color": "black", "width": 4}, "thickness": 0.75, "value": 50},
        },
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    return fig


# ─── Dashboard ───────────────────────────────────────────────────────────────
if page == "📊 Dashboard":
    st.title("📊 Credit Scoring Dashboard")
    st.markdown("AI-powered loan default prediction with explainable decisions — **215K applicants**.")

    info = summary_report(df)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Applicants", f"{info['n_samples']:,}")
    col2.metric("Features", info["n_features"])
    col3.metric("Default Rate", f"{info['target_rate']:.1%}")
    best_model_name = results.iloc[0]["model"]
    col4.metric("Best Model", best_model_name.replace("_", " ").title())

    best_roc = results.iloc[0]["roc_auc"]
    st.metric("🏆 Best ROC-AUC", f"{best_roc:.4f}")

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Target Distribution")
        tc = df[TARGET_COL].value_counts().rename({0: "Good Credit", 1: "Bad Credit"})
        fig = px.bar(x=tc.index, y=tc.values, color=tc.index,
                     color_discrete_map={"Good Credit": "#2ecc71", "Bad Credit": "#e74c3c"},
                     labels={"x": "", "y": "Count"})
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Model Performance (ROC-AUC)")
        fig = px.bar(results, x="model", y="roc_auc", color="model",
                     labels={"model": "Model", "roc_auc": "ROC-AUC"}, range_y=[0.5, 1.0])
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Quick Stats")
    st.dataframe(results[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision"]].style.format({
        "accuracy": "{:.4f}", "precision": "{:.4f}", "recall": "{:.4f}",
        "f1": "{:.4f}", "roc_auc": "{:.4f}", "avg_precision": "{:.4f}",
    }), use_container_width=True)


# ─── Predict & Explain ───────────────────────────────────────────────────────
elif page == "🔮 Predict & Explain":
    st.title("🔮 Predict & Explain")
    st.markdown("Enter applicant details → get instant credit decision **with SHAP explanation**.")

    # Load a sample row for defaults
    sample_row = df.iloc[0]

    # Input form — use key features
    col1, col2 = st.columns(2)
    user_input = {}

    with col1:
        st.subheader("Financial Details")
        user_input["AMT_INCOME_TOTAL"] = st.number_input("Annual Income", min_value=10000, max_value=5000000, value=200000, step=10000)
        user_input["AMT_CREDIT"] = st.number_input("Credit Amount (Loan)", min_value=10000, max_value=5000000, value=500000, step=10000)
        user_input["AMT_ANNUITY"] = st.number_input("Annual Annuity Payment", min_value=1000, max_value=200000, value=25000, step=1000)
        user_input["AMT_GOODS_PRICE"] = st.number_input("Goods Price", min_value=10000, max_value=5000000, value=450000, step=10000)
        user_input["DAYS_AGE"] = st.number_input("Age (in days, negative)", min_value=-30000, max_value=-5000, value=-15000, step=365)
        user_input["DAYS_EMPLOYMENT"] = st.number_input("Days Employed (negative)", min_value=-20000, max_value=0, value=-3000, step=365)
        user_input["CNT_CHILDREN"] = st.number_input("Number of Children", min_value=0, max_value=20, value=0, step=1)
        user_input["CNT_FAM_MEMBERS"] = st.number_input("Family Members", min_value=1, max_value=20, value=2, step=1)

        # EXT_SOURCE inputs
        for ext in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
            user_input[ext] = st.slider(f"{ext} (credit score)", 0.0, 1.0, 0.5, 0.01)

    with col2:
        st.subheader("Personal Details")
        for cat_feat in CATEGORICAL_FEATURES:
            if cat_feat in df.columns:
                options = sorted(df[cat_feat].dropna().unique().tolist())
                user_input[cat_feat] = st.selectbox(cat_feat.replace("_", " ").title(), options)

    st.markdown("---")

    if st.button("🚀 Evaluate Application", type="primary"):
        with st.spinner("Computing prediction and explanation..."):
            # Build full input row with all features (fill missing with median/mode)
            full_input = {}
            for col in df.columns:
                if col == TARGET_COL:
                    continue
                if col in user_input:
                    full_input[col] = user_input[col]
                elif col in CATEGORICAL_FEATURES:
                    full_input[col] = df[col].mode()[0]
                else:
                    full_input[col] = df[col].median()

            input_df = pd.DataFrame([full_input])

            # Apply target encoding to categoricals
            input_df = target_encoder.transform(input_df, CATEGORICAL_FEATURES)

            # Convert to numpy, fill NaN
            input_array = np.nan_to_num(
                input_df[feature_names].values.astype(np.float32), nan=-999.0
            )

            # Predict with ensemble
            ensemble = models.get("stacked_ensemble", list(models.values())[0])
            prediction = ensemble.predict(input_array)[0]
            probability = ensemble.predict_proba(input_array)[0, 1]

            # Display result
            col_res, col_gauge = st.columns([1, 1])

            with col_res:
                if prediction == 0:
                    st.success("✅ APPROVED — Low Default Risk")
                    st.markdown(f"**Default probability: {probability:.2%}**")
                else:
                    st.error("❌ REJECTED — High Default Risk")
                    st.markdown(f"**Default probability: {probability:.2%}**")

            with col_gauge:
                st.plotly_chart(risk_gauge(probability), use_container_width=True)

            st.markdown("---")

            # SHAP Explanation (using best single model for speed)
            st.subheader("🔍 SHAP Explanation — Why This Decision?")
            st.markdown("Each feature **pushes** the prediction from the base value to the final risk score.")

            try:
                explainer = get_shap_explainer(shap_model, X_train[:1000], feature_names)
                shap_values = compute_shap_values(explainer, input_array)
                base_value = explainer.expected_value
                if isinstance(base_value, (list, np.ndarray)) and len(base_value) == 2:
                    base_value = base_value[1]

                fig, ax = plt.subplots(figsize=(10, 6))
                sv = shap_values[0] if shap_values.ndim > 1 else shap_values
                shap.waterfall_plot(
                    shap.Explanation(
                        values=sv, base_values=base_value,
                        data=input_array[0], feature_names=feature_names,
                    ),
                    max_display=15, show=False,
                )
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

                # Feature contribution table
                st.subheader("📋 Feature Contribution Breakdown")
                contributions = pd.DataFrame({
                    "Feature": feature_names,
                    "SHAP Value": sv,
                    "Impact": ["↑ Increases risk" if v > 0 else "↓ Decreases risk" for v in sv],
                    "Magnitude": np.abs(sv),
                }).sort_values("Magnitude", ascending=False).head(20).reset_index(drop=True)

                st.dataframe(contributions[["Feature", "SHAP Value", "Impact"]].style.format({
                    "SHAP Value": "{:.4f}",
                }), use_container_width=True)

            except Exception as e:
                st.warning(f"SHAP explanation unavailable: {e}")
                st.markdown("The prediction was still computed successfully. SHAP works best with tree models.")


# ─── Model Comparison ────────────────────────────────────────────────────────
elif page == "📈 Model Comparison":
    st.title("📈 Model Comparison")
    st.markdown("Performance comparison across all trained models and ensembles.")

    st.subheader("Performance Metrics")
    display_df = results[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision"]].copy()
    display_df["model"] = display_df["model"].str.replace("_", " ").str.title()
    st.dataframe(display_df.style.format({
        "accuracy": "{:.4f}", "precision": "{:.4f}", "recall": "{:.4f}",
        "f1": "{:.4f}", "roc_auc": "{:.4f}", "avg_precision": "{:.4f}",
    }), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("ROC-AUC Comparison")
        fig = px.bar(results, x="model", y="roc_auc", color="model", range_y=[0.5, 1.0])
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Avg Precision Comparison")
        fig = px.bar(results, x="model", y="avg_precision", color="model")
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)


# ─── Global Explanations ─────────────────────────────────────────────────────
elif page == "🔍 Global Explanations":
    st.title("🔍 Global Explanations")
    st.markdown("Which features matter most across **all** predictions?")

    with st.spinner("Computing SHAP values (this may take a moment)..."):
        importance = global_feature_importance(shap_model, X_train[:1000], X_test[:200], feature_names)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Feature Importance (Mean |SHAP|)")
        fig = px.bar(importance.head(15), x="mean_abs_shap", y="feature",
                     orientation="h", color="mean_abs_shap", color_continuous_scale="Viridis")
        fig.update_layout(height=500, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("SHAP Summary Plot")
        explainer = get_shap_explainer(shap_model, X_train[:1000], feature_names)
        shap_values = compute_shap_values(explainer, X_test[:200])
        fig, ax = plt.subplots(figsize=(8, 6))
        shap.summary_plot(shap_values, X_test[:200], feature_names=feature_names, show=False, max_display=15)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("---")
    st.subheader("Feature Importance Table")
    st.dataframe(importance.head(30).style.format({"mean_abs_shap": "{:.4f}"}), use_container_width=True)


# ─── Fairness Audit ──────────────────────────────────────────────────────────
elif page == "⚖️ Fairness Audit":
    st.title("⚖️ Fairness Audit")
    st.markdown("Detecting bias in model predictions across protected demographic groups.")
    st.markdown("""
    **Metrics:**
    - **Disparate Impact (DI):** ≥ 0.80 is fair (four-fifths rule)
    - **Equal Opportunity Difference:** Close to 0 = fair
    - **Statistical Parity Difference:** Close to 0 = fair
    """)

    # Simple fairness analysis on gender
    st.subheader("Gender-Based Analysis")
    if "GENDER" in df.columns:
        gender_stats = df.groupby("GENDER")[TARGET_COL].agg(["count", "mean"]).rename(columns={"count": "Count", "mean": "Default Rate"})
        st.dataframe(gender_stats.style.format({"Default Rate": "{:.2%}"}), use_container_width=True)

        fig = px.bar(gender_stats.reset_index(), x="GENDER", y="Default Rate",
                     color="GENDER", labels={"GENDER": "Gender", "Default Rate": "Default Rate"})
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Age-Based Analysis")
    if "DAYS_AGE" in df.columns:
        df_temp = df.copy()
        df_temp["AGE_GROUP"] = pd.cut((-df_temp["DAYS_AGE"])/365.25, bins=[0, 25, 35, 45, 55, 100], labels=["<25", "25-35", "35-45", "45-55", "55+"])
        age_stats = df_temp.groupby("AGE_GROUP")[TARGET_COL].agg(["count", "mean"]).rename(columns={"count": "Count", "mean": "Default Rate"})
        st.dataframe(age_stats.style.format({"Default Rate": "{:.2%}"}), use_container_width=True)

        fig = px.bar(age_stats.reset_index(), x="AGE_GROUP", y="Default Rate",
                     color="AGE_GROUP", labels={"AGE_GROUP": "Age Group", "Default Rate": "Default Rate"})
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


# ─── Data Overview ───────────────────────────────────────────────────────────
elif page == "📋 Data Overview":
    st.title("📋 Data Overview")
    st.markdown("Explore the Home Credit Default Risk dataset (215K applicants).")

    st.subheader("Raw Data Sample")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Dataset Summary")
    info = summary_report(df)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Samples", f"{info['n_samples']:,}")
    col2.metric("Features", info["n_features"])
    col3.metric("Numeric", info["n_numeric"])
    col4.metric("Categorical", info["n_categorical"])

    st.subheader("Feature Distributions")
    feature_to_plot = st.selectbox("Select feature", df.columns.tolist())

    if df[feature_to_plot].dtype in ["object", "str"]:
        counts = df[feature_to_plot].value_counts().head(20)
        fig = px.bar(x=counts.index, y=counts.values, labels={"x": feature_to_plot, "y": "Count"})
    else:
        fig = px.histogram(df, x=feature_to_plot, color=TARGET_COL,
                           color_discrete_map={0: "#2ecc71", 1: "#e74c3c"}, nbins=30)
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)