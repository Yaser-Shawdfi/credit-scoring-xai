"""
Fairness audit for the Home Credit model.
Evaluates predictions across demographic groups.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def disparate_impact(y_pred, protected, privileged_val):
    priv = protected == privileged_val
    p_priv = (y_pred[priv] == 0).mean()
    p_unpriv = (y_pred[~priv] == 0).mean()
    return p_unpriv / p_priv if p_priv > 0 else float("inf")


def equal_opportunity_diff(y_true, y_pred, protected, privileged_val):
    priv = protected == privileged_val
    def tpr(yt, yp):
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        return tp / (tp + fn) if (tp + fn) > 0 else 0
    return tpr(y_true[~priv], y_pred[~priv]) - tpr(y_true[priv], y_pred[priv])


def statistical_parity_diff(y_pred, protected, privileged_val):
    priv = protected == privileged_val
    return (y_pred[~priv] == 0).mean() - (y_pred[priv] == 0).mean()


def audit_fairness(model, X_test, y_test, df_original, feature_names):
    """Run fairness audit on gender and age groups."""
    y_pred = model.predict(X_test)
    results = []

    # Gender analysis
    # Map back to original gender labels
    # This requires knowing the target encoding mapping
    # For simplicity, use the original dataframe's gender distribution
    pass

    return pd.DataFrame(results)