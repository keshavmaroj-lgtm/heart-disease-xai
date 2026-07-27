"""
explain_utils.py
-----------------
SHAP-based explanations for the trained models.

We explain the XGBoost component directly with shap.TreeExplainer (fast,
exact for tree ensembles). Explaining the XGBoost half of the hybrid vote
is a reasonable proxy for the hybrid's behavior and is far faster than
model-agnostic SHAP on the VotingClassifier itself; if you need the exact
combined-model attribution, swap in shap.KernelExplainer on `hybrid`
(much slower).
"""

import numpy as np
import pandas as pd
import shap

from data import FEATURE_COLUMNS, FEATURE_DESCRIPTIONS


def get_explainer(xgb_model):
    return shap.TreeExplainer(xgb_model)


def explain_instance(explainer, X_row_scaled: pd.DataFrame):
    """Return SHAP values (1D array aligned with FEATURE_COLUMNS) and the
    explainer's expected (base) value, for a single-row scaled DataFrame."""
    shap_values = explainer.shap_values(X_row_scaled)
    if isinstance(shap_values, list):  # older shap API returns [class0, class1]
        shap_values = shap_values[1]
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = base_value[1] if len(np.atleast_1d(base_value)) > 1 else base_value[0]
    return np.array(shap_values).flatten(), float(base_value)


def top_contributors(shap_values, raw_row: pd.Series, n=5):
    """Return a DataFrame of the n features that pushed the prediction
    most toward 'disease' and most toward 'no disease', in plain terms."""
    df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "description": [FEATURE_DESCRIPTIONS[f] for f in FEATURE_COLUMNS],
        "patient_value": [raw_row[f] for f in FEATURE_COLUMNS],
        "shap_value": shap_values,
    })
    df["direction"] = np.where(df["shap_value"] > 0, "increases risk", "decreases risk")
    df["abs_impact"] = df["shap_value"].abs()
    return df.sort_values("abs_impact", ascending=False).head(n).drop(columns="abs_impact")


def explanation_sentence(top_df: pd.DataFrame) -> str:
    """Turn the top contributors table into a short human-readable summary."""
    parts = []
    for _, row in top_df.iterrows():
        parts.append(f"{row['description']} (value: {row['patient_value']}) {row['direction']}")
    return "The prediction was mainly driven by: " + "; ".join(parts) + "."
