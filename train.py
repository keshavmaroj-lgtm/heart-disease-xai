"""
train.py
--------
Trains a hybrid ML model (Random Forest + XGBoost combined via soft voting)
to predict heart disease risk, evaluates it, and saves the fitted pipeline
plus a held-out test set for later use by the Streamlit app.

Run:
    python train.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report,
)
from xgboost import XGBClassifier

from data import load_data, FEATURE_COLUMNS, TARGET_COLUMN

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
os.makedirs(MODEL_DIR, exist_ok=True)


def build_hybrid_model(random_state=42):
    """Hybrid model: Random Forest + XGBoost combined with soft voting.
    Soft voting averages predicted probabilities from both models, which
    tends to be more robust than either model alone and still lets SHAP
    explain each base learner directly."""
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=3,
        random_state=random_state, n_jobs=-1,
    )
    xgb = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        eval_metric="logloss", random_state=random_state, n_jobs=-1,
    )
    hybrid = VotingClassifier(
        estimators=[("random_forest", rf), ("xgboost", xgb)],
        voting="soft",
    )
    return hybrid, rf, xgb


def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        print(f"{k:>10}: {v:.3f}")
    print(confusion_matrix(y_test, y_pred))
    return metrics


def main():
    df = load_data()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=FEATURE_COLUMNS, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=FEATURE_COLUMNS, index=X_test.index
    )

    hybrid, rf, xgb = build_hybrid_model()
    hybrid.fit(X_train_scaled, y_train)

    # Also fit standalone copies so the app can offer per-model explanations
    rf.fit(X_train_scaled, y_train)
    xgb.fit(X_train_scaled, y_train)

    evaluate("Random Forest (standalone)", rf, X_test_scaled, y_test)
    evaluate("XGBoost (standalone)", xgb, X_test_scaled, y_test)
    hybrid_metrics = evaluate("Hybrid (RF + XGBoost, soft voting)", hybrid, X_test_scaled, y_test)

    print("\nClassification report (hybrid model):")
    print(classification_report(y_test, hybrid.predict(X_test_scaled)))

    joblib.dump(hybrid, os.path.join(MODEL_DIR, "hybrid_model.joblib"))
    joblib.dump(rf, os.path.join(MODEL_DIR, "rf_model.joblib"))
    joblib.dump(xgb, os.path.join(MODEL_DIR, "xgb_model.joblib"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    X_test.to_csv(os.path.join(MODEL_DIR, "X_test_raw.csv"), index=False)
    X_test_scaled.to_csv(os.path.join(MODEL_DIR, "X_test_scaled.csv"), index=False)
    y_test.to_csv(os.path.join(MODEL_DIR, "y_test.csv"), index=False)

    print(f"\nSaved hybrid model + scaler to {MODEL_DIR}/")
    print(f"Hybrid test accuracy: {hybrid_metrics['accuracy']:.3f}, "
          f"ROC-AUC: {hybrid_metrics['roc_auc']:.3f}")


if __name__ == "__main__":
    main()
