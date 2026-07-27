"""
data.py
-------
Loads the heart disease dataset used for training.

By default this looks for `data/heart.csv` (13 features + target, in the
standard UCI Cleveland Heart Disease format). If that file isn't found,
it generates a synthetic dataset with the same columns and realistic
statistical relationships, so the rest of the pipeline runs out of the box.

To use the REAL UCI dataset instead of synthetic data:
    Option A (Kaggle): download "heart.csv" from
        https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
        and place it at data/heart.csv
    Option B (ucimlrepo package):
        pip install ucimlrepo
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=45)  # Heart Disease
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        df.to_csv("data/heart.csv", index=False)

Columns (standard UCI schema):
    age      - age in years
    sex      - 1 = male, 0 = female
    cp       - chest pain type (0-3)
    trestbps - resting blood pressure (mm Hg)
    chol     - serum cholesterol (mg/dl)
    fbs      - fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
    restecg  - resting ECG results (0-2)
    thalach  - maximum heart rate achieved
    exang    - exercise induced angina (1 = yes, 0 = no)
    oldpeak  - ST depression induced by exercise relative to rest
    slope    - slope of the peak exercise ST segment (0-2)
    ca       - number of major vessels colored by fluoroscopy (0-4)
    thal     - thalassemia (0-3)
    target   - 1 = heart disease present, 0 = absent
"""

import os
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET_COLUMN = "target"

FEATURE_DESCRIPTIONS = {
    "age": "Age (years)",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (0-3, higher = more atypical/asymptomatic)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = yes, 0 = no)",
    "restecg": "Resting ECG results (0-2)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise induced angina (1 = yes, 0 = no)",
    "oldpeak": "ST depression induced by exercise",
    "slope": "Slope of peak exercise ST segment (0-2)",
    "ca": "Number of major vessels colored by fluoroscopy (0-4)",
    "thal": "Thalassemia (0 = normal, 1 = fixed defect, 2 = reversible defect, 3 = other)",
}

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "heart.csv")


def _generate_synthetic(n=1000, seed=42):
    """Generate a synthetic dataset that mimics realistic heart-disease
    risk relationships, so the pipeline is runnable without downloading
    anything. Swap this out for the real UCI dataset for real analysis."""
    rng = np.random.default_rng(seed)

    age = rng.normal(54, 9, n).clip(29, 77).round().astype(int)
    sex = rng.binomial(1, 0.68, n)
    cp = rng.choice([0, 1, 2, 3], n, p=[0.47, 0.17, 0.28, 0.08])
    trestbps = (rng.normal(131, 17, n) + (age - 54) * 0.4).clip(94, 200).round().astype(int)
    chol = (rng.normal(246, 51, n) + (age - 54) * 0.8).clip(126, 564).round().astype(int)
    fbs = rng.binomial(1, 0.15, n)
    restecg = rng.choice([0, 1, 2], n, p=[0.50, 0.48, 0.02])
    exang = rng.binomial(1, 0.33, n)

    # Risk score drives thalach/oldpeak/target so relationships are learnable
    risk = (
        0.035 * (age - 54)
        + 0.6 * sex
        + 0.5 * (cp == 0)
        + 0.01 * (trestbps - 131)
        + 0.004 * (chol - 246)
        + 0.4 * fbs
        + 0.8 * exang
        + rng.normal(0, 1, n)
    )

    thalach = (168 - 6 * risk + rng.normal(0, 12, n)).clip(71, 202).round().astype(int)
    oldpeak = (1.0 + 0.5 * risk + rng.exponential(0.6, n)).clip(0, 6.2).round(1)
    slope = np.where(oldpeak > 2, rng.choice([0, 1], n), rng.choice([1, 2], n, p=[0.4, 0.6]))
    ca = rng.choice([0, 1, 2, 3, 4], n, p=[0.58, 0.22, 0.12, 0.06, 0.02])
    thal = rng.choice([0, 1, 2, 3], n, p=[0.05, 0.06, 0.55, 0.34])

    risk_total = risk + 0.3 * ca + 0.3 * (thal == 2) + 0.2 * (slope == 0)
    prob = 1 / (1 + np.exp(-1.1 * (risk_total - risk_total.mean())))
    target = rng.binomial(1, prob)

    df = pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        "target": target,
    })
    return df


def load_data():
    """Return the heart disease DataFrame, generating a synthetic version
    on first run if no real dataset has been provided."""
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna()
        return df

    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    df = _generate_synthetic()
    df.to_csv(DATA_PATH, index=False)
    print(f"No dataset found at {DATA_PATH} — generated a synthetic one "
          f"instead ({len(df)} rows). See data.py docstring to plug in the "
          f"real UCI dataset.")
    return df


if __name__ == "__main__":
    d = load_data()
    print(d.head())
    print(d["target"].value_counts())
