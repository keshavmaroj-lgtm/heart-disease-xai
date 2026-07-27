# Explainable Heart Disease Risk Prediction

A hybrid ML system (Random Forest + XGBoost, combined via soft voting) that
predicts heart disease risk from patient data, with **SHAP** explanations
so predictions aren't a black box.

## Project structure

```
heart_disease_xai/
├── data.py            # Loads data/heart.csv, or generates a synthetic
│                       # dataset with the same schema if none is provided
├── train.py            # Trains RF, XGBoost, and the hybrid voting model;
│                       # saves everything to model/
├── explain_utils.py    # SHAP explanation helpers
├── app.py               # Streamlit web app (prediction + explanation)
├── requirements.txt
└── data/, model/        # created automatically
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Use the real dataset (recommended)

The pipeline runs out of the box on a **synthetic** dataset so you can test
it immediately, but for a real project you should use the actual UCI
Cleveland Heart Disease dataset:

- **Kaggle**: download `heart.csv` from
  https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
  and place it at `data/heart.csv` (same 13 feature + target columns —
  see the docstring at the top of `data.py`).
- **ucimlrepo package**:
  ```bash
  pip install ucimlrepo
  python -c "
  from ucimlrepo import fetch_ucirepo
  import pandas as pd, os
  ds = fetch_ucirepo(id=45)
  df = pd.concat([ds.data.features, ds.data.targets], axis=1)
  os.makedirs('data', exist_ok=True)
  df.to_csv('data/heart.csv', index=False)
  "
  ```

If `data/heart.csv` already exists, `data.py` will use it automatically
instead of generating synthetic data.

## Train the model

```bash
python train.py
```

This prints accuracy / precision / recall / F1 / ROC-AUC for the Random
Forest, XGBoost, and hybrid models, and saves the fitted models + scaler
to `model/`.

## Run the app

```bash
streamlit run app.py
```

Fill in the patient fields on the left and right, click **Predict risk**,
and you'll get:
- A risk prediction with probability
- A SHAP bar chart showing which factors pushed the prediction up (red)
  or down (green)
- A plain-language sentence summarizing the top contributing factors

## Notes on the "hybrid" model

`train.py` builds a `VotingClassifier(estimators=[rf, xgboost], voting="soft")`,
which averages the predicted probabilities of both base models. This
typically gives more stable predictions than either model alone. SHAP
explanations are computed on the XGBoost component (via `TreeExplainer`,
which is fast and exact for tree ensembles) as a proxy for the hybrid's
reasoning — see the docstring in `explain_utils.py` for the tradeoffs and
how to explain the exact hybrid prediction instead (slower, via
`KernelExplainer`).

## Disclaimer

This is an educational / portfolio project. It is **not** a medical device
and must not be used for real clinical decisions.
