"""Customer churn model trained on data/telco_customer_churn.csv.

Run `python model.py` to print its cross-validated scores.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = Path(__file__).parent / "data" / "telco_customer_churn.csv"
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(DATA_FILE)
    # TotalCharges is blank for customers in their first month, who have not been billed.
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)
    return data[NUMERIC + CATEGORICAL], (data["Churn"] == "Yes").astype(int)


def build_model() -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("classifier", LogisticRegression(max_iter=2000))])


def train_model() -> Pipeline:
    return build_model().fit(*load_data())


def evaluate() -> dict[str, float]:
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = ["accuracy", "precision", "recall", "roc_auc"]
    result = cross_validate(build_model(), *load_data(), cv=folds, scoring=scores)
    return {name: float(result[f"test_{name}"].mean()) for name in scores}


if __name__ == "__main__":
    for name, value in evaluate().items():
        print(f"{name}: {value:.3f}")
