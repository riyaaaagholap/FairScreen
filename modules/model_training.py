
"""Machine learning model training and evaluation for FairScreen."""

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

FEATURES = [
    "academic_score",
    "family_income",
    "extracurricular_score",
]

TARGET = "scholarship_outcome"


def _train_and_evaluate(data, model):
    """Train a model and generate applicant-level predictions."""

    required_columns = FEATURES + [
        TARGET,
        "demographic_group",
        "applicant_id",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if data.empty:
        raise ValueError("Training dataset cannot be empty.")

    if data["applicant_id"].isnull().any():
        raise ValueError("Applicant IDs cannot be missing.")

    if data["applicant_id"].duplicated().any():
        raise ValueError("Applicant IDs must be unique.")

    if data[TARGET].nunique() < 2:
        raise ValueError(
            "Training requires both outcome classes (0 and 1)."
        )

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
    }

    applicant_results = data.loc[
        X_test.index,
        ["applicant_id", "demographic_group", TARGET],
    ].copy()

    applicant_results = applicant_results.rename(
        columns={
            TARGET: "actual_outcome",
            "demographic_group": "demographic_group",
        }
    )

    applicant_results["predicted_outcome"] = predictions
    applicant_results["eligibility_probability"] = probabilities

    applicant_results["prediction_label"] = (
        applicant_results["predicted_outcome"]
        .map({1: "Eligible", 0: "Not Eligible"})
    )

    applicant_results["actual_label"] = (
        applicant_results["actual_outcome"]
        .map({1: "Eligible", 0: "Not Eligible"})
    )

    applicant_results["prediction_confidence"] = (
        applicant_results["eligibility_probability"]
        .where(
            applicant_results["predicted_outcome"] == 1,
            1 - applicant_results["eligibility_probability"],
        )
    )

    applicant_results = applicant_results.join(X_test)

    return {
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "groups_test": data.loc[
            X_test.index, "demographic_group"
        ],
        "predictions": predictions,
        "probabilities": probabilities,
        "applicant_results": applicant_results.reset_index(drop=True),
        "metrics": metrics,
    }


def train_model(data):
    """Train and evaluate Logistic Regression."""

    model = LogisticRegression(max_iter=1000)

    return _train_and_evaluate(data, model)


def train_random_forest_model(data):
    """Train and evaluate Random Forest."""

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
    )

    return _train_and_evaluate(data, model)
