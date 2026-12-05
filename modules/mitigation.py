
"""Training-data balancing and mitigation for FairScreen."""

import numpy as np

from imblearn.over_sampling import RandomOverSampler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from modules.model_training import FEATURES, TARGET


def train_balanced_model(data):
    """Train a model after balancing group-outcome combinations."""

    required_columns = FEATURES + [TARGET, "demographic_group"]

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

    if data[TARGET].nunique() < 2:
        raise ValueError(
            "Training requires both outcome classes (0 and 1)."
        )

    X = data[FEATURES]
    y = data[TARGET]
    groups = data["demographic_group"]

    train_indices, test_indices = train_test_split(
        np.arange(len(data)),
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    X_train = X.iloc[train_indices]
    y_train = y.iloc[train_indices]
    groups_train = groups.iloc[train_indices]

    X_test = X.iloc[test_indices]
    y_test = y.iloc[test_indices]

    combined_labels = (
        groups_train.astype(str) + "_" + y_train.astype(str)
    )

    sampler = RandomOverSampler(
        sampling_strategy="not majority",
        random_state=42,
    )

    X_balanced, _ = sampler.fit_resample(
        X_train, combined_labels
    )

    y_balanced = y_train.iloc[sampler.sample_indices_]

    model = LogisticRegression(max_iter=1000)
    model.fit(X_balanced, y_balanced)

    predictions = model.predict(X_test)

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

    return {
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "groups_test": groups.iloc[test_indices],
        "predictions": predictions,
        "metrics": metrics,
    }
