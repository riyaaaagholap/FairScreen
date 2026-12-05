
"""Group-wise fairness evaluation for FairScreen."""

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
)


def calculate_group_metrics(y_true, y_pred, groups):
    """Calculate classification metrics separately for each group."""

    if y_true is None or y_pred is None or groups is None:
        raise ValueError("Audit inputs cannot be None.")

    y_true = list(y_true)
    y_pred = list(y_pred)
    groups = list(groups)

    if not (len(y_true) == len(y_pred) == len(groups)):
        raise ValueError(
            "Actual values, predictions and groups must have equal lengths."
        )

    if not y_true:
        raise ValueError("Audit data cannot be empty.")

    audit_data = pd.DataFrame({
        "actual": y_true,
        "predicted": y_pred,
        "group": groups,
    })

    if audit_data.isnull().any().any():
        raise ValueError("Audit data cannot contain missing values.")

    if not audit_data["actual"].isin([0, 1]).all():
        raise ValueError("Actual outcomes must be 0 or 1.")

    if not audit_data["predicted"].isin([0, 1]).all():
        raise ValueError("Predictions must be 0 or 1.")

    group_values = audit_data["group"].astype("string").str.strip()

    if group_values.eq("").any():
        raise ValueError("Demographic groups cannot be blank.")

    audit_data["group"] = group_values

    results = []

    for group in sorted(audit_data["group"].unique()):
        group_data = audit_data[audit_data["group"] == group]

        actual = group_data["actual"]
        predicted = group_data["predicted"]

        results.append({
            "group": group,
            "applicants": len(group_data),
            "accuracy": accuracy_score(actual, predicted),
            "precision": precision_score(
                actual, predicted, zero_division=0
            ),
            "recall": recall_score(
                actual, predicted, zero_division=0
            ),
            "selection_rate": predicted.mean(),
        })

    return pd.DataFrame(results)
