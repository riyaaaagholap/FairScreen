
"""SHAP-based individual prediction explanations for FairScreen."""

import numpy as np
import pandas as pd
import shap


FEATURES = [
    "academic_score",
    "family_income",
    "extracurricular_score",
]


def explain_prediction(model, applicant, background_data):
    """Explain one applicant's prediction using SHAP."""

    if not isinstance(applicant, pd.DataFrame) or len(applicant) != 1:
        raise ValueError("Applicant must contain exactly one row.")

    if not isinstance(background_data, pd.DataFrame):
        raise TypeError("Background data must be a DataFrame.")

    if applicant.empty or background_data.empty:
        raise ValueError("Applicant and background data cannot be empty.")

    if list(applicant.columns) != FEATURES:
        raise ValueError(
            "Applicant features are invalid or incorrectly ordered."
        )

    if list(background_data.columns) != FEATURES:
        raise ValueError(
            "Background features are invalid or incorrectly ordered."
        )

    if applicant.isnull().any().any() or background_data.isnull().any().any():
        raise ValueError("Explanation data cannot contain missing values.")

    if hasattr(model, "feature_importances_"):
        explainer = shap.TreeExplainer(model)

    elif hasattr(model, "coef_"):
        background_sample = shap.sample(
            background_data,
            min(100, len(background_data)),
            random_state=42,
        )

        explainer = shap.LinearExplainer(
            model,
            background_sample,
        )

    else:
        raise TypeError("Unsupported model type.")

    shap_values = explainer.shap_values(applicant)

    if isinstance(shap_values, list):
        shap_values = shap_values[-1]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[0, :, -1]
    elif shap_values.ndim == 2:
        shap_values = shap_values[0]

    if len(shap_values) != len(FEATURES):
        raise ValueError("Unexpected SHAP output dimensions.")

    contributions = pd.DataFrame({
        "feature": FEATURES,
        "value": applicant.iloc[0].values,
        "contribution": shap_values,
    })

    contributions["direction"] = np.where(
        contributions["contribution"] >= 0,
        "Positive",
        "Negative",
    )

    return contributions.sort_values(
        by="contribution",
        key=lambda values: values.abs(),
        ascending=False,
    ).reset_index(drop=True)
