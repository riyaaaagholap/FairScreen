"""FairScreen - Rule-based Fairness Intelligence Engine."""

import pandas as pd


METRICS = [
    "accuracy",
    "precision",
    "recall",
    "selection_rate",
]


def _validate_audit(audit, name):
    """Validate a group-wise fairness audit DataFrame."""

    if not isinstance(audit, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")

    required = ["group", *METRICS]

    missing = [
        column for column in required
        if column not in audit.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )

    if audit.empty or audit["group"].isnull().any():
        raise ValueError(f"{name} cannot be empty or contain missing groups.")

    if audit["group"].duplicated().any():
        raise ValueError(f"{name} contains duplicate groups.")

    for metric in METRICS:
        values = pd.to_numeric(audit[metric], errors="coerce")

        if values.isnull().any():
            raise ValueError(
                f"{name} contains invalid values in {metric}."
            )

        if not values.between(0, 1).all():
            raise ValueError(
                f"{name}: {metric} values must be between 0 and 1."
            )


def _calculate_gap(audit, metric):
    """Find the highest and lowest group values for a metric."""

    highest = audit.loc[audit[metric].idxmax()]
    lowest = audit.loc[audit[metric].idxmin()]

    return {
        "gap": float(highest[metric] - lowest[metric]),
        "highest_group": str(highest["group"]),
        "lowest_group": str(lowest["group"]),
        "highest_value": float(highest[metric]),
        "lowest_value": float(lowest[metric]),
    }


def generate_group_insights(baseline_audit, balanced_audit):
    """Generate group fairness observations and mitigation insights."""

    _validate_audit(baseline_audit, "Baseline audit")
    _validate_audit(balanced_audit, "Balanced audit")

    if set(baseline_audit["group"]) != set(balanced_audit["group"]):
        raise ValueError(
            "Baseline and balanced audits must contain the same groups."
        )

    baseline = baseline_audit.set_index("group")
    balanced = balanced_audit.set_index("group")

    observations = []
    mitigation_comparison = []

    gaps = {}

    for metric in METRICS:

        before = _calculate_gap(
            baseline_audit,
            metric,
        )

        after = _calculate_gap(
            balanced_audit,
            metric,
        )

        gaps[metric] = after["gap"]

        observations.append(
            f"{metric.replace('_', ' ').title()}: "
            f"{before['highest_group']} has the highest value "
            f"({before['highest_value']:.1%}), while "
            f"{before['lowest_group']} has the lowest "
            f"({before['lowest_value']:.1%}). "
            f"The baseline gap is {before['gap']:.1%}."
        )

        change = after["gap"] - before["gap"]

        if change < -0.000001:
            result = "improved"
        elif change > 0.000001:
            result = "worsened"
        else:
            result = "remained approximately unchanged"

        mitigation_comparison.append(
            f"{metric.replace('_', ' ').title()}: "
            f"gap changed from {before['gap']:.1%} to "
            f"{after['gap']:.1%}. The disparity {result} "
            f"by {abs(change):.1%}."
        )

    recommendations = [
        "Accuracy: Examine group-wise errors and sample sizes "
        "to understand differences in overall correctness.",

        "Precision: Review false-positive rates to understand "
        "whether predicted eligible applicants are incorrectly classified.",

        "Recall: Review false-negative rates to identify potentially "
        "eligible applicants the model misses.",

        "Selection rate: Investigate differences in predicted "
        "selection rates alongside relevant qualification criteria. "
        "Equal selection rates alone do not establish fairness.",

        "Validation: Repeat the audit on representative real-world "
        "data before drawing conclusions about actual decisions.",

        "Human oversight: Keep scholarship decisions subject to "
        "qualified human review rather than relying solely on predictions.",
    ]

    return {
        "observations": observations,
        "mitigation_comparison": mitigation_comparison,
        "recommendations": recommendations,
        "baseline_gaps": {
            metric: _calculate_gap(baseline_audit, metric)["gap"]
            for metric in METRICS
        },
        "balanced_gaps": gaps,
    }


def generate_applicant_explanation(
    explanations,
    max_features=3,
):
    """Convert SHAP contributions into readable explanations."""

    if not isinstance(explanations, pd.DataFrame):
        raise TypeError("Explanations must be a pandas DataFrame.")

    required = [
        "feature",
        "value",
        "contribution",
        "direction",
    ]

    missing = [
        column for column in required
        if column not in explanations.columns
    ]

    if missing:
        raise ValueError(
            f"Explanation data is missing columns: {missing}"
        )

    if explanations.empty:
        raise ValueError("Explanation data cannot be empty.")

    if not isinstance(max_features, int) or max_features < 1:
        raise ValueError("max_features must be a positive integer.")

    contributions = explanations.copy()

    contributions["contribution"] = pd.to_numeric(
        contributions["contribution"],
        errors="coerce",
    )

    if contributions["contribution"].isnull().any():
        raise ValueError("SHAP contributions must be numeric.")

    contributions = contributions.sort_values(
        by="contribution",
        key=lambda values: values.abs(),
        ascending=False,
    )

    messages = []

    for _, row in contributions.head(max_features).iterrows():

        feature = str(row["feature"]).replace("_", " ")
        direction = str(row["direction"]).lower()
        contribution = float(row["contribution"])

        if direction not in ["positive", "negative"]:
            raise ValueError(
                f"Invalid contribution direction: {direction}"
            )

        effect = (
            "pushed the model output toward eligibility"
            if direction == "positive"
            else "pushed the model output away from eligibility"
        )

        messages.append(
            f"{feature.title()} contributed {direction}ly "
            f"({contribution:+.5f}) and {effect}."
        )

    return messages


def generate_responsible_ai_recommendations():
    """Return general responsible AI recommendations for FairScreen."""

    return [
        "Conduct regular fairness audits across demographic groups.",

        "Monitor accuracy, precision, recall and selection rates separately.",

        "Investigate false positives and false negatives before "
        "changing model thresholds.",

        "Document model limitations, training data and mitigation methods.",

        "Require human review for consequential scholarship decisions.",

        "Test the model on representative real-world data before deployment.",
    ]
