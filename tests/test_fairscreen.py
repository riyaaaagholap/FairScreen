
"""Automated tests for the FairScreen application."""

import pandas as pd
import pytest

from modules.data_handler import validate_dataset, load_dataset
from modules.model_training import train_model, train_random_forest_model, FEATURES
from modules.explainability import explain_prediction
from modules.mitigation import train_balanced_model
from modules.fairness_audit import calculate_group_metrics
from modules.report_generator import generate_fairness_report


@pytest.fixture
def valid_dataset():
    """Create a valid sample dataset with enough records for training."""
    return pd.DataFrame({
        "applicant_id": [f"A{i:03d}" for i in range(100)],
        "academic_score": [60 + (i % 40) for i in range(100)],
        "family_income": [30000 + (i * 500) for i in range(100)],
        "extracurricular_score": [40 + (i % 60) for i in range(100)],
        "demographic_group": [
            "Group A" if i % 2 == 0 else "Group B"
            for i in range(100)
        ],
        "scholarship_outcome": [
            1 if i % 3 != 0 else 0
            for i in range(100)
        ],
    })


# --------------------------------------------------
# DATASET VALIDATION TESTS
# --------------------------------------------------

def test_typical_input(valid_dataset):
    assert validate_dataset(valid_dataset) is True


@pytest.mark.parametrize(
    "column, values",
    [
        ("academic_score", [0, 100]),
        ("extracurricular_score", [0, 100]),
        ("family_income", [0, 100000]),
    ],
)
def test_numeric_boundaries(valid_dataset, column, values):
    for index, value in enumerate(values):
        data = valid_dataset.copy()
        data.loc[index, column] = value
        assert validate_dataset(data) is True


@pytest.mark.parametrize(
    "column, invalid_value",
    [
        ("academic_score", 101),
        ("academic_score", -1),
        ("extracurricular_score", 101),
        ("extracurricular_score", -1),
        ("family_income", -1),
        ("scholarship_outcome", 2),
    ],
)
def test_invalid_numeric_values(valid_dataset, column, invalid_value):
    data = valid_dataset.copy()
    data.loc[0, column] = invalid_value

    with pytest.raises(ValueError):
        validate_dataset(data)


def test_missing_column(valid_dataset):
    data = valid_dataset.drop(columns=["academic_score"])

    with pytest.raises(ValueError):
        validate_dataset(data)


def test_missing_values(valid_dataset):
    data = valid_dataset.copy()
    data.loc[0, "academic_score"] = None

    with pytest.raises(ValueError):
        validate_dataset(data)


def test_duplicate_ids(valid_dataset):
    data = valid_dataset.copy()
    data.loc[1, "applicant_id"] = data.loc[0, "applicant_id"]

    with pytest.raises(ValueError):
        validate_dataset(data)


def test_single_group(valid_dataset):
    data = valid_dataset.copy()
    data["demographic_group"] = "Group A"

    with pytest.raises(ValueError):
        validate_dataset(data)


def test_empty_dataset(valid_dataset):
    data = valid_dataset.iloc[0:0]

    with pytest.raises(ValueError):
        validate_dataset(data)


def test_blank_group(valid_dataset):
    data = valid_dataset.copy()
    data.loc[0, "demographic_group"] = " "

    with pytest.raises(ValueError):
        validate_dataset(data)


def test_blank_applicant_id(valid_dataset):
    data = valid_dataset.copy()
    data.loc[0, "applicant_id"] = " "

    with pytest.raises(ValueError):
        validate_dataset(data)


# --------------------------------------------------
# DATASET LOADING TESTS
# --------------------------------------------------

def test_load_valid_dataset(tmp_path, valid_dataset):
    file_path = tmp_path / "applicants.csv"
    valid_dataset.to_csv(file_path, index=False)

    loaded_data = load_dataset(file_path)

    assert len(loaded_data) == 100
    assert list(loaded_data.columns) == list(valid_dataset.columns)


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_load_non_csv_file(tmp_path):
    file_path = tmp_path / "applicants.txt"
    file_path.write_text("sample data")

    with pytest.raises(ValueError):
        load_dataset(file_path)


# --------------------------------------------------
# MODEL TRAINING TESTS
# --------------------------------------------------

def test_baseline_model_training(valid_dataset):
    result = train_model(valid_dataset)

    assert "model" in result
    assert "metrics" in result
    assert len(result["predictions"]) == len(result["y_test"])
    assert 0 <= result["metrics"]["accuracy"] <= 1


def test_model_rejects_empty_dataset(valid_dataset):
    with pytest.raises(ValueError):
        train_model(valid_dataset.iloc[0:0])


def test_model_rejects_single_outcome(valid_dataset):
    data = valid_dataset.copy()
    data["scholarship_outcome"] = 1

    with pytest.raises(ValueError):
        train_model(data)


# --------------------------------------------------
# FAIRNESS AUDIT TESTS
# --------------------------------------------------

def test_fairness_metrics():
    actual = [1, 0, 1, 0]
    predicted = [1, 0, 0, 0]
    groups = ["Group A", "Group A", "Group B", "Group B"]

    result = calculate_group_metrics(actual, predicted, groups)

    assert len(result) == 2
    assert set(result["group"]) == {"Group A", "Group B"}

    for column in [
        "accuracy", "precision", "recall", "selection_rate"
    ]:
        assert result[column].between(0, 1).all()


def test_fairness_audit_rejects_empty_data():
    with pytest.raises(ValueError):
        calculate_group_metrics([], [], [])


def test_fairness_audit_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        calculate_group_metrics(
            [1, 0], [1], ["Group A", "Group B"]
        )


def test_fairness_audit_rejects_invalid_predictions():
    with pytest.raises(ValueError):
        calculate_group_metrics(
            [1, 0], [2, 0], ["Group A", "Group B"]
        )


# --------------------------------------------------
# MITIGATION TESTS
# --------------------------------------------------

def test_balanced_model_training(valid_dataset):
    result = train_balanced_model(valid_dataset)

    assert "model" in result
    assert "metrics" in result
    assert len(result["predictions"]) == len(result["y_test"])
    assert 0 <= result["metrics"]["accuracy"] <= 1


def test_mitigation_rejects_empty_dataset(valid_dataset):
    with pytest.raises(ValueError):
        train_balanced_model(valid_dataset.iloc[0:0])


# --------------------------------------------------
# PDF REPORT TEST
# --------------------------------------------------

def test_pdf_report_generation(tmp_path, valid_dataset):
    baseline = train_model(valid_dataset)
    balanced = train_balanced_model(valid_dataset)

    report_path = tmp_path / "test_fairness_report.pdf"

    generated_path = generate_fairness_report(
        baseline,
        balanced,
        valid_dataset,
        output_path=report_path,
    )

    assert generated_path is not None
    assert report_path.exists()
    assert report_path.stat().st_size > 0


# --------------------------------------------------
# FAIRNESS INTELLIGENCE ENGINE TESTS
# --------------------------------------------------

def test_generate_group_insights():
    import pandas as pd
    from modules.intelligence_engine import generate_group_insights

    baseline = pd.DataFrame({
        "group": ["Group A", "Group B"],
        "accuracy": [0.80, 0.90],
        "precision": [0.70, 0.90],
        "recall": [0.60, 0.80],
        "selection_rate": [0.40, 0.50],
    })

    balanced = pd.DataFrame({
        "group": ["Group A", "Group B"],
        "accuracy": [0.85, 0.90],
        "precision": [0.80, 0.85],
        "recall": [0.70, 0.80],
        "selection_rate": [0.45, 0.50],
    })

    result = generate_group_insights(baseline, balanced)

    assert len(result["observations"]) == 4
    assert len(result["mitigation_comparison"]) == 4
    assert len(result["recommendations"]) == 6
    assert result["baseline_gaps"]["accuracy"] == pytest.approx(0.10)
    assert result["balanced_gaps"]["accuracy"] == pytest.approx(0.05)


def test_group_insights_reject_missing_columns():
    import pandas as pd
    from modules.intelligence_engine import generate_group_insights

    invalid = pd.DataFrame({
        "group": ["A", "B"],
        "accuracy": [0.8, 0.9],
    })

    with pytest.raises(ValueError):
        generate_group_insights(invalid, invalid)


def test_group_insights_reject_different_groups():
    import pandas as pd
    from modules.intelligence_engine import generate_group_insights

    baseline = pd.DataFrame({
        "group": ["A", "B"],
        "accuracy": [0.8, 0.9],
        "precision": [0.7, 0.8],
        "recall": [0.6, 0.7],
        "selection_rate": [0.4, 0.5],
    })

    balanced = baseline.copy()
    balanced["group"] = ["A", "C"]

    with pytest.raises(ValueError):
        generate_group_insights(baseline, balanced)


def test_applicant_explanation_generation():
    import pandas as pd
    from modules.intelligence_engine import generate_applicant_explanation

    explanations = pd.DataFrame({
        "feature": ["academic_score", "family_income", "extracurricular_score"],
        "value": [85, 30000, 70],
        "contribution": [0.2, -0.4, 0.1],
        "direction": ["positive", "negative", "positive"],
    })

    result = generate_applicant_explanation(explanations)

    assert len(result) == 3
    assert "Family Income" in result[0]
    assert "away from eligibility" in result[0]


def test_applicant_explanation_respects_max_features():
    import pandas as pd
    from modules.intelligence_engine import generate_applicant_explanation

    explanations = pd.DataFrame({
        "feature": ["academic_score", "family_income"],
        "value": [85, 30000],
        "contribution": [0.2, -0.4],
        "direction": ["positive", "negative"],
    })

    result = generate_applicant_explanation(
        explanations,
        max_features=1,
    )

    assert len(result) == 1


def test_applicant_explanation_rejects_invalid_direction():
    import pandas as pd
    from modules.intelligence_engine import generate_applicant_explanation

    explanations = pd.DataFrame({
        "feature": ["academic_score"],
        "value": [85],
        "contribution": [0.2],
        "direction": ["unknown"],
    })

    with pytest.raises(ValueError):
        generate_applicant_explanation(explanations)


def test_responsible_ai_recommendations():
    from modules.intelligence_engine import generate_responsible_ai_recommendations

    recommendations = generate_responsible_ai_recommendations()

    assert len(recommendations) == 6
    assert all(isinstance(item, str) for item in recommendations)


# ---------------- SHAP EXPLAINABILITY TESTS ----------------

def test_logistic_regression_explanation(valid_dataset):
    result = train_model(valid_dataset)
    applicant = result["X_test"].iloc[[0]][FEATURES]
    background = result["X_test"][FEATURES]

    explanation = explain_prediction(result["model"], applicant, background)

    assert len(explanation) == len(FEATURES)
    assert set(explanation.columns) == {
        "feature", "value", "contribution", "direction"
    }


def test_random_forest_explanation(valid_dataset):
    result = train_random_forest_model(valid_dataset)
    applicant = result["X_test"].iloc[[0]][FEATURES]
    background = result["X_test"][FEATURES]

    explanation = explain_prediction(result["model"], applicant, background)

    assert len(explanation) == len(FEATURES)


def test_multiple_applicant_rows_rejected(valid_dataset):
    result = train_model(valid_dataset)
    applicants = result["X_test"].iloc[:2][FEATURES]
    background = result["X_test"][FEATURES]

    with pytest.raises(ValueError):
        explain_prediction(result["model"], applicants, background)


def test_invalid_feature_columns_rejected(valid_dataset):
    result = train_model(valid_dataset)
    applicant = result["X_test"].iloc[[0]][FEATURES].iloc[:, ::-1]
    background = result["X_test"][FEATURES]

    with pytest.raises(ValueError):
        explain_prediction(result["model"], applicant, background)


def test_missing_explanation_values_rejected(valid_dataset):
    result = train_model(valid_dataset)
    applicant = result["X_test"].iloc[[0]][FEATURES].copy()
    applicant.iloc[0, 0] = float("nan")
    background = result["X_test"][FEATURES]

    with pytest.raises(ValueError):
        explain_prediction(result["model"], applicant, background)


def test_empty_background_rejected(valid_dataset):
    result = train_model(valid_dataset)
    applicant = result["X_test"].iloc[[0]][FEATURES]
    background = result["X_test"][FEATURES].iloc[0:0]

    with pytest.raises(ValueError):
        explain_prediction(result["model"], applicant, background)


def test_unsupported_explanation_model_rejected(valid_dataset):
    result = train_model(valid_dataset)
    applicant = result["X_test"].iloc[[0]][FEATURES]
    background = result["X_test"][FEATURES]

    with pytest.raises(TypeError):
        explain_prediction(object(), applicant, background)
