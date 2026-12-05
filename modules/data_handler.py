
"""Data loading and validation utilities for FairScreen."""

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "applicant_id",
    "academic_score",
    "family_income",
    "extracurricular_score",
    "demographic_group",
    "scholarship_outcome",
}


def load_dataset(file_path):
    """Load a CSV dataset and validate its structure."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")

    data = pd.read_csv(path)
    validate_dataset(data)

    return data


def validate_dataset(data):
    """Check required columns and validate applicant records."""

    if not isinstance(data, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Dataset is empty.")

    missing_columns = REQUIRED_COLUMNS - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if data[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    # Reject blank or whitespace-only text values.
    groups = data["demographic_group"].map(
        lambda value: str(value).strip()
    )

    if groups.eq("").any():
        raise ValueError("Demographic groups cannot be blank.")

    applicant_ids = data["applicant_id"].map(
        lambda value: str(value).strip()
    )

    if applicant_ids.eq("").any():
        raise ValueError("Applicant IDs cannot be blank.")

    if applicant_ids.duplicated().any():
        raise ValueError("Applicant IDs must be unique.")

    numeric_columns = [
        "academic_score",
        "family_income",
        "extracurricular_score",
        "scholarship_outcome",
    ]

    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise ValueError(f"{column} must contain numeric values.")

    for column in ["academic_score", "extracurricular_score"]:
        if not data[column].between(0, 100).all():
            raise ValueError(f"{column} must be between 0 and 100.")

    if (data["family_income"] < 0).any():
        raise ValueError("Family income cannot be negative.")

    if not data["scholarship_outcome"].isin([0, 1]).all():
        raise ValueError("Scholarship outcomes must be 0 or 1.")

    if groups.nunique() < 2:
        raise ValueError("At least two demographic groups are required.")

    return True
