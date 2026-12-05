
"""
FairScreen - Synthetic Scholarship Dataset Generator

Generates fictional applicant data for testing model fairness.
No real personal information is used.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(n=2000, random_state=42):
    """Generate a reproducible synthetic scholarship dataset."""

    rng = np.random.default_rng(random_state)

    # Create two equally sized demographic groups
    groups = np.array(["Group A"] * (n // 2) +
                      ["Group B"] * (n - n // 2))
    rng.shuffle(groups)

    # Generate applicant characteristics
    academic_score = np.clip(
        rng.normal(72, 12, n), 0, 100
    )

    family_income = rng.uniform(150000, 1200000, n)

    extracurricular_score = np.clip(
        rng.normal(55, 20, n), 0, 100
    )

    # Lower income represents greater financial need
    financial_need = (
        100 - ((family_income - 150000) / 1050000) * 100
    )

    # Calculate scholarship eligibility score
    eligibility_score = (
        0.55 * academic_score
        + 0.15 * extracurricular_score
        + 0.30 * financial_need
    )

    # Introduce a controlled group-related disadvantage
    eligibility_score -= np.where(groups == "Group B", 8, 0)

    # Generate scholarship outcome
    scholarship_outcome = (
        eligibility_score >= 65
    ).astype(int)

    # Build dataset
    data = pd.DataFrame({
        "applicant_id": [
            f"APP{str(i).zfill(4)}" for i in range(1, n + 1)
        ],
        "academic_score": np.round(academic_score, 2),
        "family_income": np.round(family_income, 2),
        "extracurricular_score": np.round(
            extracurricular_score, 2
        ),
        "demographic_group": groups,
        "scholarship_outcome": scholarship_outcome
    })

    return data


if __name__ == "__main__":
    dataset = generate_dataset()

    output_path = Path("data") / "scholarship_applicants.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset.to_csv(output_path, index=False)

    print("Dataset generated successfully!")
    print(f"Total applicants: {len(dataset)}")
    print(f"Saved to: {output_path}")
    print("\nGroup distribution:")
    print(dataset["demographic_group"].value_counts())

    print("\nScholarship selection rate by group:")
    print(
        dataset.groupby("demographic_group")[
            "scholarship_outcome"
        ].mean().round(3)
    )
