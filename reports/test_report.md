# FairScreen – Software Test Report

## 1. Testing Overview

FairScreen was tested to verify the correctness, reliability, input validation and expected behaviour of its major components.

Testing was performed using Python and Pytest.

**Testing command:**
`python -m pytest tests/test_fairscreen.py -v`

## 2. Testing Coverage

A total of 44 automated tests were executed.

| Module / Feature | Tests | Testing Coverage |
|---|---:|---|
| Dataset Validation | 16 | Typical data, numeric boundaries, invalid values, missing columns, null values, duplicate IDs and invalid groups |
| Dataset Loading | 3 | Valid CSV, missing file and unsupported format |
| Model Training | 3 | Baseline training, empty dataset and single-outcome validation |
| Fairness Audit | 4 | Group metrics, empty data, mismatched lengths and invalid predictions |
| Bias Mitigation | 2 | Balanced model training and invalid input |
| PDF Report Generator | 1 | PDF generation and file validation |
| Fairness Intelligence Engine | 4 | Group insights, invalid columns, inconsistent groups and recommendations |
| Applicant Explanation Generation | 3 | Explanation generation, feature limits and invalid directions |
| SHAP Explainability | 7 | Logistic Regression, Random Forest and invalid explanation inputs |
| **Total** | **44** | |

## 3. Test Cases: Expected vs Actual Results

| Test Category | Expected Result | Actual Result |
|---|---|---|
| Typical dataset input | Valid dataset accepted | Passed |
| Numeric boundaries | Permitted boundary values accepted | Passed |
| Invalid numeric values | Out-of-range values rejected | Passed |
| Missing columns and values | Invalid dataset rejected | Passed |
| Duplicate applicant IDs | Duplicate records rejected | Passed |
| Invalid demographic groups | Invalid group data rejected | Passed |
| Dataset loading | Valid CSV loaded; invalid paths and formats rejected | Passed |
| Model training | Valid model trained; invalid data rejected | Passed |
| Fairness audit | Group metrics calculated; invalid inputs rejected | Passed |
| Bias mitigation | Balanced model trained successfully | Passed |
| PDF report generation | Valid PDF generated | Passed |
| Fairness Intelligence | Insights and recommendations generated | Passed |
| Applicant explanations | Explanation text generated and validated | Passed |
| Logistic Regression SHAP | Individual feature contributions generated | Passed |
| Random Forest SHAP | Individual feature contributions generated | Passed |
| Invalid SHAP inputs | Unsupported or invalid inputs rejected | Passed |

## 4. Test Execution Results

- **Total tests:** 44
- **Passed:** 44
- **Failed:** 0
- **Skipped:** 0
- **Execution time:** 1.07 seconds

**Overall Status: PASSED**

## 5. Additional Verification

- Python source files compiled successfully using `compileall`.
- Streamlit dashboard launched and all six sections were manually checked.
- Fairness PDF report was generated and its contents were inspected.
- Dataset generation and loading were verified.
- Applicant-level predictions and SHAP explanations were checked through the dashboard.

## 6. Verification Notes and Limitations

- Automated tests verify implemented functionality using controlled test inputs.
- The dataset is synthetic and does not establish real-world discrimination.
- SHAP explanations describe model-output contributions, not causal reasons.
- Bias mitigation is experimental and does not guarantee fairness across every metric or demographic group.
- Manual dashboard checks are separate from automated Pytest results.

## 7. Conclusion

All 44 automated tests passed successfully. Testing covered dataset handling, model training, fairness auditing, bias mitigation, reporting, responsible AI insights and individual SHAP explanations.

The results indicate that FairScreen functions as expected within the tested conditions and the scope of this synthetic-data experiment.
