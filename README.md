# FairScreen
### Don't Just Measure Accuracy. Measure Fairness.

FairScreen is an interactive machine learning fairness auditing platform designed to evaluate whether a scholarship screening model performs differently across demographic groups.

It analyses group-wise performance, identifies potential disparities, experiments with bias mitigation, explains individual predictions, and generates fairness reports.

## Problem Statement

A scholarship screening model may achieve high overall accuracy while producing unequal outcomes for different demographic groups.

FairScreen demonstrates why accuracy alone is insufficient for evaluating machine learning systems.

## Key Features

- **Dataset Management:** Generate, upload, and validate scholarship applicant datasets.
- **Model Training:** Train and compare Logistic Regression and Random Forest models.
- **Fairness Auditing:** Calculate group-wise accuracy, precision, recall, and selection rate.
- **Bias Mitigation:** Apply Random Oversampling to demographic-group and outcome combinations.
- **Model Comparison:** Compare baseline and balanced model performance.
- **Applicant Intelligence:** Use SHAP to explain individual model predictions.
- **Group Decision Intelligence:** Visualise actual versus predicted outcomes and group disparities.
- **Fairness Intelligence:** Generate automated insights and responsible AI recommendations using predefined rules.
- **PDF Reporting:** Generate downloadable fairness audit reports.
- **Automated Testing:** Validate application functionality using Pytest.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas & NumPy | Data processing |
| Scikit-learn | Machine learning |
| Imbalanced-learn | Random oversampling |
| SHAP | Model explainability |
| Streamlit | Interactive dashboard |
| Plotly | Data visualisation |
| ReportLab | PDF report generation |
| Pytest | Automated testing |

## Project Structure

```text
FairScreen/
├── app.py
├── generate_dataset.py
├── requirements.txt
├── README.md
├── data/
│   └── scholarship_applicants.csv
├── modules/
│   ├── __init__.py
│   ├── data_handler.py
│   ├── model_training.py
│   ├── fairness_audit.py
│   ├── mitigation.py
│   ├── explainability.py
│   ├── intelligence_engine.py
│   └── report_generator.py
├── reports/
│   ├── fairness_report.pdf
│   ├── test_report.md
│   └── analytical_note.md
└── tests/
    └── test_fairscreen.py
