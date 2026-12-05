# FairScreen – Test Report

## 1. Testing Overview

FairScreen was tested to verify the correctness, reliability, and validation of its major components.

Testing was performed using Python and Pytest.

**Testing command:**
```bash
python -m pytest -v
```

## 2. Testing Coverage

A total of 30 automated tests were conducted across the following modules:

| Module | Testing Coverage |
|---|---|
| Data Handler | Dataset loading, validation, missing values, duplicate IDs and invalid inputs |
| Model Training | Model training, prediction and input validation |
| Fairness Audit | Group-wise accuracy, precision, recall and selection rate |
| Mitigation | Balanced model training and evaluation |
| Report Generator | PDF report generation and output validation |

## 3. Test Results

**Total Tests:** 30  
**Passed:** 30  
**Failed:** 0  
**Skipped:** 0  

**Overall Status: PASSED**

All 30 automated tests completed successfully.

## 4. Additional Verification

- Python files compiled successfully using `compileall`.
- Streamlit dashboard launched and all six sections were manually checked.
- Fairness PDF report was generated successfully.
- Dataset generation and loading were verified.

## 5. Conclusion

All automated tests passed successfully. The application components were verified through automated and manual testing.

The results demonstrate that FairScreen is functioning as expected within the scope of this synthetic-data experiment.