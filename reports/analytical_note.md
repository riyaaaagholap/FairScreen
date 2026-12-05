
# FairScreen – Analytical Note

## 1. Design Choices

FairScreen was developed as a modular Python application to make the machine learning workflow easier to understand, maintain and extend.

The following design decisions were made:

- **Synthetic Dataset:** A dataset of 2,000 fictional scholarship applicants was generated to create a controlled environment for studying group-wise differences without using real personal information.
- **Logistic Regression:** Selected as the baseline classification algorithm because it is relatively simple, interpretable and suitable for a binary classification problem.
- **Group-wise Evaluation:** Accuracy, precision, recall and selection rate are calculated separately for each demographic group instead of relying only on overall accuracy.
- **Random Oversampling:** Used to balance demographic-group and outcome combinations in the training data to investigate whether balancing changes disparities.
- **Streamlit Dashboard:** Selected to make model results and fairness comparisons accessible through an interactive interface.
- **Modular Architecture:** Separate Python modules were created for data handling, model training, fairness auditing, mitigation and report generation.

## 2. Limitations

Although FairScreen demonstrates important fairness concepts, it has several limitations:

1. **Synthetic Data:** The dataset is artificially generated and cannot represent every characteristic or complexity of real scholarship applications.
2. **Limited Demographic Groups:** The experiment considers only two demographic groups and does not capture intersectional or more complex forms of disadvantage.
3. **Single Algorithm:** Only Logistic Regression is used, so the results cannot be generalised to other machine learning algorithms.
4. **Metric Limitations:** Accuracy, precision, recall and selection rate provide useful information but cannot independently establish whether a model is fair.
5. **Mitigation Trade-offs:** Random Oversampling may improve certain group-wise metrics while worsening others. It does not guarantee fairness.
6. **No Real-world Validation:** The model has not been tested using actual scholarship decisions or evaluated in a real institutional environment.

## 3. Recommendations for Real-world Improvement

Before using a scholarship screening model in an organisation, the following improvements are recommended:

- **Human Oversight:** Keep qualified human reviewers involved, especially in borderline or disputed cases. Applicants should have a way to request a review.
- **Continuous Monitoring:** Regularly evaluate group-wise metrics, investigate unexplained disparities and monitor changes in model performance.
- **Real and Representative Data:** Validate the system using legally obtained, representative and appropriately governed real-world data.
- **Multiple Fairness Measures:** Evaluate additional fairness criteria and examine trade-offs rather than relying on a single metric.
- **Transparency and Accountability:** Document model decisions, data sources, limitations and responsibilities for reviewing potential harm.

## 4. Conclusion

FairScreen demonstrates that a machine learning model can achieve high overall accuracy while still producing different performance patterns across demographic groups.

The experiment also shows that bias mitigation is not a one-step solution. Although balancing the training data improved some group-wise metrics, other disparities became worse.

Therefore, responsible AI requires more than accurate predictions. It requires continuous evaluation, transparency, human oversight and accountability.

**The central finding of FairScreen: Accuracy measures prediction performance; fairness auditing helps reveal who may be affected differently.**
