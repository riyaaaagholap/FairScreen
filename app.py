
"""FairScreen - Interactive Fairness Intelligence & Auditing Dashboard."""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.express as px

from modules.data_handler import load_dataset, validate_dataset
from modules.model_training import train_model, FEATURES
from modules.mitigation import train_balanced_model
from modules.fairness_audit import calculate_group_metrics
from modules.report_generator import generate_fairness_report
from modules.explainability import explain_prediction
from modules.intelligence_engine import (
    generate_group_insights,
    generate_applicant_explanation,
    generate_responsible_ai_recommendations,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FairScreen | Model Fairness Audit",
    page_icon="⚖️",
    layout="wide",
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f7f8fc;
    }

    .block-container {
        padding-top: 2rem;
    }

    h1, h2, h3 {
        color: #20243a;
    }

    [data-testid="stMetric"] {
        background-color: #262238;
        border: 1px solid #494064;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #c5bce0 !important;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("⚖️ FairScreen")
st.sidebar.caption("Fairness Intelligence & Model Auditing")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Dataset Manager",
        "Model Performance",
        "Fairness Audit",
        "Model Comparison",
        "Applicant Intelligence",
        "Group Decision Intelligence",
        "Fairness Intelligence",
        "Reports",
    ],
)

st.sidebar.divider()

st.sidebar.info(
    "FairScreen audits model behaviour. "
    "It does not make actual scholarship decisions."
)


# --------------------------------------------------
# DATASET LOADING
# --------------------------------------------------

@st.cache_data
def get_default_dataset():
    return load_dataset("data/scholarship_applicants.csv")


try:
    default_data = get_default_dataset()

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# --------------------------------------------------
# DATASET UPLOAD
# --------------------------------------------------

uploaded_file = st.sidebar.file_uploader(
    "Upload applicant CSV",
    type=["csv"],
)

if uploaded_file is not None:

    try:
        uploaded_data = pd.read_csv(uploaded_file)
        validate_dataset(uploaded_data)

        data = uploaded_data

        st.sidebar.success("Custom dataset loaded!")

    except Exception as error:

        st.sidebar.error(f"Invalid dataset: {error}")
        data = default_data

else:
    data = default_data


# --------------------------------------------------
# MODEL TRAINING AND FAIRNESS ANALYSIS
# --------------------------------------------------

@st.cache_data
def run_analysis(dataset):

    baseline = train_model(dataset)

    balanced = train_balanced_model(dataset)

    baseline_audit = calculate_group_metrics(
        baseline["y_test"],
        baseline["predictions"],
        baseline["groups_test"],
    )

    balanced_audit = calculate_group_metrics(
        balanced["y_test"],
        balanced["predictions"],
        balanced["groups_test"],
    )

    return (
        baseline,
        balanced,
        baseline_audit,
        balanced_audit,
    )


try:

    baseline, balanced, baseline_audit, balanced_audit = (
        run_analysis(data)
    )

except Exception as error:

    st.error(f"Model analysis failed: {error}")
    st.stop()


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("FairScreen")

    st.subheader(
        "Don't just measure accuracy. Measure fairness."
    )

    st.write(
        "An interactive platform for evaluating machine learning "
        "performance across demographic groups and explaining "
        "individual model predictions."
    )

    st.info(
        "This project uses synthetic scholarship applicant data "
        "for educational fairness auditing."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Applicants",
        len(data),
    )

    col2.metric(
        "Demographic Groups",
        data["demographic_group"].nunique(),
    )

    col3.metric(
        "Model Accuracy",
        f"{baseline['metrics']['accuracy']:.1%}",
    )

    st.divider()

    st.subheader("Dataset Overview")

    group_counts = (
        data["demographic_group"]
        .value_counts()
        .reset_index()
    )

    group_counts.columns = ["Group", "Applicants"]

    fig = px.bar(
        group_counts,
        x="Group",
        y="Applicants",
        color="Group",
        title="Applicant Distribution by Group",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.subheader("Project Workflow")

    st.markdown("""
    1. **Dataset:** Load and validate applicant records.
    2. **Training:** Train machine learning models.
    3. **Audit:** Evaluate performance by demographic group.
    4. **Mitigation:** Balance training data and retrain.
    5. **Explainability:** Explain individual predictions using SHAP.
    6. **Reporting:** Generate downloadable fairness reports.
    """)


# --------------------------------------------------
# DATASET MANAGER
# --------------------------------------------------

elif page == "Dataset Manager":

    st.title("Dataset Manager")

    st.write(
        "Explore and inspect the applicant dataset."
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Records",
        len(data),
    )

    col2.metric(
        "Total Features",
        len(data.columns),
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(20),
        use_container_width=True,
    )

    st.subheader("Dataset Information")

    st.write("Missing values per column:")

    st.dataframe(
        data.isnull().sum().rename("Missing Values"),
        use_container_width=True,
    )

    st.write("Summary statistics:")

    st.dataframe(
        data.describe(),
        use_container_width=True,
    )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("Model Performance")

    st.subheader("Baseline Model")

    metrics = baseline["metrics"]

    cols = st.columns(4)

    for col, (name, value) in zip(
        cols,
        metrics.items(),
    ):

        col.metric(
            name.replace("_", " ").title(),
            f"{value:.1%}",
        )

    st.subheader("Balanced Model")

    metrics = balanced["metrics"]

    cols = st.columns(4)

    for col, (name, value) in zip(
        cols,
        metrics.items(),
    ):

        col.metric(
            name.replace("_", " ").title(),
            f"{value:.1%}",
        )

    comparison = pd.DataFrame({
        "Metric": list(baseline["metrics"].keys()),
        "Baseline": list(baseline["metrics"].values()),
        "Balanced": list(balanced["metrics"].values()),
    })

    fig = px.bar(
        comparison,
        x="Metric",
        y=["Baseline", "Balanced"],
        barmode="group",
        title="Overall Model Comparison",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# --------------------------------------------------
# FAIRNESS AUDIT
# --------------------------------------------------

elif page == "Fairness Audit":

    st.title("Group-wise Fairness Audit")

    st.write(
        "Examine how the baseline model performs across "
        "different demographic groups."
    )

    st.dataframe(
        baseline_audit.round(3),
        use_container_width=True,
        hide_index=True,
    )

    fig = px.bar(
        baseline_audit,
        x="group",
        y=[
            "accuracy",
            "precision",
            "recall",
            "selection_rate",
        ],
        barmode="group",
        title="Baseline Metrics by Demographic Group",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Selection rate represents the proportion of applicants "
        "predicted as eligible."
    )


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

elif page == "Model Comparison":

    st.title("Before vs After Mitigation")

    st.subheader("Baseline Model")

    st.dataframe(
        baseline_audit.round(3),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Balanced Model")

    st.dataframe(
        balanced_audit.round(3),
        use_container_width=True,
        hide_index=True,
    )

    baseline_display = baseline_audit.copy()
    baseline_display["Model"] = "Baseline"

    balanced_display = balanced_audit.copy()
    balanced_display["Model"] = "Balanced"

    comparison = pd.concat(
        [
            baseline_display,
            balanced_display,
        ],
        ignore_index=True,
    )

    fig = px.bar(
        comparison,
        x="group",
        y=[
            "accuracy",
            "precision",
            "recall",
            "selection_rate",
        ],
        color="Model",
        barmode="group",
        title="Group-wise Metrics Before and After Mitigation",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.warning(
        "Balancing may improve some metrics while worsening others. "
        "Review all group-wise results before drawing conclusions."
    )


# --------------------------------------------------
# APPLICANT INTELLIGENCE
# --------------------------------------------------

elif page == "Applicant Intelligence":

    st.title("Applicant Intelligence")

    st.write(
        "Explore individual applicant predictions, "
        "eligibility probabilities and SHAP-based explanations."
    )

    st.info(
        "Individual explanations describe how model features "
        "contribute to a prediction. They are not causal reasons "
        "or proof of an applicant's eligibility."
    )

    applicant_results = baseline["applicant_results"].copy()

    applicant_ids = applicant_results[
        "applicant_id"
    ].astype(str).tolist()

    # --------------------------------------------------
    # APPLICANT ELIGIBILITY & DECISION CENTRE
    # --------------------------------------------------

    st.divider()
    st.header("Applicant Eligibility & Decision Centre")

    st.write(
        "View eligibility predictions for every applicant "
        "and inspect individual SHAP explanations."
    )

    st.caption(
        "These are model predictions, not final scholarship decisions. "
        "Predictions for applicants in the training split are in-sample."
    )

    all_applicant_features = data[FEATURES].copy()

    all_predictions = baseline["model"].predict(
        all_applicant_features
    )

    all_probabilities = baseline["model"].predict_proba(
        all_applicant_features
    )[:, 1]

    applicant_centre = data[
        ["applicant_id", "demographic_group"]
    ].copy()

    applicant_centre["eligibility_status"] = [
        "Eligible" if prediction == 1 else "Not Eligible"
        for prediction in all_predictions
    ]

    applicant_centre["eligibility_probability"] = all_probabilities
    applicant_centre["applicant_id"] = (
        applicant_centre["applicant_id"].astype(str)
    )

    total_applicants = len(applicant_centre)
    eligible_count = int((all_predictions == 1).sum())
    not_eligible_count = total_applicants - eligible_count

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Total Applicants", total_applicants)
    metric2.metric("Predicted Eligible", eligible_count)
    metric3.metric("Predicted Not Eligible", not_eligible_count)

    st.divider()

    page_size = 20
    total_pages = max(
        1,
        (total_applicants + page_size - 1) // page_size
    )

    if "applicant_table_page" not in st.session_state:
        st.session_state.applicant_table_page = 1

    current_page = min(
        st.session_state.applicant_table_page,
        total_pages
    )

    page_col1, page_col2, page_col3 = st.columns([1, 2, 1])

    with page_col1:
        if st.button(
            "Previous",
            disabled=current_page == 1,
            key="applicant_previous"
        ):
            st.session_state.applicant_table_page -= 1
            st.rerun()

    with page_col2:
        st.markdown(
            f"<div style='text-align:center'>"
            f"Page {current_page} of {total_pages}</div>",
            unsafe_allow_html=True,
        )

    with page_col3:
        if st.button(
            "Next",
            disabled=current_page == total_pages,
            key="applicant_next"
        ):
            st.session_state.applicant_table_page += 1
            st.rerun()

    start_index = (current_page - 1) * page_size
    end_index = min(start_index + page_size, total_applicants)

    visible_applicants = applicant_centre.iloc[start_index:end_index]

    heading = st.columns([2, 2, 2, 2, 1])
    heading[0].markdown("**Applicant ID**")
    heading[1].markdown("**Group**")
    heading[2].markdown("**Eligibility**")
    heading[3].markdown("**Probability**")
    heading[4].markdown("**Action**")

    for row_index, applicant in visible_applicants.iterrows():
        row = st.columns([2, 2, 2, 2, 1])

        row[0].write(applicant["applicant_id"])
        row[1].write(applicant["demographic_group"])

        if applicant["eligibility_status"] == "Eligible":
            row[2].success("Eligible")
        else:
            row[2].warning("Not Eligible")

        row[3].write(
            f"{applicant['eligibility_probability']:.2%}"
        )

        if row[4].button(
            "View",
            key=f"view_applicant_{applicant['applicant_id']}"
        ):
            st.session_state.selected_centre_applicant = (
                applicant["applicant_id"]
            )
            st.session_state.scroll_to_decision = True

    selected_centre_id = st.session_state.get(
        "selected_centre_applicant"
    )

    if selected_centre_id is not None:
        selected_matches = applicant_centre.index[
            applicant_centre["applicant_id"] == selected_centre_id
        ]

        if len(selected_matches):
            selected_position = selected_matches[0]

            selected_features = data.iloc[
                [selected_position]
            ][FEATURES]

            selected_record = applicant_centre.iloc[
                selected_position
            ]

            st.divider()
            st.markdown(
                '<div id="decision-explanation-anchor"></div>',
                unsafe_allow_html=True,
            )
            st.subheader(
                f"Decision Explanation: {selected_centre_id}"
            )

            if st.session_state.get("scroll_to_decision", False):
                components.html(
                    """
                    <script>
                    const target = window.parent.document.getElementById(
                        "decision-explanation-anchor"
                    );
                    if (target) {
                        target.scrollIntoView({
                            behavior: "smooth",
                            block: "start"
                        });
                    }
                    </script>
                    """,
                    height=0,
                )
                st.session_state.scroll_to_decision = False

            st.write(
                f"**Predicted Status:** "
                f"{selected_record['eligibility_status']}"
            )

            st.write(
                f"**Eligibility Probability:** "
                f"{selected_record['eligibility_probability']:.2%}"
            )

            try:
                individual_explanation = explain_prediction(
                    baseline["model"],
                    selected_features,
                    baseline["X_test"],
                )

                explanation_messages = generate_applicant_explanation(
                    individual_explanation
                )

                st.markdown(
                    "**Why did the model make this prediction?**"
                )

                for message in explanation_messages:
                    st.write(f"- {message}")

                st.dataframe(
                    individual_explanation.round(5),
                    use_container_width=True,
                    hide_index=True,
                )

                explanation_chart = px.bar(
                    individual_explanation,
                    x="contribution",
                    y="feature",
                    color="direction",
                    orientation="h",
                    title="SHAP Feature Contributions",
                    labels={
                        "contribution": "SHAP Contribution",
                        "feature": "Feature",
                    },
                )

                explanation_chart.add_vline(
                    x=0,
                    line_dash="dash",
                    line_color="gray",
                )

                st.plotly_chart(
                    explanation_chart,
                    use_container_width=True,
                )

                st.caption(
                    "SHAP contributions explain how features influence "
                    "the model output relative to its baseline. They do "
                    "not establish causation or justify a final decision."
                )

            except Exception as error:
                st.error(
                    f"Unable to generate explanation: {error}"
                )

    st.divider()


    st.subheader("Search Applicant")

    selected_id = st.selectbox(
        "Select Applicant ID",
        applicant_ids,
    )

    applicant_record = applicant_results[
        applicant_results["applicant_id"].astype(str)
        == selected_id
    ].iloc[0]

    applicant_features = applicant_results.loc[
        applicant_results["applicant_id"].astype(str)
        == selected_id,
        FEATURES,
    ]

    st.divider()

    st.subheader(
        f"Applicant Profile: {selected_id}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Demographic Group",
        str(applicant_record["demographic_group"]),
    )

    col2.metric(
        "Actual Outcome",
        applicant_record["actual_label"],
    )

    col3.metric(
        "Predicted Outcome",
        applicant_record["prediction_label"],
    )

    st.subheader("Prediction Analysis")

    col1, col2 = st.columns(2)

    col1.metric(
        "Eligibility Probability",
        f"{applicant_record['eligibility_probability']:.2%}",
    )

    col2.metric(
        "Prediction Confidence",
        f"{applicant_record['prediction_confidence']:.2%}",
    )

    if (
        applicant_record["actual_outcome"]
        != applicant_record["predicted_outcome"]
    ):

        st.warning(
            "The model prediction differs from the recorded actual "
            "outcome. This case may benefit from human review."
        )

    else:

        st.success(
            "The model prediction matches the recorded actual outcome."
        )

    st.caption(
        "Prediction confidence is the model's probability assigned "
        "to its predicted class. It is not a guarantee of correctness."
    )

    st.divider()

    st.subheader("Applicant Feature Details")

    feature_display = pd.DataFrame({
        "Feature": FEATURES,
        "Value": [
            applicant_record[feature]
            for feature in FEATURES
        ],
    })

    st.dataframe(
        feature_display,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.subheader("SHAP Individual Explanation")

    try:

        explanations = explain_prediction(
            baseline["model"],
            applicant_features,
            baseline["X_test"],
        )

        explanation_messages = generate_applicant_explanation(explanations)

        st.subheader("AI-Generated Explanation Summary")

        for message in explanation_messages:
            st.write(f"- {message}")

        st.write(
            "The following contributions show how each feature "
            "influenced the model output relative to its SHAP baseline."
        )

        st.dataframe(
            explanations.round(5),
            use_container_width=True,
            hide_index=True,
        )

        fig = px.bar(
            explanations,
            x="contribution",
            y="feature",
            color="direction",
            orientation="h",
            title="Individual Feature Contributions",
            labels={
                "contribution": "SHAP Contribution",
                "feature": "Applicant Feature",
            },
        )

        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color="gray",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.caption(
            "Positive contributions push the model output toward "
            "eligibility; negative contributions push it away. "
            "Contribution magnitudes are model-specific."
        )

    except Exception as error:

        st.error(
            f"Unable to generate applicant explanation: {error}"
        )

    st.divider()

    st.subheader("Applicant Record")

    st.dataframe(
        applicant_record.to_frame(
            name="Applicant Details"
        ),
        use_container_width=True,
    )



# --------------------------------------------------
# GROUP DECISION INTELLIGENCE
# --------------------------------------------------

elif page == "Group Decision Intelligence":

    st.title("Group Decision Intelligence")

    st.write(
        "Analyse actual outcomes and model predictions across "
        "demographic groups to identify potential disparities."
    )

    st.info(
        "Demographic attributes are used exclusively for fairness "
        "auditing, not as model prediction features."
    )

    applicant_results = baseline["applicant_results"].copy()

    # Group overview
    group_summary = (
        applicant_results
        .groupby("demographic_group")
        .agg(
            total_applicants=("applicant_id", "count"),
            actual_eligible=("actual_outcome", "sum"),
            predicted_eligible=("predicted_outcome", "sum"),
        )
        .reset_index()
    )

    group_summary["actual_not_eligible"] = (
        group_summary["total_applicants"]
        - group_summary["actual_eligible"]
    )

    group_summary["predicted_not_eligible"] = (
        group_summary["total_applicants"]
        - group_summary["predicted_eligible"]
    )

    group_summary["actual_eligibility_rate"] = (
        group_summary["actual_eligible"]
        / group_summary["total_applicants"]
    )

    group_summary["predicted_selection_rate"] = (
        group_summary["predicted_eligible"]
        / group_summary["total_applicants"]
    )

    st.subheader("1. Group Overview")

    st.dataframe(
        group_summary.round(3),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # Actual vs predicted eligibility
    st.subheader("2. Actual vs Predicted Eligibility")

    eligibility_comparison = group_summary.melt(
        id_vars="demographic_group",
        value_vars=[
            "actual_eligible",
            "predicted_eligible",
        ],
        var_name="Outcome Type",
        value_name="Applicants",
    )

    eligibility_comparison["Outcome Type"] = (
        eligibility_comparison["Outcome Type"].map({
            "actual_eligible": "Actual Eligible",
            "predicted_eligible": "Predicted Eligible",
        })
    )

    fig = px.bar(
        eligibility_comparison,
        x="demographic_group",
        y="Applicants",
        color="Outcome Type",
        barmode="group",
        title="Actual vs Predicted Eligible Applicants",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Selection rate analysis
    st.subheader("3. Selection Rate Analysis")

    selection_comparison = group_summary.melt(
        id_vars="demographic_group",
        value_vars=[
            "actual_eligibility_rate",
            "predicted_selection_rate",
        ],
        var_name="Rate Type",
        value_name="Rate",
    )

    selection_comparison["Rate Type"] = (
        selection_comparison["Rate Type"].map({
            "actual_eligibility_rate": "Actual Eligibility Rate",
            "predicted_selection_rate": "Predicted Selection Rate",
        })
    )

    fig = px.bar(
        selection_comparison,
        x="demographic_group",
        y="Rate",
        color="Rate Type",
        barmode="group",
        title="Eligibility and Selection Rates by Group",
    )

    fig.update_yaxes(tickformat=".0%")

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Group-wise accuracy
    st.subheader("4. Group-wise Prediction Accuracy")

    accuracy_data = (
        applicant_results
        .assign(
            correct_prediction=lambda df: (
                df["actual_outcome"] == df["predicted_outcome"]
            )
        )
        .groupby("demographic_group")
        .agg(
            accuracy=("correct_prediction", "mean"),
            applicants=("applicant_id", "count"),
        )
        .reset_index()
    )

    fig = px.bar(
        accuracy_data,
        x="demographic_group",
        y="accuracy",
        text="accuracy",
        title="Prediction Accuracy Across Groups",
    )

    fig.update_yaxes(tickformat=".0%")
    fig.update_traces(
        texttemplate="%{text:.1%}",
        textposition="outside",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Disparity insights
    st.subheader("5. Group Disparity Insights")

    accuracy_gap = (
        accuracy_data["accuracy"].max()
        - accuracy_data["accuracy"].min()
    )

    actual_rate_gap = (
        group_summary["actual_eligibility_rate"].max()
        - group_summary["actual_eligibility_rate"].min()
    )

    selection_rate_gap = (
        group_summary["predicted_selection_rate"].max()
        - group_summary["predicted_selection_rate"].min()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy Gap", f"{accuracy_gap:.1%}")
    col2.metric("Actual Eligibility Gap", f"{actual_rate_gap:.1%}")
    col3.metric("Selection Rate Gap", f"{selection_rate_gap:.1%}")

    st.warning(
        "Group differences are signals for further investigation, "
        "not proof of discrimination. These results use synthetic data."
    )

    st.caption(
        "Statistics are calculated using the baseline model's "
        "held-out test applicants."
    )



# --------------------------------------------------
# FAIRNESS INTELLIGENCE
# --------------------------------------------------

elif page == "Fairness Intelligence":

    st.title("Fairness Intelligence")
    st.write(
        "Data-driven insights into group disparities, "
        "mitigation impact, and responsible AI practices."
    )

    baseline_audit = calculate_group_metrics(
        baseline["y_test"],
        baseline["predictions"],
        baseline["groups_test"],
    )

    balanced_audit = calculate_group_metrics(
        balanced["y_test"],
        balanced["predictions"],
        balanced["groups_test"],
    )

    insights = generate_group_insights(
        baseline_audit,
        balanced_audit,
    )

    st.subheader("Automated Group Insights")
    for observation in insights["observations"]:
        st.write(f"- {observation}")

    st.divider()

    st.subheader("Mitigation Impact Analysis")
    for item in insights["mitigation_comparison"]:
        st.write(f"- {item}")

    st.divider()

    st.subheader("Metric-Specific Recommendations")
    for recommendation in insights["recommendations"]:
        st.write(f"- {recommendation}")

    st.divider()

    st.subheader("Responsible AI Recommendations")
    for recommendation in generate_responsible_ai_recommendations():
        st.write(f"- {recommendation}")

    st.caption(
        "These insights are generated locally using predefined analytical "
        "rules. They support human review and do not establish real-world "
        "discrimination or replace expert judgment."
    )


# --------------------------------------------------
# REPORTS
# --------------------------------------------------

elif page == "Reports":

    st.title("Fairness Reports")

    st.write(
        "Generate and download a PDF containing model comparisons, "
        "group-wise metrics and responsible AI recommendations."
    )

    if st.button(
        "Generate PDF Report",
        type="primary",
    ):

        try:

            report_path = generate_fairness_report(
                baseline,
                balanced,
                data,
            )

            with open(report_path, "rb") as report_file:

                st.download_button(
                    "Download Fairness Report",
                    data=report_file,
                    file_name="FairScreen_Fairness_Report.pdf",
                    mime="application/pdf",
                )

            st.success(
                "PDF report generated successfully!"
            )

        except Exception as error:

            st.error(
                f"Report generation failed: {error}"
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.caption(
    "FairScreen | Educational Research Project"
)
