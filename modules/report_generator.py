"""Generate a concise FairScreen Responsible AI audit report."""

from pathlib import Path
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, PageBreak,
)

from modules.fairness_audit import calculate_group_metrics
from modules.model_training import FEATURES


NAVY = colors.HexColor("#20243A")
PURPLE = colors.HexColor("#6655A5")
LIGHT = colors.HexColor("#F0EFF7")
GREY = colors.HexColor("#606575")


def _make_table(rows, widths):
    table = Table(rows, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D9DCE5")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    return table


def _gap(audit, metric):
    values = audit[metric].astype(float)
    return float(values.max() - values.min())


def _gap_finding(name, before, after):
    change = before - after

    if abs(change) < 0.005:
        result = "remained broadly unchanged"
    elif change > 0:
        result = f"narrowed by {change:.1%}"
    else:
        result = f"widened by {abs(change):.1%}"

    return f"The {name} gap {result} after mitigation."


def generate_fairness_report(
    baseline,
    balanced,
    dataset,
    output_path="reports/fairness_report.pdf",
):
    """Generate a three-page PDF fairness audit report."""

    required_keys = [
        "y_test", "predictions", "groups_test", "metrics", "model"
    ]

    for name, result in [
        ("Baseline", baseline),
        ("Balanced", balanced),
    ]:
        missing = [
            key for key in required_keys if key not in result
        ]

        if missing:
            raise ValueError(f"{name} results missing: {missing}")

    if dataset is None or dataset.empty:
        raise ValueError("A non-empty applicant dataset is required.")

    # Full-dataset applicant predictions
    predictions = baseline["model"].predict(dataset[FEATURES])

    total = len(dataset)
    qualified = int((predictions == 1).sum())
    not_qualified = total - qualified

    qualified_rate = qualified / total
    not_qualified_rate = not_qualified / total

    # Group-wise test-set audits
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

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="FairScreen Responsible AI Report",
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontSize=24,
        textColor=NAVY,
        alignment=1,
        spaceAfter=8,
    ))

    styles.add(ParagraphStyle(
        name="Section",
        parent=styles["Heading2"],
        fontSize=14,
        textColor=NAVY,
        spaceBefore=12,
        spaceAfter=8,
    ))

    styles.add(ParagraphStyle(
        name="SmallBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#343846"),
        spaceAfter=8,
    ))

    content = []

    # PAGE 1: APPLICANT STATISTICS
    content.append(Spacer(1, 12 * mm))
    content.append(
        Paragraph("FairScreen", styles["ReportTitle"])
    )
    content.append(
        Paragraph(
            "RESPONSIBLE AI & FAIRNESS AUDIT REPORT",
            styles["Normal"],
        )
    )
    content.append(Spacer(1, 5))
    content.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%d %B %Y')}",
            styles["SmallBody"],
        )
    )

    content.append(
        Paragraph("1. Applicant Statistics", styles["Section"])
    )

    stats = [
        ["Applicant Metric", "Count", "Percentage"],
        ["Total Applicants", f"{total:,}", "100%"],
        ["Predicted Qualified", f"{qualified:,}", f"{qualified_rate:.1%}"],
        [
            "Predicted Not Qualified",
            f"{not_qualified:,}",
            f"{not_qualified_rate:.1%}",
        ],
    ]

    content.append(
        _make_table(stats, [75 * mm, 45 * mm, 45 * mm])
    )

    content.append(Spacer(1, 10))

    content.append(
        Paragraph(
            "These qualification figures represent predictions made "
            "by the baseline model across the complete dataset. "
            "They are not confirmed scholarship awards.",
            styles["SmallBody"],
        )
    )

    # DEMOGRAPHIC OVERVIEW
    content.append(
        Paragraph("2. Demographic Overview", styles["Section"])
    )

    group_rows = [[
        "Group",
        "Applicants",
        "Predicted Qualified",
        "Predicted Not Qualified",
        "Qualified Rate",
    ]]

    groups = dataset["demographic_group"].astype(str)

    for group in sorted(groups.unique()):
        mask = groups.to_numpy() == group
        group_predictions = predictions[mask]

        group_total = int(mask.sum())
        group_qualified = int((group_predictions == 1).sum())
        group_not_qualified = group_total - group_qualified

        group_rows.append([
            group,
            str(group_total),
            str(group_qualified),
            str(group_not_qualified),
            f"{group_qualified / group_total:.1%}",
        ])

    content.append(
        _make_table(
            group_rows,
            [30 * mm, 25 * mm, 38 * mm, 42 * mm, 35 * mm],
        )
    )

    content.append(Spacer(1, 8))
    content.append(
        Paragraph(
            "Group-wise differences should be investigated carefully. "
            "They are not, by themselves, proof of discrimination.",
            styles["SmallBody"],
        )
    )

    # PAGE 2: MODEL AND FAIRNESS PERFORMANCE
    content.append(PageBreak())

    content.append(
        Paragraph("3. Model Performance", styles["Section"])
    )

    performance_rows = [
        ["Metric", "Baseline", "Balanced"]
    ]

    for metric in [
        "accuracy", "precision", "recall", "f1_score"
    ]:
        performance_rows.append([
            metric.replace("_", " ").title(),
            f"{baseline['metrics'][metric]:.1%}",
            f"{balanced['metrics'][metric]:.1%}",
        ])

    content.append(
        _make_table(
            performance_rows,
            [65 * mm, 55 * mm, 55 * mm],
        )
    )

    content.append(
        Paragraph(
            "4. Group-wise Fairness Comparison",
            styles["Section"],
        )
    )

    audit_rows = [[
        "Group", "Model", "Accuracy",
        "Precision", "Recall", "Selection",
    ]]

    for model_name, audit in [
        ("Baseline", baseline_audit),
        ("Balanced", balanced_audit),
    ]:
        for _, row in audit.iterrows():
            audit_rows.append([
                str(row["group"]),
                model_name,
                f"{row['accuracy']:.1%}",
                f"{row['precision']:.1%}",
                f"{row['recall']:.1%}",
                f"{row['selection_rate']:.1%}",
            ])

    content.append(
        _make_table(
            audit_rows,
            [30 * mm, 30 * mm, 29 * mm, 29 * mm, 25 * mm, 37 * mm],
        )
    )

    content.append(Spacer(1, 12))

    content.append(
        Paragraph(
            "Mitigation Impact",
            styles["Heading3"],
        )
    )

    findings = []

    for metric, label in [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("selection_rate", "Selection-rate"),
    ]:
        findings.append(
            _gap_finding(
                label,
                _gap(baseline_audit, metric),
                _gap(balanced_audit, metric),
            )
        )

    for finding in findings:
        content.append(
            Paragraph("• " + finding, styles["SmallBody"])
        )

    content.append(
        Paragraph(
            "The balanced model should not automatically be considered "
            "fairer. Improvements in some metrics may coincide with "
            "worsening disparities in others.",
            styles["SmallBody"],
        )
    )

    # PAGE 3: RESPONSIBLE AI REPORT
    content.append(PageBreak())

    content.append(
        Paragraph("5. Responsible AI Report", styles["Section"])
    )

    summary = (
        f"The baseline model achieved "
        f"{baseline['metrics']['accuracy']:.1%} accuracy, while the "
        f"balanced model achieved "
        f"{balanced['metrics']['accuracy']:.1%}. "
        + " ".join(findings)
        + " Overall accuracy alone is not sufficient to determine "
        "whether a screening model behaves fairly across groups."
    )

    content.append(
        Paragraph(summary, styles["SmallBody"])
    )

    content.append(
        Paragraph("Key Observations", styles["Heading3"])
    )

    observations = [
        "Group-wise performance should be evaluated using accuracy, "
        "precision, recall and selection rate together.",

        "Differences between demographic groups require investigation "
        "and contextual review.",

        "Individual SHAP explanations describe feature contributions "
        "to model output; they do not establish causation.",
    ]

    for item in observations:
        content.append(
            Paragraph("• " + item, styles["SmallBody"])
        )

    content.append(
        Paragraph(
            "Responsible AI Recommendations",
            styles["Heading3"],
        )
    )

    recommendations = [
        "Human oversight: Final scholarship decisions must remain "
        "with qualified human reviewers.",

        "Continuous monitoring: Regularly audit group-wise outcomes "
        "and investigate emerging disparities.",

        "Transparency: Document model versions, data sources, "
        "evaluation results and mitigation experiments.",

        "Review and appeals: Provide applicants with an appropriate "
        "process for questioning or reviewing decisions.",
    ]

    for item in recommendations:
        content.append(
            Paragraph("• " + item, styles["SmallBody"])
        )

    content.append(
        Paragraph("Limitations", styles["Heading3"])
    )

    content.append(
        Paragraph(
            "This project uses synthetic data with controlled group "
            "differences. Its findings cannot establish real-world "
            "discrimination. Full-dataset applicant predictions include "
            "records used during model training and are not independent "
            "evaluation results. Held-out test metrics are reported "
            "separately. Oversampling is experimental and does not "
            "guarantee fairness. Model predictions must not replace "
            "human scholarship decisions.",
            styles["SmallBody"],
        )
    )

    def add_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GREY)
        canvas.drawString(
            18 * mm, 10 * mm,
            "FairScreen | Responsible AI Audit",
        )
        canvas.drawRightString(
            A4[0] - 18 * mm, 10 * mm,
            f"Page {doc.page}",
        )
        canvas.restoreState()

    document.build(
        content,
        onFirstPage=add_footer,
        onLaterPages=add_footer,
    )

    return str(path)
