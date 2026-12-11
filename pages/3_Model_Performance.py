"""Page 3: Model Performance grounded strictly in saved evaluation reports."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import (
    DataLoadError,
    get_cached_classification_report,
    get_cached_error_analysis,
)
from utils.ui_components import render_kpi_card

st.title("Model Performance & Test-Set Evaluation")
st.caption(
    "All metrics below are loaded directly from saved_models/final_classification_report.csv "
    "and saved_models/final_error_analysis.csv. No synthetic or fabricated metrics are shown."
)

try:
    report = get_cached_classification_report()
except DataLoadError as exc:
    st.error(f"Evaluation Report Error: {exc}")
    st.stop()

error_summary = None
try:
    error_summary = get_cached_error_analysis()
except DataLoadError:
    error_summary = None

st.info(
    "**Test vs. Validation Distinction:** The saved evaluation files represent **held-out test-set "
    "performance** (21 test samples, 40 total positive label occurrences) evaluated at the 0.40 "
    "threshold. Separate cross-validation or validation-split reports are not included in the saved artifacts."
)

# Extract summary rows safely
def _get_summary_metric(label_key: str, col: str) -> str:
    match = report.summary_df[report.summary_df["label"] == label_key]
    if match.empty:
        return "N/A"
    return f"{float(match[col].iloc[0]):.3f}"


kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    render_kpi_card("Model", "OvR LogReg", f"{report.label_count} target labels")
with kpi2:
    render_kpi_card("Test Micro F1", _get_summary_metric("micro avg", "f1-score"), f"Support: {report.total_test_support} labels")
with kpi3:
    render_kpi_card("Test Macro F1", _get_summary_metric("macro avg", "f1-score"), "Unweighted across 22 labels")
with kpi4:
    if error_summary is not None:
        render_kpi_card(
            "Test Exact-Match Rate",
            f"{error_summary.subset_accuracy:.1%}",
            f"{error_summary.exact_matches}/{error_summary.total_test_samples} test records",
        )
    else:
        render_kpi_card("Test Weighted F1", _get_summary_metric("weighted avg", "f1-score"), "Support-weighted")

st.markdown('<div class="section-header">Aggregate Test-Set Averages</div>', unsafe_allow_html=True)

summary_melted = report.summary_df.melt(
    id_vars=["label", "support"],
    value_vars=["precision", "recall", "f1-score"],
    var_name="Metric",
    value_name="Score",
)
fig_avg = px.bar(
    summary_melted,
    x="label",
    y="Score",
    color="Metric",
    barmode="group",
    color_discrete_map={
        "precision": "#0F4C81",
        "recall": "#0D9488",
        "f1-score": "#38BDF8",
    },
    text_auto=".3f",
    title="Test-Set Aggregate Precision, Recall, and F1-Score",
)
fig_avg.update_layout(
    xaxis_title="Averaging Method",
    yaxis_title="Score",
    yaxis=dict(range=[0, 1.05]),
    height=360,
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#F8FAFC",
)
st.plotly_chart(fig_avg, width="stretch")

st.markdown('<div class="section-header">Per-Label Test Metrics (22 Labels)</div>', unsafe_allow_html=True)

sort_by = st.selectbox(
    "Sort labels by:",
    options=["f1-score", "precision", "recall", "support", "label"],
    index=0,
)
sorted_df = report.per_class_df.sort_values(
    by=sort_by,
    ascending=(sort_by == "label"),
).reset_index(drop=True)

chart_col1, chart_col2 = st.columns([1.4, 1])
with chart_col1:
    fig_per_class = go.Figure()
    fig_per_class.add_trace(
        go.Bar(
            name="Precision",
            y=sorted_df["label"],
            x=sorted_df["precision"],
            orientation="h",
            marker_color="#0F4C81",
        )
    )
    fig_per_class.add_trace(
        go.Bar(
            name="Recall",
            y=sorted_df["label"],
            x=sorted_df["recall"],
            orientation="h",
            marker_color="#0D9488",
        )
    )
    fig_per_class.add_trace(
        go.Bar(
            name="F1-Score",
            y=sorted_df["label"],
            x=sorted_df["f1-score"],
            orientation="h",
            marker_color="#38BDF8",
        )
    )
    fig_per_class.update_layout(
        barmode="group",
        title="Per-Label Precision, Recall, and F1-Score (Test Split)",
        xaxis=dict(range=[0, 1.05], title="Score"),
        yaxis=dict(autorange="reversed"),
        height=680,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Noto Sans Bengali, Inter, sans-serif", size=11),
    )
    st.plotly_chart(fig_per_class, width="stretch")

with chart_col2:
    fig_support = px.bar(
        sorted_df,
        x="support",
        y="label",
        orientation="h",
        title="Test-Set Support per Label",
        color="support",
        color_continuous_scale="Teal",
    )
    fig_support.update_layout(
        yaxis=dict(autorange="reversed", title=""),
        xaxis_title="Positive Samples in Test Split",
        height=680,
        coloraxis_showscale=False,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Noto Sans Bengali, Inter, sans-serif", size=11),
    )
    st.plotly_chart(fig_support, width="stretch")

st.markdown('<div class="section-header">Complete Saved Classification Report</div>', unsafe_allow_html=True)
display_df = report.per_class_df.rename(
    columns={
        "label": "Label (Bangla)",
        "precision": "Precision",
        "recall": "Recall",
        "f1-score": "F1-Score",
        "support": "Test Support",
    }
)
st.dataframe(display_df, width="stretch", hide_index=True)

st.markdown('<div class="section-header">Observed Model Limitations</div>', unsafe_allow_html=True)
st.markdown(
    """
    - **Small Test Sample Size:** The saved test report covers 21 records (40 total label occurrences), with 1–4 positive instances per label and `0` test support for `পেশী ব্যথা`.
    - **Zero-F1 Labels on Test Split:** `ব্যাকটেরিয়া সংক্রমণ` (support 2) and `মাথাব্যথা` (support 3) recorded `0.00` F1-score in the saved test evaluation, reflecting limited training coverage and overlapping symptom phrasing.
    - **Tokenization Behavior:** The saved TF-IDF vectorizer uses scikit-learn's default word regex (`\\b\\w\\w+\\b`), which splits Bengali words around Unicode vowel signs (matras), making predictions sensitive to exact training vocabulary stems.
    - **Domain Scope:** Trained on curated Bengali `patient_symptom` texts; performance on unseen clinical notes, drug descriptions, or English queries is limited.
    """
)
