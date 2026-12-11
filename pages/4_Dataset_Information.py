"""Page 4: Read-only Dataset Information and Aggregate Analytics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.data_loader import DataLoadError, get_cached_dataset_summary
from utils.ui_components import render_kpi_card

st.title("Dataset Information & Aggregate Overview")
st.caption(
    "Read-only metadata and aggregate statistics from dataset/MedER_Manual_Review_200_Filled.xlsx. "
    "Individual patient-style text records are intentionally withheld to protect data privacy."
)

try:
    summary = get_cached_dataset_summary()
except DataLoadError as exc:
    st.error(f"Dataset Loading Error: {exc}")
    st.stop()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    render_kpi_card("Dataset Shape", f"{summary.row_count} × {summary.column_count}", "Rows × Columns")
with kpi2:
    render_kpi_card(
        "Valid Labels",
        str(summary.valid_label_count),
        f"{summary.valid_label_count / summary.row_count:.1%} flagged valid",
    )
with kpi3:
    render_kpi_card(
        "Flagged Invalid",
        str(summary.invalid_label_count),
        f"{summary.invalid_label_count / summary.row_count:.1%} required correction",
    )
with kpi4:
    render_kpi_card(
        "Text Categories",
        str(len(summary.text_type_counts)),
        "Annotated text_type groups",
    )

st.markdown('<div class="section-header">Schema & Column Metadata</div>', unsafe_allow_html=True)

schema_descriptions = {
    "চিকিৎসা পাঠ্য": "Source Bengali medical reference text (e.g., drug/warning excerpts).",
    "রোগ": "Original comma-separated disease/symptom tags prior to manual review.",
    "text_type": "Content category (drug description, side-effect warning, contraindication, dosage).",
    "patient_symptom": "Curated patient-perspective Bengali symptom narrative used as model input text.",
    "label_valid": "Boolean audit flag indicating whether original tags were judged valid.",
    "corrected_disease": "Reviewed/standardized comma-separated Bengali disease/symptom labels.",
}
schema_df = pd.DataFrame(
    [
        {
            "Column Name": col,
            "Description": schema_descriptions.get(col, "Dataset column"),
        }
        for col in summary.column_names
    ]
)
st.dataframe(schema_df, width="stretch", hide_index=True)

st.markdown('<div class="section-header">Record Composition & Label Validity</div>', unsafe_allow_html=True)

dist_col1, dist_col2 = st.columns(2)
with dist_col1:
    fig_type = px.bar(
        summary.text_type_counts,
        x="text_type",
        y="count",
        color="text_type",
        text_auto=True,
        title="Distribution by Text Type",
        color_discrete_sequence=["#0F4C81", "#0D9488", "#38BDF8", "#64748B"],
    )
    fig_type.update_layout(
        showlegend=False,
        xaxis_title="Text Type",
        yaxis_title="Record Count",
        height=360,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
    )
    st.plotly_chart(fig_type, width="stretch")

with dist_col2:
    validity_df = pd.DataFrame(
        [
            {"Status": "Valid (True)", "Count": summary.valid_label_count},
            {"Status": "Invalid / Corrected (False)", "Count": summary.invalid_label_count},
        ]
    )
    fig_valid = px.pie(
        validity_df,
        names="Status",
        values="Count",
        hole=0.45,
        title="Manual Label Audit Status",
        color="Status",
        color_discrete_map={
            "Valid (True)": "#0D9488",
            "Invalid / Corrected (False)": "#94A3B8",
        },
    )
    fig_valid.update_layout(height=360, paper_bgcolor="#FFFFFF")
    st.plotly_chart(fig_valid, width="stretch")

st.markdown('<div class="section-header">Aggregate Label Distributions</div>', unsafe_allow_html=True)

label_source = st.radio(
    "Select label column to inspect:",
    options=["Corrected Labels (corrected_disease)", "Original Labels (রোগ)"],
    horizontal=True,
)
top_n = st.slider("Number of top frequent labels to display:", min_value=10, max_value=30, value=20, step=5)

active_dist = (
    summary.corrected_label_distribution
    if label_source.startswith("Corrected")
    else summary.original_label_distribution
)
top_df = active_dist.head(top_n)

fig_labels = px.bar(
    top_df,
    x="count",
    y="label",
    orientation="h",
    text_auto=True,
    title=f"Top {len(top_df)} Individual Label Terms — {label_source}",
    color="count",
    color_continuous_scale="Teal",
)
fig_labels.update_layout(
    yaxis=dict(autorange="reversed", title=""),
    xaxis_title="Occurrences Across 200 Records",
    coloraxis_showscale=False,
    height=max(420, len(top_df) * 24),
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#F8FAFC",
    font=dict(family="Noto Sans Bengali, Inter, sans-serif", size=12),
)
st.plotly_chart(fig_labels, width="stretch")

st.markdown('<div class="section-header">Dataset Limitations & Privacy Notes</div>', unsafe_allow_html=True)
st.markdown(
    """
    - **Limited Sample Size:** The manually reviewed dataset contains 200 rows; after filtering to frequent target labels (>= 3 occurrences / 22 classes), only ~107 records carry one or more target labels.
    - **Long-Tail & Label Noise:** Over 200 unique comma-separated label strings exist across the 200 rows, with 54 records marked `label_valid = False` during manual auditing.
    - **Source Text vs. Symptom Text:** Original `চিকিৎসা পাঠ্য` excerpts are mostly drug descriptions (`146` rows) and warnings (`48` rows), whereas `patient_symptom` contains mapped symptom narratives used to train the classifier.
    - **Privacy Safeguard:** This page reads the workbook in strictly read-only mode (`openpyxl(..., read_only=True)`) and displays aggregate statistics only—raw text rows are never exposed in the web UI.
    """
)
