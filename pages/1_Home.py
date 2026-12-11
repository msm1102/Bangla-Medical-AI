"""Page 1: Home / Dashboard."""

from __future__ import annotations

import streamlit as st

from utils.model_loader import ModelLoadError, get_cached_model_bundle
from utils.ui_components import render_disclaimer, render_kpi_card, render_surface_card

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">Academic &amp; Research Prototype</div>
        <h1 class="hero-title">Bangla Medical AI – Healthcare Text Classification System</h1>
        <p class="hero-subtitle">
            A multi-label natural language classification interface powered by a verified
            TF-IDF + One-vs-Rest Logistic Regression pipeline for categorizing Bengali
            patient symptom narratives across 22 healthcare labels.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Load verified model metadata safely for dashboard KPIs
model_status = "Verified"
label_count_str = "22"
feature_count_str = "689"
threshold_str = "0.40"

try:
    bundle = get_cached_model_bundle()
    label_count_str = str(bundle.label_count)
    feature_count_str = str(bundle.feature_count)
    threshold_str = f"{bundle.default_threshold:.2f}"
except ModelLoadError:
    model_status = "Unavailable"

kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
with kpi_col1:
    render_kpi_card("Active Model Status", model_status, "OneVsRest Logistic Regression")
with kpi_col2:
    render_kpi_card("Target Labels", label_count_str, "Multi-label Bengali categories")
with kpi_col3:
    render_kpi_card("TF-IDF Features", feature_count_str, "Word unigrams & bigrams")
with kpi_col4:
    render_kpi_card("Default Threshold", threshold_str, "Configurable score cutoff")

st.markdown('<div class="section-header">Quick Actions</div>', unsafe_allow_html=True)

cta_col1, cta_col2, cta_col3 = st.columns([1.4, 1, 1])
with cta_col1:
    if st.button(
        "Launch AI Text Classification",
        type="primary",
        width="stretch",
        icon=":material/psychology:",
    ):
        st.switch_page("pages/2_AI_Classification.py")
with cta_col2:
    if st.button(
        "View Model Performance",
        width="stretch",
        icon=":material/monitoring:",
    ):
        st.switch_page("pages/3_Model_Performance.py")
with cta_col3:
    if st.button(
        "Explore Dataset Overview",
        width="stretch",
        icon=":material/dataset:",
    ):
        st.switch_page("pages/4_Dataset_Information.py")

st.markdown('<div class="section-header">System Capabilities</div>', unsafe_allow_html=True)

feat_col1, feat_col2 = st.columns(2)
with feat_col1:
    render_surface_card(
        kicker="NLP Inference",
        title="Multi-Label Symptom Text Classification",
        body=(
            "Classifies Bengali and English symptom inputs using the exact saved TF-IDF "
            "vectorizer and 22 binary Logistic Regression estimators, returning all labels "
            "whose estimated classifier scores meet the configured threshold."
        ),
    )
with feat_col2:
    render_surface_card(
        kicker="Interpretability",
        title="Ranked Classifier Scores & Threshold Control",
        body=(
            "Adjust the classification cutoff interactively (default 0.40) and inspect "
            "ranked estimated classifier scores across all 22 target labels in both "
            "card and Plotly chart views."
        ),
    )

st.write("")
feat_col3, feat_col4 = st.columns(2)
with feat_col3:
    render_surface_card(
        kicker="Evaluation",
        title="Saved Test-Set Evaluation Reporting",
        body=(
            "Reviews precision, recall, F1-score, and support directly from the saved "
            "classification report and error analysis artifacts without fabricating metrics."
        ),
    )
with feat_col4:
    render_surface_card(
        kicker="Data Governance",
        title="Privacy-Preserving Dataset Analytics",
        body=(
            "Reads dataset metadata in strictly read-only mode and presents aggregate "
            "schema, validity counts, and label distributions without exposing raw records."
        ),
    )

render_disclaimer(include_urgent_notice=False)
