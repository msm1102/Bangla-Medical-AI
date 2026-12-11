"""Page 5: About Project, Architecture, Limitations, and Team Placeholders."""

from __future__ import annotations

import streamlit as st

from utils.ui_components import render_disclaimer, render_surface_card

st.title("About the Project")
st.caption(
    "Bangla Medical AI – Healthcare Text Classification System (Academic & Research Prototype)"
)

st.markdown('<div class="section-header">Project Overview & Problem Statement</div>', unsafe_allow_html=True)
st.markdown(
    """
    **Overview:** Bangla Medical AI is an academic and research prototype demonstrating how
    classical NLP feature extraction (TF-IDF) combined with multi-label supervised classification
    (`OneVsRestClassifier` with `LogisticRegression`) can categorize patient-reported Bengali
    symptom descriptions into 22 healthcare labels.

    **Problem Statement:** Bengali healthcare text classification faces scarce annotated multi-label
    datasets, inconsistent symptom/disease terminology, and morphology/Unicode tokenization challenges.
    Many patients describe multiple overlapping symptoms in a single narrative rather than a single
    isolated condition, requiring multi-label classification rather than single-class prediction.
    """
)

st.markdown('<div class="section-header">Objectives</div>', unsafe_allow_html=True)
obj_col1, obj_col2 = st.columns(2)
with obj_col1:
    render_surface_card(
        kicker="Objective 1",
        title="Multi-Label Bengali Symptom Categorization",
        body=(
            "Identify one or multiple relevant healthcare labels from free-text symptom "
            "narratives using a reproducible, threshold-configurable ML pipeline."
        ),
    )
with obj_col2:
    render_surface_card(
        kicker="Objective 2",
        title="Transparent Evaluation & Safety",
        body=(
            "Present estimated classifier scores transparently alongside saved test-set metrics, "
            "dataset limitations, and strict non-diagnostic disclaimers."
        ),
    )

st.markdown('<div class="section-header">Machine Learning Workflow & Model Information</div>', unsafe_allow_html=True)
st.markdown(
    """
    1. **Input Validation:** Raw user text is validated for non-empty content and length limits without altering tokens expected by the saved vectorizer.
    2. **TF-IDF Vectorization:** `final_tfidf_vectorizer.pkl` transforms text into a **689-feature** unigram/bigram TF-IDF vector (`sublinear_tf=True`).
    3. **Multi-Label Classification:** `final_logistic_regression_model.pkl` (`OneVsRestClassifier` wrapping 22 balanced `LogisticRegression` estimators) outputs per-label scores via `predict_proba()`.
    4. **Thresholding & Label Decoding:** Scores >= threshold (default **0.40**) are decoded via `final_label_binarizer.pkl` (`MultiLabelBinarizer.inverse_transform()`) and sorted by estimated score.

    > **Important Training Domain Limitation:** The verified model was trained specifically on **`patient_symptom`-style Bengali text** (patient-perspective symptom descriptions), **not** on general drug descriptions (`চিকিৎসা পাঠ্য`), English clinical notes, or formal medical literature. Inputs outside this domain may match few or zero TF-IDF vocabulary features.
    """
)

st.markdown('<div class="section-header">Technologies Used</div>', unsafe_allow_html=True)
tech_col1, tech_col2, tech_col3 = st.columns(3)
with tech_col1:
    render_surface_card(
        kicker="ML & NLP",
        title="Scikit-learn & Joblib",
        body="TfidfVectorizer, OneVsRestClassifier, LogisticRegression, MultiLabelBinarizer, Joblib.",
    )
with tech_col2:
    render_surface_card(
        kicker="Data & Visualization",
        title="Pandas, NumPy & Plotly",
        body="Read-only OpenPyXL/Pandas analytics and interactive Plotly charts.",
    )
with tech_col3:
    render_surface_card(
        kicker="Web Interface",
        title="Streamlit Multi-Page App",
        body="Modular multi-page UI with custom healthcare CSS and cached resource loading.",
    )

st.markdown('<div class="section-header">Dataset Summary</div>', unsafe_allow_html=True)
st.markdown(
    """
    - **Source File:** `dataset/MedER_Manual_Review_200_Filled.xlsx` (200 manually audited records, 6 columns).
    - **Label Auditing:** Includes original labels (`রোগ`), validity flags (`label_valid`: 146 valid, 54 invalid), and corrected labels (`corrected_disease`).
    - **Target Scope:** The final verified model covers **22** frequent Bengali healthcare labels derived from the reviewed corpus.
    """
)

st.markdown('<div class="section-header">Project Team (Editable Placeholders)</div>', unsafe_allow_html=True)
team_col1, team_col2, team_col3 = st.columns(3)
with team_col1:
    render_surface_card(
        kicker="Team Member 1",
        title="[Student Name Placeholder]",
        body="Role: ML Engineering & Dataset Curation · ID: [Student ID] · [Email Placeholder]",
    )
with team_col2:
    render_surface_card(
        kicker="Team Member 2",
        title="[Student Name Placeholder]",
        body="Role: NLP & Model Evaluation · ID: [Student ID] · [Email Placeholder]",
    )
with team_col3:
    render_surface_card(
        kicker="Supervisor / Advisor",
        title="[Faculty Advisor Placeholder]",
        body="Department of [Department Name] · [University / Institution Placeholder]",
    )

render_disclaimer(include_urgent_notice=True)
