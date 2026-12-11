"""Entrypoint for the Bangla Medical AI multi-page Streamlit application."""

from __future__ import annotations

import streamlit as st

from utils.ui_components import apply_custom_styles

st.set_page_config(
    page_title="Bangla Medical AI | Healthcare Text Classification",
    page_icon=":material/medical_services:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_styles()

pages = [
    st.Page("pages/1_Home.py", title="Home", icon=":material/home:", default=True),
    st.Page(
        "pages/2_AI_Classification.py",
        title="AI Text Classification",
        icon=":material/psychology:",
    ),
    st.Page(
        "pages/3_Model_Performance.py",
        title="Model Performance",
        icon=":material/monitoring:",
    ),
    st.Page(
        "pages/4_Dataset_Information.py",
        title="Dataset Information",
        icon=":material/dataset:",
    ),
    st.Page(
        "pages/5_About_Project.py",
        title="About Project",
        icon=":material/info:",
    ),
]

current_page = st.navigation(pages)
current_page.run()
