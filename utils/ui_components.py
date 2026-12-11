"""Shared UI styling and reusable healthcare components for Streamlit pages."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
STYLES_PATH = ASSETS_DIR / "styles.css"

MEDICAL_DISCLAIMER_TEXT = (
    "This application provides AI-generated text classification results for educational "
    "and research purposes only. It does not provide medical diagnosis or treatment "
    "recommendations. The predictions may be inaccurate or incomplete. Please consult a "
    "qualified healthcare professional for medical concerns."
)

URGENT_SYMPTOM_NOTICE = (
    "If you or someone else is experiencing severe, sudden, or worsening symptoms "
    "(such as chest pain, difficulty breathing, severe bleeding, or loss of consciousness), "
    "seek prompt professional medical evaluation or emergency care rather than relying on this tool."
)


def apply_custom_styles() -> None:
    """Inject the custom healthcare CSS stylesheet and sidebar header."""
    if STYLES_PATH.is_file():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">Bangla Medical AI</div>
                <div class="sidebar-brand-sub">Healthcare Text Classification System</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Educational & Research Prototype · Verified 22-Label TF-IDF + Logistic Regression Pipeline"
        )


def render_disclaimer(include_urgent_notice: bool = False) -> None:
    """Render the mandatory medical disclaimer banner."""
    st.markdown(
        f"""
        <div class="disclaimer-box">
            <strong>Medical &amp; Research Disclaimer:</strong><br/>
            {html.escape(MEDICAL_DISCLAIMER_TEXT)}
        </div>
        """,
        unsafe_allow_html=True,
    )
    if include_urgent_notice:
        st.markdown(
            f"""
            <div class="urgent-notice-box">
                <strong>Urgent Symptom Guidance:</strong> {html.escape(URGENT_SYMPTOM_NOTICE)}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_kpi_card(label: str, value: str, note: str = "") -> None:
    """Render a clean KPI metric card."""
    note_html = f'<div class="kpi-note">{html.escape(note)}</div>' if note else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_surface_card(kicker: str, title: str, body: str) -> None:
    """Render a rounded content card."""
    st.markdown(
        f"""
        <div class="surface-card">
            <div class="card-kicker">{html.escape(kicker)}</div>
            <div class="card-title">{html.escape(title)}</div>
            <p class="card-body">{html.escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
