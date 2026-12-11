"""Page 2: AI Text Classification using the verified 689-feature, 22-label bundle."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.model_loader import ModelBundle, ModelLoadError, get_cached_model_bundle
from utils.predictor import (
    PredictionExecutionError,
    PredictionInputError,
    PredictionResult,
    predict_labels,
)
from utils.ui_components import render_disclaimer, render_kpi_card

EXAMPLES: dict[str, str] = {
    "Bangla Multi-Symptom (Respiratory)": (
        "গত এক সপ্তাহ ধরে আমার প্রচণ্ড কাশি ও বুকে ব্যথা হচ্ছে, সাথে তীব্র জ্বরও রয়েছে। "
        "শ্বাস নিতে খুব কষ্ট হচ্ছে এবং নিউমোনিয়া বা শ্বাসযন্ত্রের সংক্রমণের মতো অনুভূত হচ্ছে।"
    ),
    "Bangla Gastric / Acid Reflux": (
        "খাওয়ার পর বুক ও পেটের উপরের অংশে প্রচণ্ড জ্বালাপোড়া করে এবং টক ঢেঁকুর ওঠে। "
        "অনেকদিন ধরে পেপটিক আলসার ও জিইআরডি-র মতো গ্যাস্ট্রিক সমস্যায় ভুগছি।"
    ),
    "Bangla Allergy & Skin": (
        "কয়েকদিন ধরে নাক দিয়ে অনবরত পানি পড়ছে আর একটানা হাঁচি হচ্ছে। "
        "ত্বকেও লাল হয়ে চুলকানি ও অ্যালার্জির সমস্যা দেখা দিয়েছে।"
    ),
    "English Symptom Query": (
        "I have had a high fever, persistent cough, headache, and chest discomfort for three days."
    ),
}


def _set_example_text(sample_text: str) -> None:
    st.session_state["classification_input"] = sample_text
    st.session_state["last_prediction_result"] = None
    st.session_state["last_analyzed_text"] = None
    st.session_state["last_input_error"] = None


def _clear_input() -> None:
    st.session_state["classification_input"] = ""
    st.session_state["last_prediction_result"] = None
    st.session_state["last_analyzed_text"] = None
    st.session_state["last_input_error"] = None


def _render_score_chart(result: PredictionResult) -> None:
    top_scores = list(result.all_scores[:10])
    df_chart = pd.DataFrame(
        [{"label": item.label, "score": item.score} for item in reversed(top_scores)]
    )
    colors = [
        "#0D9488" if score >= result.threshold else "#94A3B8"
        for score in df_chart["score"]
    ]

    fig = go.Figure(
        go.Bar(
            x=df_chart["score"],
            y=df_chart["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{val:.3f}" for val in df_chart["score"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Estimated Score: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=result.threshold,
        line_width=2,
        line_dash="dash",
        line_color="#0F4C81",
        annotation_text=f"Threshold ({result.threshold:.2f})",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Top 10 Labels by Estimated Classifier Score",
        xaxis_title="Estimated Classifier Score (0.00 – 1.00)",
        yaxis_title="",
        xaxis=dict(range=[0, 1.08]),
        height=400,
        margin=dict(l=10, r=25, t=45, b=35),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Noto Sans Bengali, Inter, sans-serif", size=12, color="#0F172A"),
    )
    st.plotly_chart(fig, width="stretch")


st.title("AI Healthcare Text Classification")
st.caption(
    "Enter a Bengali or English symptom description to classify against 22 healthcare labels "
    "using the verified TF-IDF + One-vs-Rest Logistic Regression pipeline."
)

# Load verified model bundle
bundle: ModelBundle | None = None
try:
    bundle = get_cached_model_bundle()
except ModelLoadError as exc:
    st.error(f"Model Loading Error: {exc}")
    render_disclaimer(include_urgent_notice=True)
    st.stop()

if bundle.version_warning_present:
    st.info(
        f"Compatibility note: Model artifacts were serialized under scikit-learn "
        f"{bundle.serialized_sklearn_version} and are running on scikit-learn "
        f"{bundle.runtime_sklearn_version}. Pipeline outputs have been verified."
    )

# Verified pipeline summary strip
meta_col1, meta_col2, meta_col3 = st.columns(3)
with meta_col1:
    render_kpi_card("Verified Classifier", "OneVsRest Logistic Regression", "Primary approved model")
with meta_col2:
    render_kpi_card("Vectorizer Dimensions", f"{bundle.feature_count} features", "Saved TF-IDF vocabulary")
with meta_col3:
    render_kpi_card("Target Label Space", f"{bundle.label_count} labels", "Multi-label classification")

if "classification_input" not in st.session_state:
    st.session_state["classification_input"] = ""
if "last_prediction_result" not in st.session_state:
    st.session_state["last_prediction_result"] = None
if "last_analyzed_text" not in st.session_state:
    st.session_state["last_analyzed_text"] = None
if "last_input_error" not in st.session_state:
    st.session_state["last_input_error"] = None

st.markdown('<div class="section-header">Symptom / Medical Text Input</div>', unsafe_allow_html=True)

st.write("Quick Example Inputs:")
ex_cols = st.columns(len(EXAMPLES))
for idx, (btn_label, sample_text) in enumerate(EXAMPLES.items()):
    with ex_cols[idx]:
        st.button(
            btn_label,
            key=f"example_btn_{idx}",
            width="stretch",
            on_click=_set_example_text,
            args=(sample_text,),
        )

user_text = st.text_area(
    "Enter patient symptom description (Bengali or English):",
    key="classification_input",
    height=150,
    placeholder=(
        "উদাহরণ: গত দুই দিন ধরে প্রচণ্ড জ্বর, মাথাব্যথা এবং কাশি হচ্ছে...\n"
        "Or type an English symptom description..."
    ),
)

ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2.2, 1, 1])
with ctrl_col1:
    threshold = st.slider(
        "Classification Score Threshold",
        min_value=0.10,
        max_value=0.90,
        value=bundle.default_threshold,
        step=0.05,
        help=(
            "Labels with an estimated classifier score greater than or equal to this "
            "threshold are returned. Default verified threshold is 0.40."
        ),
    )
with ctrl_col2:
    st.write("")
    st.write("")
    analyze_clicked = st.button(
        "Analyze Text",
        type="primary",
        width="stretch",
        icon=":material/search_insights:",
    )
with ctrl_col3:
    st.write("")
    st.write("")
    st.button(
        "Clear Input",
        width="stretch",
        icon=":material/backspace:",
        on_click=_clear_input,
    )

if analyze_clicked:
    st.session_state["last_input_error"] = None
    if not user_text.strip():
        st.session_state["last_prediction_result"] = None
        st.session_state["last_analyzed_text"] = None
        st.session_state["last_input_error"] = (
            "Input text is empty. Please enter a symptom or medical text description before analyzing."
        )
    else:
        with st.spinner("Running TF-IDF vectorization and multi-label classification..."):
            try:
                st.session_state["last_prediction_result"] = predict_labels(
                    text=user_text,
                    bundle=bundle,
                    threshold=threshold,
                )
                st.session_state["last_analyzed_text"] = user_text
            except PredictionInputError as exc:
                st.session_state["last_prediction_result"] = None
                st.session_state["last_analyzed_text"] = None
                st.session_state["last_input_error"] = str(exc)
            except PredictionExecutionError as exc:
                st.session_state["last_prediction_result"] = None
                st.session_state["last_analyzed_text"] = None
                st.session_state["last_input_error"] = str(exc)
elif (
    st.session_state["last_prediction_result"] is not None
    and st.session_state["last_analyzed_text"] == user_text
    and abs(st.session_state["last_prediction_result"].threshold - threshold) > 1e-9
):
    try:
        st.session_state["last_prediction_result"] = predict_labels(
            text=user_text,
            bundle=bundle,
            threshold=threshold,
        )
    except (PredictionInputError, PredictionExecutionError):
        pass

if st.session_state["last_input_error"]:
    st.warning(st.session_state["last_input_error"])

result: PredictionResult | None = st.session_state["last_prediction_result"]
if result is not None:
    # Re-slice cleanly if user adjusted slider after running or keep synced on next analyze
    st.markdown('<div class="section-header">Classification Results</div>', unsafe_allow_html=True)

    if result.matched_feature_count == 0:
        if result.contains_latin and not result.contains_bengali:
            st.warning(
                "No saved TF-IDF vocabulary tokens matched this English input (0/689 features matched). "
                "The saved vectorizer was trained exclusively on Bengali patient_symptom texts, so pure "
                "English inputs receive baseline intercept-only classifier scores."
            )
        else:
            st.info(
                "No saved TF-IDF vocabulary tokens matched the entered text (0/689 features matched). "
                "Try describing symptoms in Bengali using common symptom terms."
            )

    res_col1, res_col2 = st.columns([1, 1.35])

    with res_col1:
        st.subheader("Predicted Labels")
        st.caption(
            f"Showing labels with estimated classifier score >= {result.threshold:.2f} "
            f"(Matched TF-IDF features: {result.matched_feature_count})"
        )
        if not result.has_predictions:
            st.info(
                f"No label was predicted at threshold {result.threshold:.2f}. "
                "Try lowering the threshold or adding clearer Bengali symptom details."
            )
            top_candidate = result.all_scores[0]
            st.caption(
                f"Highest sub-threshold score: {top_candidate.label} "
                f"(Estimated Classifier Score: {top_candidate.score:.3f})"
            )
        else:
            for rank, item in enumerate(result.predicted_labels, start=1):
                st.markdown(
                    f"""
                    <div class="pred-row-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
                            <span class="pred-label-title">#{rank} &nbsp; {html.escape(item.label)}</span>
                            <span class="pred-score-pill">Estimated Score: {item.score:.3f}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with res_col2:
        _render_score_chart(result)

    with st.expander("View All 22 Estimated Classifier Scores (Ranked)"):
        scores_df = pd.DataFrame(
            [
                {
                    "Rank": idx,
                    "Predicted Label (Bangla)": item.label,
                    "Estimated Classifier Score": round(item.score, 4),
                    "Meets Threshold": "Yes" if item.score >= result.threshold else "No",
                }
                for idx, item in enumerate(result.all_scores, start=1)
            ]
        )
        st.dataframe(scores_df, width="stretch", hide_index=True)

render_disclaimer(include_urgent_notice=True)
