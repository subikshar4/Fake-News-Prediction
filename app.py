"""Streamlit interface for the trained fake news classifier."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.prediction import load_model_artifacts, predict_news
from src.train_model import MODELS_DIR, OUTPUTS_DIR

PROJECT_ROOT = Path(__file__).resolve().parent
EVALUATION_PATH = OUTPUTS_DIR / "evaluation_results.json"
DATASET_SUMMARY_PATH = OUTPUTS_DIR / "dataset_summary.json"

st.set_page_config(page_title="Fake News Detection", page_icon="📰", layout="wide")
st.title("Fake News Detection")
st.write(
    "Explore how NLP and machine-learning models classify news articles based on "
    "patterns learned from a labeled dataset."
)
st.info(
    "This application predicts whether news resembles real or fake examples in its "
    "training dataset. It does not independently verify the factual accuracy of news."
)


@st.cache_resource
def get_model_artifacts():
    return load_model_artifacts(MODELS_DIR)


def clear_article() -> None:
    st.session_state["article_text"] = ""
    st.session_state.pop("prediction_result", None)
    st.session_state.pop("prediction_error", None)


def reset_prediction() -> None:
    st.session_state.pop("prediction_result", None)
    st.session_state.pop("prediction_error", None)


left, right = st.columns([3, 1])
with left:
    st.text_area(
        "News article",
        key="article_text",
        height=250,
        placeholder="Paste the article title and text here...",
    )
    predict_col, clear_col, reset_col = st.columns([1, 1, 1])
    with predict_col:
        if st.button("Predict", type="primary", use_container_width=True):
            article = st.session_state.get("article_text", "")
            try:
                model, vectorizer = get_model_artifacts()
                st.session_state["prediction_result"] = predict_news(
                    article, model, vectorizer
                )
                st.session_state.pop("prediction_error", None)
            except (FileNotFoundError, ValueError, OSError) as error:
                st.session_state["prediction_error"] = str(error)
                st.session_state.pop("prediction_result", None)
    with clear_col:
        st.button("Clear", on_click=clear_article, use_container_width=True)
    with reset_col:
        st.button("Reset result", on_click=reset_prediction, use_container_width=True)

    if st.session_state.get("prediction_error"):
        st.error(st.session_state["prediction_error"])
    result = st.session_state.get("prediction_result")
    if result == "REAL":
        st.success("Prediction: REAL")
    elif result == "FAKE":
        st.warning("Prediction: FAKE")

with right:
    st.subheader("Project status")
    if (MODELS_DIR / "fake_news_model.pkl").is_file() and (
        MODELS_DIR / "tfidf_vectorizer.pkl"
    ).is_file():
        st.success("Trained model is ready.")
    else:
        st.warning("Train the models before making predictions.")
        st.code("python -m src.train_model", language="powershell")

st.divider()
st.header("Evaluation and dataset")
if EVALUATION_PATH.is_file():
    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    st.caption(
        "Metrics are measured on the held-out test split. FAKE is the positive class "
        "for precision, recall, and F1."
    )
    metric_names = ["accuracy", "precision", "recall", "f1_score"]
    metric_columns = st.columns(len(metric_names))
    best_metrics = evaluation["results"][evaluation["best_model"]]
    for column, name in zip(metric_columns, metric_names):
        column.metric(name.replace("_", " ").title(), f"{best_metrics[name]:.3f}")
    st.write(f"Selected model: **{evaluation['best_model']}**")
    comparison = pd.DataFrame(evaluation["results"]).T[
        ["accuracy", "precision", "recall", "f1_score"]
    ]
    st.subheader("Model comparison")
    st.bar_chart(comparison)
    if (OUTPUTS_DIR / "model_comparison.png").is_file():
        st.image(str(OUTPUTS_DIR / "model_comparison.png"), caption="Test-set model metrics")
    if (OUTPUTS_DIR / "confusion_matrix.png").is_file():
        st.image(str(OUTPUTS_DIR / "confusion_matrix.png"), caption="Best model confusion matrix")
else:
    st.info("Evaluation metrics will appear here after you train the models.")

if DATASET_SUMMARY_PATH.is_file():
    summary = json.loads(DATASET_SUMMARY_PATH.read_text(encoding="utf-8"))
    st.subheader("Dataset statistics")
    stat_columns = st.columns(3)
    stat_columns[0].metric("Cleaned articles", summary["rows_after_cleaning"])
    stat_columns[1].metric(
        "REAL articles", summary["class_distribution"].get("REAL", 0)
    )
    stat_columns[2].metric(
        "FAKE articles", summary["class_distribution"].get("FAKE", 0)
    )
    distribution_path = OUTPUTS_DIR / "news_distribution.png"
    if distribution_path.is_file():
        st.image(str(distribution_path), caption="News class distribution")

st.caption("Model outputs depend on the dataset and are not a fact-checking service.")
