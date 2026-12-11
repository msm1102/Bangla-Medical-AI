"""Prediction pipeline using the saved TF-IDF vectorizer, classifier, and label binarizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from utils.model_loader import ModelBundle

MAX_INPUT_LENGTH = 5000


class PredictionInputError(ValueError):
    """Raised when user text input or threshold parameters are invalid."""


class PredictionExecutionError(RuntimeError):
    """Raised when inference fails unexpectedly."""


@dataclass(frozen=True)
class LabelScore:
    """A single label paired with its estimated classifier score."""

    label: str
    score: float


@dataclass(frozen=True)
class PredictionResult:
    """Structured output returned by the multi-label prediction pipeline."""

    predicted_labels: tuple[LabelScore, ...]
    all_scores: tuple[LabelScore, ...]
    threshold: float
    matched_feature_count: int
    has_predictions: bool
    input_char_count: int
    contains_bengali: bool
    contains_latin: bool


def validate_input_text(text: object) -> str:
    """Validate raw user input without altering its content for the saved TF-IDF vectorizer."""
    if not isinstance(text, str):
        raise PredictionInputError("Input text must be a valid text string.")

    if not text.strip():
        raise PredictionInputError("Please enter symptom or medical text before running analysis.")

    if len(text) > MAX_INPUT_LENGTH:
        raise PredictionInputError(
            f"Input text exceeds the maximum allowed length of {MAX_INPUT_LENGTH} characters."
        )

    return text


def validate_threshold(threshold: float) -> float:
    """Validate that the classification score threshold falls within (0.0, 1.0]."""
    try:
        numeric = float(threshold)
    except (TypeError, ValueError) as exc:
        raise PredictionInputError("Threshold must be a numeric value.") from exc

    if np.isnan(numeric) or numeric <= 0.0 or numeric > 1.0:
        raise PredictionInputError("Threshold must be greater than 0.0 and at most 1.0.")

    return numeric


def _detect_scripts(text: str) -> tuple[bool, bool]:
    """Detect whether the text contains Bengali (U+0980..U+09FF) and/or Latin characters."""
    has_bengali = any("\u0980" <= ch <= "\u09ff" for ch in text)
    has_latin = any(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in text)
    return has_bengali, has_latin


def predict_labels(
    text: str,
    bundle: ModelBundle,
    threshold: float = 0.4,
) -> PredictionResult:
    """
    Run the exact inference pipeline:
    Validation -> Saved TF-IDF Vectorizer -> Logistic Regression predict_proba()
    -> Thresholding -> MultiLabelBinarizer inverse_transform() -> Score-sorted output.
    """
    raw_text = validate_input_text(text)
    valid_threshold = validate_threshold(threshold)
    has_bengali, has_latin = _detect_scripts(raw_text)

    try:
        # Pass raw text directly so the saved vectorizer's exact tokenization/vocabulary applies.
        features = bundle.vectorizer.transform([raw_text])
        matched_feature_count = int(features.nnz)

        probabilities = bundle.classifier.predict_proba(features)[0]
        binary_matrix = (probabilities >= valid_threshold).astype(int).reshape(1, -1)

        # Use MultiLabelBinarizer.inverse_transform() as part of the verified pipeline.
        inverse_tuples: Iterable[tuple[str, ...]] = bundle.label_binarizer.inverse_transform(
            binary_matrix
        )
        selected_set = set(next(iter(inverse_tuples), ()))

        classes = bundle.labels
        score_map = {label: float(prob) for label, prob in zip(classes, probabilities)}

        predicted_sorted = tuple(
            LabelScore(label=label, score=score_map[label])
            for label in sorted(selected_set, key=lambda item: score_map[item], reverse=True)
        )
        all_sorted = tuple(
            LabelScore(label=label, score=score)
            for label, score in sorted(score_map.items(), key=lambda pair: pair[1], reverse=True)
        )

        return PredictionResult(
            predicted_labels=predicted_sorted,
            all_scores=all_sorted,
            threshold=valid_threshold,
            matched_feature_count=matched_feature_count,
            has_predictions=len(predicted_sorted) > 0,
            input_char_count=len(raw_text),
            contains_bengali=has_bengali,
            contains_latin=has_latin,
        )
    except (PredictionInputError, PredictionExecutionError):
        raise
    except Exception as exc:
        raise PredictionExecutionError(
            "An error occurred while generating model predictions. Please verify the input and try again."
        ) from exc
