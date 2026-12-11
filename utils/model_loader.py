"""Model loading and validation utilities for the verified Bangla Medical AI bundle."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

CLASSIFIER_FILENAME = "final_logistic_regression_model.pkl"
VECTORIZER_FILENAME = "final_tfidf_vectorizer.pkl"
LABEL_BINARIZER_FILENAME = "final_label_binarizer.pkl"

EXPECTED_FEATURE_COUNT = 689
EXPECTED_LABEL_COUNT = 22
DEFAULT_THRESHOLD = 0.4


class ModelLoadError(RuntimeError):
    """Raised when one or more model artifacts are missing, corrupted, or incompatible."""


@dataclass(frozen=True)
class ModelBundle:
    """Container for the verified classifier, vectorizer, label binarizer, and metadata."""

    classifier: Any
    vectorizer: Any
    label_binarizer: Any
    model_name: str
    feature_count: int
    label_count: int
    labels: tuple[str, ...]
    default_threshold: float
    serialized_sklearn_version: str
    runtime_sklearn_version: str
    version_warning_present: bool


def _validate_artifact_paths(models_dir: Path) -> tuple[Path, Path, Path]:
    """Verify that all three required model artifact files exist."""
    classifier_path = models_dir / CLASSIFIER_FILENAME
    vectorizer_path = models_dir / VECTORIZER_FILENAME
    binarizer_path = models_dir / LABEL_BINARIZER_FILENAME

    missing = [
        path.name
        for path in (classifier_path, vectorizer_path, binarizer_path)
        if not path.is_file()
    ]
    if missing:
        raise ModelLoadError(
            "Required model artifact file(s) are missing from the models directory: "
            + ", ".join(missing)
        )
    return classifier_path, vectorizer_path, binarizer_path


def _validate_bundle_compatibility(
    classifier: Any,
    vectorizer: Any,
    label_binarizer: Any,
) -> tuple[int, int]:
    """Ensure the loaded classifier, vectorizer, and label binarizer form a compatible pipeline."""
    if not hasattr(classifier, "predict_proba") or not hasattr(classifier, "n_features_in_"):
        raise ModelLoadError("Loaded classifier does not expose required prediction interfaces.")

    if not hasattr(vectorizer, "transform") or not hasattr(vectorizer, "vocabulary_"):
        raise ModelLoadError("Loaded TF-IDF vectorizer is missing transform or vocabulary state.")

    if not hasattr(label_binarizer, "inverse_transform") or not hasattr(
        label_binarizer, "classes_"
    ):
        raise ModelLoadError("Loaded label binarizer is missing required class mapping attributes.")

    classifier_features = int(classifier.n_features_in_)
    vectorizer_features = len(vectorizer.vocabulary_)
    if classifier_features != vectorizer_features:
        raise ModelLoadError(
            f"Feature dimension mismatch between classifier ({classifier_features}) "
            f"and vectorizer ({vectorizer_features})."
        )

    classifier_classes = len(getattr(classifier, "classes_", []))
    binarizer_classes = len(label_binarizer.classes_)
    if classifier_classes != binarizer_classes or binarizer_classes == 0:
        raise ModelLoadError(
            f"Label count mismatch between classifier ({classifier_classes}) "
            f"and label binarizer ({binarizer_classes})."
        )

    if classifier_features != EXPECTED_FEATURE_COUNT or binarizer_classes != EXPECTED_LABEL_COUNT:
        raise ModelLoadError(
            f"Loaded artifacts ({classifier_features} features, {binarizer_classes} labels) "
            f"do not match the verified {EXPECTED_FEATURE_COUNT}-feature / "
            f"{EXPECTED_LABEL_COUNT}-label bundle."
        )

    return classifier_features, binarizer_classes


def load_verified_model_bundle(models_dir: Path | None = None) -> ModelBundle:
    """Load and validate the verified Logistic Regression + TF-IDF + MultiLabelBinarizer bundle."""
    target_dir = models_dir or MODELS_DIR
    classifier_path, vectorizer_path, binarizer_path = _validate_artifact_paths(target_dir)

    import sklearn

    version_warning_present = False
    serialized_version = "1.6.1"

    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            classifier = joblib.load(classifier_path)
            vectorizer = joblib.load(vectorizer_path)
            label_binarizer = joblib.load(binarizer_path)

        for item in caught_warnings:
            msg = str(item.message)
            if "InconsistentVersionWarning" in type(item.message).__name__ or "version" in msg.lower():
                version_warning_present = True
                if "1.6.1" in msg:
                    serialized_version = "1.6.1"
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(
            "Unable to deserialize the saved model artifacts. Verify artifact integrity and dependencies."
        ) from exc

    feature_count, label_count = _validate_bundle_compatibility(
        classifier=classifier,
        vectorizer=vectorizer,
        label_binarizer=label_binarizer,
    )

    return ModelBundle(
        classifier=classifier,
        vectorizer=vectorizer,
        label_binarizer=label_binarizer,
        model_name="OneVsRest Logistic Regression (TF-IDF)",
        feature_count=feature_count,
        label_count=label_count,
        labels=tuple(str(label) for label in label_binarizer.classes_),
        default_threshold=DEFAULT_THRESHOLD,
        serialized_sklearn_version=serialized_version,
        runtime_sklearn_version=sklearn.__version__,
        version_warning_present=version_warning_present,
    )


@st.cache_resource(show_spinner=False)
def get_cached_model_bundle() -> ModelBundle:
    """Return a Streamlit-cached instance of the verified model bundle."""
    return load_verified_model_bundle()
