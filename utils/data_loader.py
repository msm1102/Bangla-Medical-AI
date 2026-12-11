"""Read-only data loading utilities for evaluation reports and aggregate dataset metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
DATASET_DIR = PROJECT_ROOT / "dataset"

CLASSIFICATION_REPORT_PATH = SAVED_MODELS_DIR / "final_classification_report.csv"
ERROR_ANALYSIS_PATH = SAVED_MODELS_DIR / "final_error_analysis.csv"
DATASET_XLSX_PATH = DATASET_DIR / "MedER_Manual_Review_200_Filled.xlsx"


class DataLoadError(RuntimeError):
    """Raised when evaluation reports or dataset metadata cannot be loaded safely."""


@dataclass(frozen=True)
class ClassificationReportData:
    """Parsed per-class and aggregate metrics from final_classification_report.csv."""

    per_class_df: pd.DataFrame
    summary_df: pd.DataFrame
    label_count: int
    total_test_support: int


@dataclass(frozen=True)
class ErrorAnalysisSummary:
    """Aggregate summary derived from final_error_analysis.csv without exposing raw rows."""

    total_test_samples: int
    exact_matches: int
    partial_or_mismatch: int
    subset_accuracy: float


@dataclass(frozen=True)
class DatasetSummary:
    """Aggregate, non-sensitive summary of the Excel dataset read in read-only mode."""

    row_count: int
    column_count: int
    column_names: tuple[str, ...]
    valid_label_count: int
    invalid_label_count: int
    text_type_counts: pd.DataFrame
    original_label_distribution: pd.DataFrame
    corrected_label_distribution: pd.DataFrame


def load_classification_report(report_path: Path | None = None) -> ClassificationReportData:
    """Load and structure saved_models/final_classification_report.csv."""
    path = report_path or CLASSIFICATION_REPORT_PATH
    if not path.is_file():
        raise DataLoadError("Classification report file could not be found.")

    try:
        raw_df = pd.read_csv(path)
        if raw_df.empty or len(raw_df.columns) < 5:
            raise DataLoadError("Classification report format is invalid or incomplete.")

        first_col = raw_df.columns[0]
        raw_df = raw_df.rename(columns={first_col: "label"})

        summary_rows = {"micro avg", "macro avg", "weighted avg", "samples avg"}
        is_summary = raw_df["label"].astype(str).isin(summary_rows)

        per_class_df = raw_df[~is_summary].copy().reset_index(drop=True)
        summary_df = raw_df[is_summary].copy().reset_index(drop=True)

        for col in ("precision", "recall", "f1-score", "support"):
            per_class_df[col] = pd.to_numeric(per_class_df[col], errors="coerce")
            summary_df[col] = pd.to_numeric(summary_df[col], errors="coerce")

        per_class_df["support"] = per_class_df["support"].fillna(0).astype(int)
        summary_df["support"] = summary_df["support"].fillna(0).astype(int)

        total_support = (
            int(summary_df.loc[summary_df["label"] == "micro avg", "support"].iloc[0])
            if (summary_df["label"] == "micro avg").any()
            else int(per_class_df["support"].sum())
        )

        return ClassificationReportData(
            per_class_df=per_class_df,
            summary_df=summary_df,
            label_count=len(per_class_df),
            total_test_support=total_support,
        )
    except DataLoadError:
        raise
    except Exception as exc:
        raise DataLoadError("Failed to parse the saved classification report.") from exc


def load_error_analysis_summary(error_path: Path | None = None) -> ErrorAnalysisSummary:
    """Load aggregate match counts from saved_models/final_error_analysis.csv."""
    path = error_path or ERROR_ANALYSIS_PATH
    if not path.is_file():
        raise DataLoadError("Error analysis summary file could not be found.")

    try:
        df = pd.read_csv(path)
        if "Exact_Match" not in df.columns or df.empty:
            raise DataLoadError("Error analysis file does not contain expected columns.")

        exact_flags = df["Exact_Match"].astype(bool)
        total_samples = int(len(df))
        exact_matches = int(exact_flags.sum())
        mismatches = total_samples - exact_matches
        subset_acc = exact_matches / total_samples if total_samples > 0 else 0.0

        return ErrorAnalysisSummary(
            total_test_samples=total_samples,
            exact_matches=exact_matches,
            partial_or_mismatch=mismatches,
            subset_accuracy=subset_acc,
        )
    except DataLoadError:
        raise
    except Exception as exc:
        raise DataLoadError("Failed to parse the saved error analysis file.") from exc


def _aggregate_comma_labels(series: pd.Series) -> pd.DataFrame:
    """Split comma-separated labels and compute term frequency counts."""
    exploded = (
        series.dropna()
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )
    exploded = exploded[exploded != ""]
    counts = exploded.value_counts().reset_index()
    counts.columns = ["label", "count"]
    return counts


def load_dataset_summary(dataset_path: Path | None = None) -> DatasetSummary:
    """
    Read the Excel dataset in strictly read-only mode and return aggregate metadata only.
    Individual text records are never returned so private/patient-style text is not exposed.
    """
    path = dataset_path or DATASET_XLSX_PATH
    if not path.is_file():
        raise DataLoadError("Dataset file could not be found.")

    try:
        # Read via openpyxl read_only=True or pandas read_excel without writing anything.
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = wb.active
            rows = list(sheet.iter_rows(values_only=True))
        finally:
            wb.close()

        if not rows or len(rows) < 2:
            raise DataLoadError("Dataset workbook contains no data rows.")

        headers = [str(col) for col in rows[0]]
        df = pd.DataFrame(rows[1:], columns=headers)

        required_cols = {"text_type", "label_valid", "রোগ", "corrected_disease"}
        if not required_cols.issubset(set(df.columns)):
            raise DataLoadError("Dataset does not contain expected schema columns.")

        valid_series = df["label_valid"].astype(str).str.strip().str.lower().isin({"true", "1"})
        valid_count = int(valid_series.sum())
        invalid_count = int(len(df) - valid_count)

        text_type_df = (
            df["text_type"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .value_counts()
            .reset_index()
        )
        text_type_df.columns = ["text_type", "count"]

        orig_dist = _aggregate_comma_labels(df["রোগ"])
        corr_dist = _aggregate_comma_labels(df["corrected_disease"])

        return DatasetSummary(
            row_count=int(len(df)),
            column_count=int(len(df.columns)),
            column_names=tuple(headers),
            valid_label_count=valid_count,
            invalid_label_count=invalid_count,
            text_type_counts=text_type_df,
            original_label_distribution=orig_dist,
            corrected_label_distribution=corr_dist,
        )
    except DataLoadError:
        raise
    except Exception as exc:
        raise DataLoadError("Unable to read dataset metadata safely.") from exc


@st.cache_data(show_spinner=False)
def get_cached_classification_report() -> ClassificationReportData:
    """Cached wrapper for classification report data."""
    return load_classification_report()


@st.cache_data(show_spinner=False)
def get_cached_error_analysis() -> ErrorAnalysisSummary:
    """Cached wrapper for error analysis summary."""
    return load_error_analysis_summary()


@st.cache_data(show_spinner=False)
def get_cached_dataset_summary() -> DatasetSummary:
    """Cached wrapper for read-only aggregate dataset summary."""
    return load_dataset_summary()
