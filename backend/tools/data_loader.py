"""Validated dataset loading tool for CSV and Excel files.

Design principle:
This module does NOT import Streamlit. Keeping data logic separate from the UI
means future LangGraph agents, FastAPI endpoints, and Pytest tests can all
reuse these exact same functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

from backend.utils.config import ALLOWED_EXTENSIONS, MAX_UPLOAD_SIZE_BYTES, SAMPLE_DATA_DIR
from backend.utils.logger import get_logger

logger = get_logger(__name__)


class DataLoadError(ValueError):
    """Raised when a dataset fails validation or cannot be parsed."""


@dataclass(frozen=True)
class LoadedDataset:
    """Container holding the DataFrame together with verified metadata."""

    df: pd.DataFrame
    metadata: dict[str, Any]


def validate_file_extension(filename: str) -> str:
    """Ensure the uploaded file has an allowed extension and return it."""
    if not filename:
        raise DataLoadError("Missing file name. Please select a valid CSV or Excel file.")

    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise DataLoadError(
            f"Unsupported file type '{extension or 'none'}'. Allowed types: {allowed}."
        )
    return extension


def validate_file_size(size_bytes: int) -> None:
    """Reject empty files and files exceeding the configured upload limit."""
    if size_bytes <= 0:
        raise DataLoadError("The uploaded file is empty.")

    if size_bytes > MAX_UPLOAD_SIZE_BYTES:
        max_mb = MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
        actual_mb = size_bytes / (1024 * 1024)
        raise DataLoadError(
            f"File is too large ({actual_mb:.2f} MB). Maximum allowed size is {max_mb:.0f} MB."
        )


def _read_csv_safely(raw_bytes: bytes) -> tuple[pd.DataFrame, str]:
    """Try common text encodings so Windows/Excel CSV exports load cleanly."""
    encodings = ("utf-8", "utf-8-sig", "latin-1")
    last_error: Exception | None = None

    for encoding in encodings:
        try:
            df = pd.read_csv(BytesIO(raw_bytes), encoding=encoding)
            return df, encoding
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DataLoadError("The CSV file contains no readable rows or headers.") from exc
        except pd.errors.ParserError as exc:
            raise DataLoadError(f"Could not parse the CSV file: {exc}") from exc

    raise DataLoadError(f"Unable to decode CSV file encoding: {last_error}")


def get_excel_sheet_names(raw_bytes: bytes) -> list[str]:
    """Return sheet names from raw .xlsx bytes without loading every sheet."""
    try:
        excel_file = pd.ExcelFile(BytesIO(raw_bytes), engine="openpyxl")
        return list(excel_file.sheet_names)
    except Exception as exc:
        raise DataLoadError(f"Could not read Excel workbook sheets: {exc}") from exc


def load_dataset_from_bytes(
    raw_bytes: bytes,
    filename: str,
    sheet_name: str | None = None,
) -> LoadedDataset:
    """Validate and load a CSV or Excel dataset from raw bytes."""
    extension = validate_file_extension(filename)
    validate_file_size(len(raw_bytes))

    safe_name = Path(filename).name  # Strip any directory path sent by a client
    encoding_used: str | None = None
    selected_sheet: str | None = None

    if extension == ".csv":
        df, encoding_used = _read_csv_safely(raw_bytes)
    elif extension == ".xlsx":
        available_sheets = get_excel_sheet_names(raw_bytes)
        if not available_sheets:
            raise DataLoadError("The Excel workbook contains no sheets.")

        selected_sheet = sheet_name if sheet_name in available_sheets else available_sheets[0]
        try:
            df = pd.read_excel(BytesIO(raw_bytes), sheet_name=selected_sheet, engine="openpyxl")
        except Exception as exc:
            raise DataLoadError(f"Could not parse Excel sheet '{selected_sheet}': {exc}") from exc
    else:
        # Defensive guard (validate_file_extension already checks this)
        raise DataLoadError(f"Unsupported file type: {extension}")

    if df.empty or len(df.columns) == 0:
        raise DataLoadError("The dataset loaded successfully, but it has no rows or columns.")

    metadata: dict[str, Any] = {
        "filename": safe_name,
        "extension": extension,
        "size_kb": round(len(raw_bytes) / 1024, 2),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "sheet_name": selected_sheet,
        "encoding": encoding_used,
    }

    logger.info(
        "Loaded dataset '%s' (%d rows x %d cols, %.2f KB)",
        safe_name,
        metadata["rows"],
        metadata["columns"],
        metadata["size_kb"],
    )
    return LoadedDataset(df=df, metadata=metadata)


def load_uploaded_file(
    uploaded_file: BinaryIO,
    filename: str,
    sheet_name: str | None = None,
) -> LoadedDataset:
    """Read an uploaded file-like object (e.g., Streamlit UploadedFile) safely."""
    raw_bytes = uploaded_file.read()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    return load_dataset_from_bytes(raw_bytes, filename=filename, sheet_name=sheet_name)


def load_sample_dataset(filename: str = "sales_data.csv") -> LoadedDataset:
    """Load a dataset strictly from inside SAMPLE_DATA_DIR (blocks path traversal)."""
    base_dir = SAMPLE_DATA_DIR.resolve()
    target_path = (base_dir / filename).resolve()

    # Security check: block paths like "../../Windows/system32/..."
    if base_dir not in target_path.parents:
        logger.warning("Blocked path traversal attempt: %s", filename)
        raise DataLoadError("Access denied: only files inside sample_data/ are allowed.")

    if not target_path.is_file():
        raise DataLoadError(f"Sample dataset '{filename}' was not found in sample_data/.")

    raw_bytes = target_path.read_bytes()
    return load_dataset_from_bytes(raw_bytes, filename=target_path.name)
