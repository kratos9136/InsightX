"""Unit tests for Phase 1 validated dataset loader."""

import pytest

from backend.tools.data_loader import (
    DataLoadError,
    load_dataset_from_bytes,
    load_sample_dataset,
    validate_file_extension,
    validate_file_size,
)


def test_load_sample_dataset_succeeds():
    ds = load_sample_dataset("sales_data.csv")
    assert ds.metadata["rows"] == 54
    assert ds.metadata["columns"] == 14
    assert ds.metadata["encoding"] == "utf-8"
    assert "revenue" in ds.df.columns


def test_blocks_path_traversal():
    with pytest.raises(DataLoadError, match="Access denied"):
        load_sample_dataset("../app.py")


def test_rejects_unsupported_extension():
    with pytest.raises(DataLoadError, match="Unsupported file type"):
        validate_file_extension("malware.exe")


def test_rejects_empty_file():
    with pytest.raises(DataLoadError, match="empty"):
        validate_file_size(0)


def test_rejects_oversized_file():
    with pytest.raises(DataLoadError, match="too large"):
        validate_file_size(100 * 1024 * 1024)


def test_csv_bytes_loader_valid():
    raw = b"city,sales\nMumbai,100\nPune,200\n"
    ds = load_dataset_from_bytes(raw, "mini.csv")
    assert ds.metadata["rows"] == 2
    assert ds.metadata["columns"] == 2
