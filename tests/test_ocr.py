"""Unit and component tests for document ingestion, preprocessing, and OCR."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.document_processor import (
    DocumentProcessingError,
    process_document,
    validate_file_upload,
)
from backend.ocr_engine import list_available_ocr_engines, run_ocr_on_document
from backend.sample_generator import generate_all_sample_invoices


@pytest.fixture(scope="module")
def sample_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("samples")
    generate_all_sample_invoices(d)
    return d


def test_validate_file_upload_rejects_spoofed_pdf() -> None:
    with pytest.raises(DocumentProcessingError, match="PDF signature"):
        validate_file_upload("fake.pdf", b"not a real pdf binary")


def test_validate_file_upload_rejects_unsupported_extension() -> None:
    with pytest.raises(DocumentProcessingError, match="Unsupported file format"):
        validate_file_upload("malware.exe", b"MZ12345")


def test_validate_file_upload_rejects_empty_file() -> None:
    with pytest.raises(DocumentProcessingError, match="empty"):
        validate_file_upload("empty.png", b"")


def test_corrupted_pdf_handled_gracefully(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupted.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\ncorrupted-content-no-xref")
    with pytest.raises(DocumentProcessingError, match="Failed to open PDF"):
        process_document(bad_pdf, "corrupted.pdf", tmp_path / "previews", "bad01")


def test_ocr_pipeline_on_scanned_and_low_quality_and_multipage(sample_dir: Path, tmp_path: Path) -> None:
    engines = list_available_ocr_engines()
    assert any(engines.values()), "At least one OCR backend (RapidOCR or Tesseract) must be available."

    # Scanned PDF
    scanned_path = sample_dir / "06_scanned_invoice.pdf"
    doc_scanned = process_document(scanned_path, scanned_path.name, tmp_path / "prev1", "scan01")
    assert doc_scanned.page_count == 1
    assert doc_scanned.pages[0].is_scanned_estimate is True
    ocr_scanned = run_ocr_on_document(doc_scanned)
    assert "INV-50820" in ocr_scanned.full_text
    assert ocr_scanned.average_confidence > 0

    # Low-quality rotated/blurred PNG
    lq_path = sample_dir / "07_low_quality_image.png"
    doc_lq = process_document(lq_path, lq_path.name, tmp_path / "prev2", "lq01")
    ocr_lq = run_ocr_on_document(doc_lq)
    assert "INV-60045" in ocr_lq.full_text or "BlueWave" in ocr_lq.full_text

    # Multi-page PDF
    mp_path = sample_dir / "08_multipage_invoice.pdf"
    doc_mp = process_document(mp_path, mp_path.name, tmp_path / "prev3", "mp01")
    assert doc_mp.page_count == 2
    ocr_mp = run_ocr_on_document(doc_mp)
    assert "--- PAGE 1 ---" in ocr_mp.full_text
    assert "--- PAGE 2 ---" in ocr_mp.full_text
    assert "2650.00" in ocr_mp.full_text
