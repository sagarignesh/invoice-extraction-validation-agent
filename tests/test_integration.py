"""End-to-end integration tests across FastAPI endpoints and all 10 sample invoice scenarios."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import INVOICE_STORE, app
from backend.sample_generator import generate_all_sample_invoices


@pytest.fixture(scope="module")
def sample_files(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    sample_dir = tmp_path_factory.mktemp("integration_samples")
    return generate_all_sample_invoices(sample_dir)


def test_health_and_config_endpoints() -> None:
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "ocr_engines" in data

    res_cfg = client.get("/api/config")
    assert res_cfg.status_code == 200
    assert "config" in res_cfg.json()


def test_full_batch_processing_all_sample_scenarios(sample_files: list[Path]) -> None:
    INVOICE_STORE.clear()
    client = TestClient(app)

    files_payload = []
    for path in sample_files:
        mime = (
            "application/pdf"
            if path.suffix.lower() == ".pdf"
            else "image/png"
            if path.suffix.lower() == ".png"
            else "image/jpeg"
        )
        files_payload.append(("files", (path.name, path.read_bytes(), mime)))

    res = client.post(
        "/api/invoices/process",
        files=files_payload,
        data={"llm_provider": "rule_based", "ocr_engine": "auto"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["processed_count"] == len(sample_files)
    assert body["error_count"] == 0

    by_file = {r["standardized_invoice"]["extraction_metadata"]["source_file"]: r for r in body["results"]}

    # 1. Complete invoice -> PASS
    r1 = by_file["01_complete_invoice.pdf"]
    assert r1["validation_report"]["overall_status"] == "PASS"
    assert r1["standardized_invoice"]["invoice"]["invoice_number"] == "INV-10025"

    # 2. Missing invoice number -> ERROR
    r2 = by_file["02_missing_invoice_number.pdf"]
    assert r2["validation_report"]["overall_status"] == "ERROR"
    assert any(
        fr["field"] == "Invoice Number" and fr["status"] == "ERROR"
        for fr in r2["validation_report"]["field_results"]
    )

    # 3. Missing vendor info -> ERROR
    r3 = by_file["03_missing_vendor_info.pdf"]
    assert r3["validation_report"]["overall_status"] == "ERROR"
    assert any(
        fr["field"] == "Vendor Name" and fr["status"] == "ERROR"
        for fr in r3["validation_report"]["field_results"]
    )

    # 4. Incorrect tax calculation -> ERROR
    r4 = by_file["04_incorrect_tax_calculation.pdf"]
    assert r4["validation_report"]["overall_status"] == "ERROR"
    assert any(
        fr["field"] == "Tax Amount" and fr["status"] == "ERROR"
        for fr in r4["validation_report"]["field_results"]
    )

    # 5. Invalid date -> ERROR
    r5 = by_file["05_invalid_date.pdf"]
    assert r5["validation_report"]["overall_status"] == "ERROR"
    assert any(
        fr["field"] == "Invoice Date" and fr["status"] == "ERROR"
        for fr in r5["validation_report"]["field_results"]
    )

    # 6. Scanned PDF invoice -> extracted & validated PASS
    r6 = by_file["06_scanned_invoice.pdf"]
    assert r6["standardized_invoice"]["invoice"]["invoice_number"] == "INV-50820"
    assert r6["standardized_invoice"]["financials"]["total_amount"] == 594.0
    assert r6["validation_report"]["overall_status"] == "PASS"

    # 7. Low-quality PNG -> extracted (missing Tax ID -> WARNING)
    r7 = by_file["07_low_quality_image.png"]
    assert r7["standardized_invoice"]["invoice"]["invoice_number"] == "INV-60045"
    assert r7["validation_report"]["overall_status"] == "WARNING"

    # 8. Multi-page PDF -> extracted across pages & PASS
    r8 = by_file["08_multipage_invoice.pdf"]
    assert r8["standardized_invoice"]["extraction_metadata"]["page_count"] == 2
    assert r8["standardized_invoice"]["financials"]["total_amount"] == 2650.0
    assert r8["validation_report"]["overall_status"] == "PASS"

    # 9. Duplicate invoice numbers -> ERROR
    r9a = by_file["09_duplicate_invoice_a.pdf"]
    r9b = by_file["09_duplicate_invoice_b.pdf"]
    assert r9a["validation_report"]["overall_status"] == "ERROR"
    assert r9b["validation_report"]["overall_status"] == "ERROR"
    assert any(
        fr["field"] == "Duplicate Check" and fr["status"] == "ERROR"
        for fr in r9a["validation_report"]["field_results"]
    )

    # 10. Missing total amount (JPG) -> ERROR
    r10 = by_file["10_missing_total_amount.jpg"]
    assert r10["validation_report"]["overall_status"] == "ERROR"
    assert any(
        fr["field"] == "Total Amount" and fr["status"] == "ERROR"
        for fr in r10["validation_report"]["field_results"]
    )

    # Verify Download Endpoints (JSON, Report TXT, Report JSON, Batch CSV)
    inv_id = r1["invoice_id"]
    dl_json = client.get(f"/api/invoices/{inv_id}/download/json")
    assert dl_json.status_code == 200
    assert dl_json.json()["invoice"]["invoice_number"] == "INV-10025"

    dl_txt = client.get(f"/api/invoices/{inv_id}/download/report?format=txt")
    assert dl_txt.status_code == 200
    assert "Overall Status: PASS" in dl_txt.text

    dl_csv = client.get("/api/invoices/export/csv")
    assert dl_csv.status_code == 200
    assert "INV-10025" in dl_csv.text
