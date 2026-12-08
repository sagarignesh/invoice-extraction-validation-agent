"""Unit tests for the independent Decimal invoice validation engine."""

from __future__ import annotations

from backend.validation_engine import build_duplicate_index, validate_invoice
from schemas.invoice_schema import (
    CustomerInfo,
    ExtractionMetadata,
    FinancialInfo,
    InvoiceHeader,
    LineItem,
    StandardizedInvoice,
    ValidationStatus,
    VendorInfo,
)


def _base_valid_invoice(**overrides) -> StandardizedInvoice:
    data = {
        "invoice": InvoiceHeader(
            invoice_number="INV-10025",
            invoice_date="2026-12-01",
            due_date="2026-12-31",
            purchase_order_number="PO-10",
            currency="USD",
        ),
        "vendor": VendorInfo(
            name="ABC Technologies",
            address="New York, USA",
            email="billing@example.com",
            phone="1234567890",
            tax_id="US-123456789",
        ),
        "customer": CustomerInfo(
            name="XYZ Corporation",
            address="New Jersey, USA",
            tax_id="US-987654321",
        ),
        "financials": FinancialInfo(
            subtotal=1000.00,
            tax_rate=8.0,
            tax_amount=80.00,
            discount=0.00,
            shipping=0.00,
            total_amount=1080.00,
            amount_due=1080.00,
        ),
        "line_items": [
            LineItem(
                description="Software Services",
                quantity=2,
                unit_price=500.00,
                tax_rate=8.0,
                line_total=1000.00,
            )
        ],
        "extraction_metadata": ExtractionMetadata(
            source_file="invoice.pdf",
            ocr_engine="RapidOCR",
            extraction_status="completed",
            ocr_confidence=96.0,
        ),
    }
    data.update(overrides)
    return StandardizedInvoice(**data)


def test_complete_valid_invoice_passes() -> None:
    inv = _base_valid_invoice()
    report = validate_invoice(inv, "id-1")
    assert report.overall_status == ValidationStatus.PASS
    assert report.error_count == 0
    assert report.warning_count == 0


def test_missing_tax_id_gives_warning_or_error_by_config() -> None:
    inv = _base_valid_invoice(vendor=VendorInfo(name="ABC", address="NY", tax_id=None))
    rep_warn = validate_invoice(inv, "id-2", require_tax_id=False)
    assert rep_warn.overall_status == ValidationStatus.WARNING
    assert rep_warn.warning_count == 1

    rep_err = validate_invoice(inv, "id-2", require_tax_id=True)
    assert rep_err.overall_status == ValidationStatus.ERROR
    assert rep_err.error_count == 1


def test_incorrect_tax_and_total_calculations_caught() -> None:
    inv = _base_valid_invoice(
        financials=FinancialInfo(
            subtotal=1000.00,
            tax_rate=20.0,
            tax_amount=120.00,  # Should be 200.00
            discount=0.0,
            shipping=0.0,
            total_amount=1120.00,
            amount_due=1120.00,
        )
    )
    report = validate_invoice(inv, "id-3")
    assert report.overall_status == ValidationStatus.ERROR
    tax_issues = [r for r in report.field_results if r.field == "Tax Amount"]
    assert any(r.status == ValidationStatus.ERROR and "Incorrect tax calculation" in r.issue for r in tax_issues)


def test_rounding_difference_distinguished_from_calculation_error() -> None:
    inv = _base_valid_invoice(
        financials=FinancialInfo(
            subtotal=1000.00,
            tax_rate=8.0,
            tax_amount=80.02,  # 0.02 rounding diff
            discount=0.0,
            shipping=0.0,
            total_amount=1080.03,  # 0.01 diff from 1080.02
            amount_due=1080.03,
        )
    )
    report = validate_invoice(inv, "id-4", rounding_tolerance=0.05)
    assert report.overall_status == ValidationStatus.WARNING
    assert report.error_count == 0
    assert any("rounding difference" in r.issue.lower() for r in report.field_results)


def test_invalid_date_invalid_currency_and_negative_values() -> None:
    inv = _base_valid_invoice(
        invoice=InvoiceHeader(
            invoice_number="INV-5",
            invoice_date="2026-13-45",
            due_date="2026-12-31",
            currency="XYZ",
        ),
        financials=FinancialInfo(
            subtotal=-100.00,
            tax_rate=8.0,
            tax_amount=-8.00,
            total_amount=-108.00,
        ),
    )
    report = validate_invoice(inv, "id-5")
    assert report.overall_status == ValidationStatus.ERROR
    issues = {r.field: r for r in report.field_results}
    assert issues["Invoice Date"].status == ValidationStatus.ERROR
    assert issues["Currency"].status == ValidationStatus.ERROR
    assert issues["Subtotal Sign"].status == ValidationStatus.ERROR


def test_missing_line_item_description_and_quantity() -> None:
    inv = _base_valid_invoice(
        line_items=[
            LineItem(description=None, quantity=None, unit_price=500.00, line_total=1000.00),
        ]
    )
    report = validate_invoice(inv, "id-6")
    assert report.overall_status == ValidationStatus.ERROR
    fields = {r.field: r.status for r in report.field_results}
    assert fields["Line Item #1 Description"] == ValidationStatus.ERROR
    assert fields["Line Item #1 Quantity"] == ValidationStatus.ERROR


def test_duplicate_detection_considers_vendor_identity() -> None:
    inv_a = _base_valid_invoice()
    inv_b = _base_valid_invoice()
    inv_c = _base_valid_invoice(vendor=VendorInfo(name="Different Vendor LLC", tax_id="US-999"))

    dup_index = build_duplicate_index([("a", inv_a), ("b", inv_b), ("c", inv_c)])

    rep_a = validate_invoice(inv_a, "a", duplicate_context=dup_index)
    dup_a = [r for r in rep_a.field_results if r.field == "Duplicate Check"][0]
    assert dup_a.status == ValidationStatus.ERROR

    rep_c = validate_invoice(inv_c, "c", duplicate_context=dup_index)
    dup_c = [r for r in rep_c.field_results if r.field == "Duplicate Check"][0]
    assert dup_c.status == ValidationStatus.WARNING


def test_ocr_success_alone_never_marks_invoice_pass() -> None:
    inv = StandardizedInvoice(
        extraction_metadata=ExtractionMetadata(
            source_file="blank_or_unparsed.pdf",
            ocr_engine="RapidOCR",
            extraction_status="completed",
            ocr_confidence=95.0,
        )
    )
    report = validate_invoice(inv, "id-empty")
    assert report.overall_status == ValidationStatus.ERROR
    assert report.error_count >= 5
