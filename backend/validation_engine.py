"""Independent Decimal-precision invoice validation engine."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Optional

from backend.config import settings
from schemas.invoice_schema import (
    FieldValidationResult,
    StandardizedInvoice,
    ValidationReport,
    ValidationStatus,
)

VALID_ISO_CURRENCIES = {
    "USD", "EUR", "GBP", "INR", "CAD", "AUD", "JPY", "CHF", "CNY", "SGD",
    "AED", "SAR", "NZD", "HKD", "SEK", "NOK", "DKK", "ZAR", "BRL", "MXN",
    "KRW", "MYR", "THB", "IDR", "PHP", "PLN", "CZK", "HUF", "ILS", "TRY",
}

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def _to_decimal(val: Optional[float]) -> Optional[Decimal]:
    if val is None:
        return None
    try:
        return Decimal(str(val))
    except (InvalidOperation, ValueError):
        return None


def _fmt_dec(val: Optional[Decimal]) -> str:
    if val is None:
        return "null"
    return f"{val.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}"


def _parse_iso_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except ValueError:
        return None


def _trace_ref(invoice: StandardizedInvoice, key: str) -> Optional[str]:
    trace = invoice.extraction_metadata.traceability.get(key)
    if not trace:
        return None
    parts: list[str] = []
    if trace.page is not None:
        parts.append(f"p.{trace.page}")
    if trace.source_text:
        parts.append(f'"{trace.source_text[:80]}"')
    return " ".join(parts) if parts else None


def validate_invoice(
    invoice: StandardizedInvoice,
    invoice_id: str,
    rounding_tolerance: Optional[float] = None,
    require_tax_id: Optional[bool] = None,
    duplicate_context: Optional[dict[str, list[str]]] = None,
) -> ValidationReport:
    """
    Independently validate extracted invoice fields, dates, line items,
    Decimal financial math, and batch duplicates.
    Never trusts LLM arithmetic or raw OCR success alone.
    """
    tol = Decimal(str(rounding_tolerance if rounding_tolerance is not None else settings.rounding_tolerance))
    tax_id_required = require_tax_id if require_tax_id is not None else settings.require_tax_id
    results: list[FieldValidationResult] = []
    actions: list[str] = []

    def add_result(
        field: str,
        category: str,
        extracted_value: Any,
        status: ValidationStatus,
        issue: str,
        expected_value: Any = None,
        source_reference: Optional[str] = None,
        action: Optional[str] = None,
    ) -> None:
        results.append(
            FieldValidationResult(
                field=field,
                category=category,
                extracted_value=extracted_value,
                status=status,
                issue=issue,
                expected_value=expected_value,
                source_reference=source_reference,
            )
        )
        if action:
            actions.append(action)

    # 0. OCR & Document Integrity checks (never mark valid just because OCR ran)
    meta = invoice.extraction_metadata
    if meta.extraction_status == "no_text_extracted":
        add_result(
            "OCR Text Extraction",
            "document",
            None,
            ValidationStatus.ERROR,
            "No readable text could be extracted from the document.",
            action="Re-upload a clearer scan or verify the file is not blank/corrupted.",
        )
    elif meta.ocr_confidence is not None and meta.ocr_confidence < 65.0:
        add_result(
            "OCR Confidence",
            "document",
            f"{meta.ocr_confidence:.1f}%",
            ValidationStatus.REVIEW_REQUIRED,
            f"Low OCR confidence ({meta.ocr_confidence:.1f}%); text may contain recognition errors.",
            action="Inspect original document side-by-side and verify extracted numbers.",
        )
    else:
        add_result(
            "OCR Quality",
            "document",
            f"{meta.ocr_confidence:.1f}%" if meta.ocr_confidence is not None else "OK",
            ValidationStatus.PASS,
            "Readable text extracted",
        )

    if meta.prompt_injection_detected:
        add_result(
            "Document Security",
            "security",
            "Flagged",
            ValidationStatus.REVIEW_REQUIRED,
            "Instruction-like prompt-injection text detected inside document content.",
            action="Manually audit the document text for tampering.",
        )

    # 1. Invoice Header Validations
    inv = invoice.invoice
    if not inv.invoice_number:
        add_result(
            "Invoice Number",
            "invoice",
            None,
            ValidationStatus.ERROR,
            "Missing invoice number",
            source_reference=_trace_ref(invoice, "invoice.invoice_number"),
            action="Enter or verify the invoice number from the source document.",
        )
    else:
        add_result(
            "Invoice Number",
            "invoice",
            inv.invoice_number,
            ValidationStatus.PASS,
            "Valid",
            source_reference=_trace_ref(invoice, "invoice.invoice_number"),
        )

    # Invoice Date
    parsed_inv_date: Optional[date] = None
    if not inv.invoice_date:
        add_result(
            "Invoice Date",
            "invoice",
            None,
            ValidationStatus.ERROR,
            "Missing invoice date",
            source_reference=_trace_ref(invoice, "invoice.invoice_date"),
            action="Provide a valid invoice date.",
        )
    else:
        parsed_inv_date = _parse_iso_date(inv.invoice_date)
        if parsed_inv_date is None:
            add_result(
                "Invoice Date",
                "invoice",
                inv.invoice_date,
                ValidationStatus.ERROR,
                f"Invalid date format or impossible calendar date: '{inv.invoice_date}'",
                expected_value="YYYY-MM-DD",
                source_reference=_trace_ref(invoice, "invoice.invoice_date"),
                action=f"Correct invalid invoice date '{inv.invoice_date}'.",
            )
        else:
            max_future = date.today() + timedelta(days=settings.allow_future_invoice_dates_days)
            if parsed_inv_date > max_future:
                add_result(
                    "Invoice Date",
                    "invoice",
                    inv.invoice_date,
                    ValidationStatus.WARNING,
                    f"Invoice date {inv.invoice_date} is unusually far in the future.",
                    source_reference=_trace_ref(invoice, "invoice.invoice_date"),
                    action="Verify the invoice year is accurate.",
                )
            else:
                add_result(
                    "Invoice Date",
                    "invoice",
                    inv.invoice_date,
                    ValidationStatus.PASS,
                    "Valid date",
                    source_reference=_trace_ref(invoice, "invoice.invoice_date"),
                )

    # Due Date
    if inv.due_date:
        parsed_due = _parse_iso_date(inv.due_date)
        if parsed_due is None:
            add_result(
                "Due Date",
                "invoice",
                inv.due_date,
                ValidationStatus.ERROR,
                f"Invalid due date format: '{inv.due_date}'",
                expected_value="YYYY-MM-DD",
                source_reference=_trace_ref(invoice, "invoice.due_date"),
                action=f"Correct invalid due date '{inv.due_date}'.",
            )
        elif parsed_inv_date and parsed_due < parsed_inv_date:
            add_result(
                "Due Date",
                "invoice",
                inv.due_date,
                ValidationStatus.WARNING,
                f"Due date ({inv.due_date}) precedes invoice date ({inv.invoice_date}).",
                source_reference=_trace_ref(invoice, "invoice.due_date"),
                action="Confirm payment terms and due date with vendor.",
            )
        else:
            add_result(
                "Due Date",
                "invoice",
                inv.due_date,
                ValidationStatus.PASS,
                "Valid due date",
                source_reference=_trace_ref(invoice, "invoice.due_date"),
            )

    # Currency
    if not inv.currency:
        add_result(
            "Currency",
            "invoice",
            None,
            ValidationStatus.WARNING,
            "Currency not explicitly detected",
            source_reference=_trace_ref(invoice, "invoice.currency"),
            action="Confirm invoice currency before posting to accounting.",
        )
    elif inv.currency.upper() not in VALID_ISO_CURRENCIES:
        add_result(
            "Currency",
            "invoice",
            inv.currency,
            ValidationStatus.ERROR,
            f"Invalid or unrecognized currency code '{inv.currency}'",
            expected_value="ISO-4217 code (e.g. USD, EUR, GBP, INR)",
            source_reference=_trace_ref(invoice, "invoice.currency"),
            action=f"Replace invalid currency '{inv.currency}' with a valid ISO-4217 code.",
        )
    else:
        add_result(
            "Currency",
            "invoice",
            inv.currency,
            ValidationStatus.PASS,
            "Valid ISO currency",
            source_reference=_trace_ref(invoice, "invoice.currency"),
        )

    # 2. Vendor Information
    ven = invoice.vendor
    if not ven.name:
        add_result(
            "Vendor Name",
            "vendor",
            None,
            ValidationStatus.ERROR,
            "Missing vendor name",
            source_reference=_trace_ref(invoice, "vendor.name"),
            action="Identify and enter the vendor / supplier name.",
        )
    else:
        add_result(
            "Vendor Name",
            "vendor",
            ven.name,
            ValidationStatus.PASS,
            "Found",
            source_reference=_trace_ref(invoice, "vendor.name"),
        )

    if not ven.address and not ven.email and not ven.phone:
        add_result(
            "Vendor Contact",
            "vendor",
            None,
            ValidationStatus.WARNING,
            "Missing vendor contact details (address, email, and phone all absent)",
            action="Verify vendor master record and contact information.",
        )
    elif ven.email and not EMAIL_REGEX.match(ven.email):
        add_result(
            "Vendor Email",
            "vendor",
            ven.email,
            ValidationStatus.WARNING,
            f"Vendor email '{ven.email}' appears malformed",
            action="Verify vendor billing email address.",
        )

    if not ven.tax_id:
        add_result(
            "Vendor Tax ID",
            "vendor",
            None,
            ValidationStatus.ERROR if tax_id_required else ValidationStatus.WARNING,
            "Tax ID / GSTIN / VAT not detected",
            source_reference=_trace_ref(invoice, "vendor.tax_id"),
            action="Request or verify vendor Tax ID / VAT / GSTIN if required for compliance.",
        )
    else:
        add_result(
            "Vendor Tax ID",
            "vendor",
            ven.tax_id,
            ValidationStatus.PASS,
            "Detected",
            source_reference=_trace_ref(invoice, "vendor.tax_id"),
        )

    # 3. Customer Information
    cus = invoice.customer
    if not cus.name:
        add_result(
            "Customer Name",
            "customer",
            None,
            ValidationStatus.ERROR,
            "Missing customer / buyer name",
            source_reference=_trace_ref(invoice, "customer.name"),
            action="Verify the billed customer entity on the invoice.",
        )
    else:
        add_result(
            "Customer Name",
            "customer",
            cus.name,
            ValidationStatus.PASS,
            "Found",
            source_reference=_trace_ref(invoice, "customer.name"),
        )

    if not cus.address:
        add_result(
            "Customer Address",
            "customer",
            None,
            ValidationStatus.WARNING,
            "Customer billing address not detected",
            source_reference=_trace_ref(invoice, "customer.address"),
        )

    # 4. Financial Presence & Sign/Sanity Checks
    fin = invoice.financials
    sub_d = _to_decimal(fin.subtotal)
    rate_d = _to_decimal(fin.tax_rate)
    tax_d = _to_decimal(fin.tax_amount)
    disc_d = _to_decimal(fin.discount)
    ship_d = _to_decimal(fin.shipping)
    tot_d = _to_decimal(fin.total_amount)
    due_d = _to_decimal(fin.amount_due)

    # Negative / unrealistic checks
    for label, val in (
        ("Subtotal", sub_d),
        ("Tax Amount", tax_d),
        ("Discount", disc_d),
        ("Shipping", ship_d),
        ("Total Amount", tot_d),
        ("Amount Due", due_d),
    ):
        if val is not None and val < Decimal("0"):
            add_result(
                f"{label} Sign",
                "financials",
                float(val),
                ValidationStatus.ERROR,
                f"Negative financial value ({_fmt_dec(val)}) detected for {label}",
                action=f"Check whether {label} is a credit note or OCR sign error.",
            )
        elif val is not None and val > Decimal("1000000000"):
            add_result(
                f"{label} Range",
                "financials",
                float(val),
                ValidationStatus.REVIEW_REQUIRED,
                f"Unusually large {label} ({_fmt_dec(val)}) detected",
                action=f"Verify {label} magnitude against original document.",
            )

    if rate_d is not None and (rate_d < Decimal("0") or rate_d > Decimal("60")):
        add_result(
            "Tax Rate",
            "financials",
            float(rate_d),
            ValidationStatus.ERROR if rate_d < Decimal("0") else ValidationStatus.REVIEW_REQUIRED,
            f"Unrealistic tax rate ({rate_d}%)",
            action="Confirm the applicable tax rate percentage.",
        )

    # Missing subtotal / tax_amount / total_amount
    if sub_d is None:
        add_result(
            "Subtotal",
            "financials",
            None,
            ValidationStatus.ERROR,
            "Missing subtotal",
            source_reference=_trace_ref(invoice, "financials.subtotal"),
            action="Verify subtotal amount from the invoice.",
        )

    if tax_d is None:
        tax_missing_status = (
            ValidationStatus.ERROR if (rate_d is not None and rate_d > Decimal("0")) else ValidationStatus.WARNING
        )
        add_result(
            "Tax Amount",
            "financials",
            None,
            tax_missing_status,
            "Missing tax amount" if rate_d is None or rate_d == 0 else f"Tax rate ({rate_d}%) is present but tax amount is missing",
            source_reference=_trace_ref(invoice, "financials.tax_amount"),
            action="Confirm whether the invoice is tax-exempt or missing tax amount.",
        )

    if tot_d is None:
        add_result(
            "Total Amount",
            "financials",
            None,
            ValidationStatus.ERROR,
            "Missing total amount",
            source_reference=_trace_ref(invoice, "financials.total_amount"),
            action="Locate and enter the final invoice total amount.",
        )

    # 5. Independent Tax Calculation Validation (never assume a universal tax rate)
    if sub_d is not None and tax_d is not None:
        if rate_d is not None:
            # Support tax on subtotal OR tax on (subtotal - discount)
            tax_base_gross = sub_d
            tax_base_net = sub_d - (disc_d or Decimal("0"))
            expected_gross = (tax_base_gross * rate_d / Decimal("100")).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            expected_net = (tax_base_net * rate_d / Decimal("100")).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            diff_gross = abs(tax_d - expected_gross)
            diff_net = abs(tax_d - expected_net)
            best_diff = min(diff_gross, diff_net)
            best_expected = expected_gross if diff_gross <= diff_net else expected_net

            if best_diff <= Decimal("0.005"):
                add_result(
                    "Tax Amount",
                    "financials",
                    float(tax_d),
                    ValidationStatus.PASS,
                    f"Calculation matches ({rate_d}%)",
                    expected_value=float(best_expected),
                    source_reference=_trace_ref(invoice, "financials.tax_amount"),
                )
            elif best_diff <= tol:
                add_result(
                    "Tax Amount",
                    "financials",
                    float(tax_d),
                    ValidationStatus.WARNING,
                    f"Minor tax rounding difference of {_fmt_dec(best_diff)} (within tolerance {_fmt_dec(tol)})",
                    expected_value=float(best_expected),
                    source_reference=_trace_ref(invoice, "financials.tax_amount"),
                )
            else:
                add_result(
                    "Tax Amount",
                    "financials",
                    float(tax_d),
                    ValidationStatus.ERROR,
                    f"Incorrect tax calculation: expected {_fmt_dec(best_expected)} at {rate_d}%, found {_fmt_dec(tax_d)} (diff {_fmt_dec(best_diff)})",
                    expected_value=float(best_expected),
                    source_reference=_trace_ref(invoice, "financials.tax_amount"),
                    action=f"Recalculate tax: expected {_fmt_dec(best_expected)} instead of {_fmt_dec(tax_d)}.",
                )
        else:
            if sub_d > Decimal("0"):
                implied = ((tax_d / sub_d) * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                add_result(
                    "Tax Amount",
                    "financials",
                    float(tax_d),
                    ValidationStatus.PASS,
                    f"Detected (implied effective tax rate {implied}%)",
                    source_reference=_trace_ref(invoice, "financials.tax_amount"),
                )
            else:
                add_result(
                    "Tax Amount",
                    "financials",
                    float(tax_d),
                    ValidationStatus.PASS,
                    "Detected",
                )

    # 6. Independent Total Calculation Validation: subtotal + tax + shipping - discount ~= total_amount
    if sub_d is not None and tot_d is not None:
        computed_total = sub_d + (tax_d or Decimal("0")) + (ship_d or Decimal("0")) - (disc_d or Decimal("0"))
        computed_q = computed_total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        diff_total = abs(tot_d - computed_q)

        if diff_total <= Decimal("0.005"):
            add_result(
                "Total Amount",
                "financials",
                float(tot_d),
                ValidationStatus.PASS,
                "Calculation matches (subtotal + tax + shipping - discount)",
                expected_value=float(computed_q),
                source_reference=_trace_ref(invoice, "financials.total_amount"),
            )
        elif diff_total <= tol:
            add_result(
                "Total Amount",
                "financials",
                float(tot_d),
                ValidationStatus.WARNING,
                f"Rounding difference of {_fmt_dec(diff_total)} between computed total ({_fmt_dec(computed_q)}) and stated total ({_fmt_dec(tot_d)}); within tolerance {_fmt_dec(tol)}",
                expected_value=float(computed_q),
                source_reference=_trace_ref(invoice, "financials.total_amount"),
            )
        else:
            add_result(
                "Total Amount",
                "financials",
                float(tot_d),
                ValidationStatus.ERROR,
                f"Total calculation mismatch: expected {_fmt_dec(computed_q)}, found {_fmt_dec(tot_d)} (difference {_fmt_dec(diff_total)})",
                expected_value=float(computed_q),
                source_reference=_trace_ref(invoice, "financials.total_amount"),
                action=f"Audit financial summary: expected total {_fmt_dec(computed_q)} vs stated {_fmt_dec(tot_d)}.",
            )
    elif sub_d is not None and tot_d is None:
        # Subtotal already checked; avoid duplicate pass
        add_result(
            "Subtotal",
            "financials",
            float(sub_d),
            ValidationStatus.PASS,
            "Detected",
            source_reference=_trace_ref(invoice, "financials.subtotal"),
        )

    # Amount due sanity check vs total_amount
    if due_d is not None and tot_d is not None and due_d > tot_d + tol:
        add_result(
            "Amount Due",
            "financials",
            float(due_d),
            ValidationStatus.WARNING,
            f"Amount due ({_fmt_dec(due_d)}) exceeds total amount ({_fmt_dec(tot_d)})",
            expected_value=float(tot_d),
            action="Verify prior balance or payment credits.",
        )

    # 7. Line Item Validation & Subtotal Reconciliation
    if not invoice.line_items:
        add_result(
            "Line Items",
            "line_items",
            0,
            ValidationStatus.REVIEW_REQUIRED,
            "No line items were extracted",
            action="Review document table layout or manually verify line items.",
        )
    else:
        line_sum = Decimal("0")
        all_lines_have_total = True
        for idx, item in enumerate(invoice.line_items, start=1):
            prefix = f"Line Item #{idx}"
            if not item.description:
                add_result(
                    f"{prefix} Description",
                    "line_items",
                    None,
                    ValidationStatus.ERROR,
                    f"{prefix} is missing an item description",
                    action=f"Add missing description for {prefix}.",
                )
            qty_d = _to_decimal(item.quantity)
            unit_d = _to_decimal(item.unit_price)
            lt_d = _to_decimal(item.line_total)
            lt_rate_d = _to_decimal(item.tax_rate)

            if qty_d is None:
                add_result(
                    f"{prefix} Quantity",
                    "line_items",
                    None,
                    ValidationStatus.ERROR,
                    f"{prefix} is missing quantity",
                    action=f"Provide quantity for {prefix}.",
                )
            elif qty_d <= Decimal("0"):
                add_result(
                    f"{prefix} Quantity",
                    "line_items",
                    float(qty_d),
                    ValidationStatus.ERROR,
                    f"{prefix} has non-positive quantity ({qty_d})",
                    action=f"Verify quantity for {prefix}.",
                )

            if unit_d is not None and unit_d < Decimal("0"):
                add_result(
                    f"{prefix} Unit Price",
                    "line_items",
                    float(unit_d),
                    ValidationStatus.ERROR,
                    f"{prefix} has negative unit price ({_fmt_dec(unit_d)})",
                )

            if lt_d is None:
                all_lines_have_total = False
                add_result(
                    f"{prefix} Total",
                    "line_items",
                    None,
                    ValidationStatus.WARNING,
                    f"{prefix} is missing line total",
                )
            else:
                if lt_d < Decimal("0"):
                    add_result(
                        f"{prefix} Total",
                        "line_items",
                        float(lt_d),
                        ValidationStatus.ERROR,
                        f"{prefix} has negative line total ({_fmt_dec(lt_d)})",
                    )
                line_sum += lt_d

                if qty_d is not None and unit_d is not None:
                    expected_pre_tax = (qty_d * unit_d).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    diff_pre = abs(lt_d - expected_pre_tax)
                    best_line_diff = diff_pre
                    best_line_exp = expected_pre_tax

                    if lt_rate_d is not None:
                        expected_with_tax = (
                            qty_d * unit_d * (Decimal("1") + lt_rate_d / Decimal("100"))
                        ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                        diff_with_tax = abs(lt_d - expected_with_tax)
                        if diff_with_tax < best_line_diff:
                            best_line_diff = diff_with_tax
                            best_line_exp = expected_with_tax

                    if best_line_diff <= Decimal("0.005"):
                        add_result(
                            f"{prefix} Calculation",
                            "line_items",
                            float(lt_d),
                            ValidationStatus.PASS,
                            f"{qty_d} x {_fmt_dec(unit_d)} matches line total",
                            expected_value=float(best_line_exp),
                        )
                    elif best_line_diff <= tol:
                        add_result(
                            f"{prefix} Calculation",
                            "line_items",
                            float(lt_d),
                            ValidationStatus.WARNING,
                            f"Line item rounding difference of {_fmt_dec(best_line_diff)} (within tolerance)",
                            expected_value=float(best_line_exp),
                        )
                    else:
                        add_result(
                            f"{prefix} Calculation",
                            "line_items",
                            float(lt_d),
                            ValidationStatus.ERROR,
                            f"{prefix} math mismatch: {qty_d} x {_fmt_dec(unit_d)} != {_fmt_dec(lt_d)} (expected {_fmt_dec(best_line_exp)})",
                            expected_value=float(best_line_exp),
                            action=f"Verify {prefix} quantity, unit price, and total.",
                        )

        # Compare line items sum against subtotal
        if sub_d is not None and all_lines_have_total:
            line_sum_q = line_sum.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            diff_sub = abs(sub_d - line_sum_q)
            if diff_sub <= Decimal("0.005"):
                add_result(
                    "Subtotal",
                    "financials",
                    float(sub_d),
                    ValidationStatus.PASS,
                    "Matches sum of line items",
                    expected_value=float(line_sum_q),
                    source_reference=_trace_ref(invoice, "financials.subtotal"),
                )
            elif diff_sub <= tol:
                add_result(
                    "Subtotal",
                    "financials",
                    float(sub_d),
                    ValidationStatus.WARNING,
                    f"Subtotal rounding difference of {_fmt_dec(diff_sub)} vs line items sum ({_fmt_dec(line_sum_q)})",
                    expected_value=float(line_sum_q),
                    source_reference=_trace_ref(invoice, "financials.subtotal"),
                )
            else:
                add_result(
                    "Subtotal",
                    "financials",
                    float(sub_d),
                    ValidationStatus.ERROR,
                    f"Subtotal ({_fmt_dec(sub_d)}) does not match sum of line items ({_fmt_dec(line_sum_q)})",
                    expected_value=float(line_sum_q),
                    source_reference=_trace_ref(invoice, "financials.subtotal"),
                    action=f"Reconcile subtotal {_fmt_dec(sub_d)} against line item sum {_fmt_dec(line_sum_q)}.",
                )
        elif sub_d is not None:
            add_result(
                "Subtotal",
                "financials",
                float(sub_d),
                ValidationStatus.PASS,
                "Valid",
                source_reference=_trace_ref(invoice, "financials.subtotal"),
            )

    # 8. Duplicate Invoice Detection (within uploaded batch, considering vendor identity)
    if duplicate_context and inv.invoice_number:
        norm_num = inv.invoice_number.strip().lower()
        norm_vendor = (ven.name or "").strip().lower()
        vendor_key = f"{norm_vendor}||{norm_num}"
        same_vendor_matches = [fid for fid in duplicate_context.get(vendor_key, []) if fid != invoice_id]
        if same_vendor_matches:
            add_result(
                "Duplicate Check",
                "batch",
                inv.invoice_number,
                ValidationStatus.ERROR,
                f"Duplicate invoice number '{inv.invoice_number}' for vendor '{ven.name or 'Unknown'}' in uploaded batch",
                action="Remove duplicate invoice or verify whether this is a re-submission.",
            )
        else:
            # Check if same invoice number exists for another vendor in the batch
            other_vendor_matches = [
                fid
                for key, fids in duplicate_context.items()
                if key.endswith(f"||{norm_num}") and key != vendor_key
                for fid in fids
                if fid != invoice_id
            ]
            if other_vendor_matches:
                add_result(
                    "Duplicate Check",
                    "batch",
                    inv.invoice_number,
                    ValidationStatus.WARNING,
                    f"Invoice number '{inv.invoice_number}' also appears under a different vendor in this batch",
                    action="Confirm two distinct vendors happen to share the same invoice number.",
                )
            else:
                add_result(
                    "Duplicate Check",
                    "batch",
                    inv.invoice_number,
                    ValidationStatus.PASS,
                    "Unique within batch",
                )

    # Aggregate Counts and Overall Status
    passed_count = sum(1 for r in results if r.status == ValidationStatus.PASS)
    warning_count = sum(1 for r in results if r.status == ValidationStatus.WARNING)
    error_count = sum(1 for r in results if r.status == ValidationStatus.ERROR)
    review_count = sum(1 for r in results if r.status == ValidationStatus.REVIEW_REQUIRED)

    if error_count > 0:
        overall = ValidationStatus.ERROR
        summary = f"Invoice failed validation with {error_count} error(s) and {warning_count} warning(s)."
    elif review_count > 0:
        overall = ValidationStatus.REVIEW_REQUIRED
        summary = f"Invoice requires manual review ({review_count} review item(s), {warning_count} warning(s))."
    elif warning_count > 0:
        overall = ValidationStatus.WARNING
        summary = f"Invoice passed core checks with {warning_count} warning(s)."
    else:
        overall = ValidationStatus.PASS
        summary = f"All {passed_count} validation checks passed."

    return ValidationReport(
        invoice_id=invoice_id,
        invoice_number=inv.invoice_number,
        source_file=invoice.extraction_metadata.source_file,
        overall_status=overall,
        fields_checked=len(results),
        passed_count=passed_count,
        warning_count=warning_count,
        error_count=error_count,
        review_required_count=review_count,
        field_results=results,
        recommended_actions=list(dict.fromkeys(actions)),
        summary=summary,
    )


def build_duplicate_index(invoices: list[tuple[str, StandardizedInvoice]]) -> dict[str, list[str]]:
    """Build a (normalized_vendor||normalized_invoice_number) -> [invoice_ids] lookup map."""
    index: dict[str, list[str]] = {}
    for inv_id, inv_obj in invoices:
        num = (inv_obj.invoice.invoice_number or "").strip().lower()
        if not num:
            continue
        vendor = (inv_obj.vendor.name or "").strip().lower()
        key = f"{vendor}||{num}"
        index.setdefault(key, []).append(inv_id)
    return index
