"""Detailed validation report generation (JSON, Markdown/Text, and batch CSV summary)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from schemas.invoice_schema import InvoiceProcessResult, ValidationReport


def format_report_text(report: ValidationReport) -> str:
    """Format a human-readable validation report table matching project specification."""
    lines = [
        f"Invoice Number: {report.invoice_number or 'Missing'}",
        f"Source File: {report.source_file}",
        f"Overall Status: {report.overall_status.value}",
        f"Summary: {report.summary}",
        "",
        f"Total Fields Checked: {report.fields_checked}",
        f"Passed: {report.passed_count} | Warnings: {report.warning_count} | Errors: {report.error_count} | Review Required: {report.review_required_count}",
        "",
        f"{'Field':<24} | {'Extracted Value':<24} | {'Status':<16} | Issue",
        "-" * 100,
    ]
    for item in report.field_results:
        val_str = "Missing" if item.extracted_value is None else str(item.extracted_value)
        if len(val_str) > 22:
            val_str = val_str[:21] + "…"
        lines.append(
            f"{item.field:<24} | {val_str:<24} | {item.status.value:<16} | {item.issue}"
        )

    if report.recommended_actions:
        lines.append("")
        lines.append("Recommended Corrections / Manual Review Actions:")
        for idx, action in enumerate(report.recommended_actions, start=1):
            lines.append(f"  {idx}. {action}")

    return "\n".join(lines)


def save_validation_report(
    report: ValidationReport,
    output_dir: Path,
    invoice_id: str,
) -> tuple[Path, Path]:
    """Save both structured JSON report and readable TXT/Markdown report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{invoice_id}_validation_report.json"
    txt_path = output_dir / f"{invoice_id}_validation_report.txt"

    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    txt_path.write_text(format_report_text(report), encoding="utf-8")
    return json_path, txt_path


def generate_batch_csv(results: list[InvoiceProcessResult]) -> str:
    """Generate a CSV summary covering all processed invoices."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "invoice_id",
            "source_file",
            "invoice_number",
            "invoice_date",
            "due_date",
            "currency",
            "vendor_name",
            "vendor_tax_id",
            "customer_name",
            "subtotal",
            "tax_rate",
            "tax_amount",
            "discount",
            "shipping",
            "total_amount",
            "amount_due",
            "line_items_count",
            "ocr_engine",
            "ocr_confidence",
            "extraction_method",
            "overall_status",
            "fields_checked",
            "passed_count",
            "warning_count",
            "error_count",
            "review_required_count",
            "issues_summary",
        ]
    )

    for res in results:
        inv = res.standardized_invoice
        rep = res.validation_report
        issues = "; ".join(
            f"[{r.status.value}] {r.field}: {r.issue}"
            for r in rep.field_results
            if r.status.value != "PASS"
        )
        writer.writerow(
            [
                res.invoice_id,
                inv.extraction_metadata.source_file,
                inv.invoice.invoice_number or "",
                inv.invoice.invoice_date or "",
                inv.invoice.due_date or "",
                inv.invoice.currency or "",
                inv.vendor.name or "",
                inv.vendor.tax_id or "",
                inv.customer.name or "",
                inv.financials.subtotal if inv.financials.subtotal is not None else "",
                inv.financials.tax_rate if inv.financials.tax_rate is not None else "",
                inv.financials.tax_amount if inv.financials.tax_amount is not None else "",
                inv.financials.discount if inv.financials.discount is not None else "",
                inv.financials.shipping if inv.financials.shipping is not None else "",
                inv.financials.total_amount if inv.financials.total_amount is not None else "",
                inv.financials.amount_due if inv.financials.amount_due is not None else "",
                len(inv.line_items),
                inv.extraction_metadata.ocr_engine,
                inv.extraction_metadata.ocr_confidence if inv.extraction_metadata.ocr_confidence is not None else "",
                inv.extraction_metadata.extraction_method,
                rep.overall_status.value,
                rep.fields_checked,
                rep.passed_count,
                rep.warning_count,
                rep.error_count,
                rep.review_required_count,
                issues,
            ]
        )

    return buffer.getvalue()
