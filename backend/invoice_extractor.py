"""Intelligent invoice field extractor combining LLM extraction with deterministic layout/regex extraction."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any, Optional

from backend.config import settings
from backend.llm_service import LLMService, LLMServiceError, detect_prompt_injection
from backend.ocr_engine import DocumentOCRResult
from schemas.invoice_schema import (
    CustomerInfo,
    ExtractionMetadata,
    FieldTrace,
    FinancialInfo,
    InvoiceHeader,
    LineItem,
    StandardizedInvoice,
    VendorInfo,
)

logger = logging.getLogger(__name__)

CURRENCY_SYMBOL_MAP = {
    "$": "USD",
    "US$": "USD",
    "€": "EUR",
    "£": "GBP",
    "₹": "INR",
    "RS.": "INR",
    "INR": "INR",
    "¥": "JPY",
}

KNOWN_CURRENCIES = {"USD", "EUR", "GBP", "INR", "CAD", "AUD", "JPY", "CHF", "SGD", "AED"}

DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
)


def parse_number(value: Any) -> Optional[float]:
    """Safely convert numeric or currency-formatted strings into float without fabricating values."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return round(float(value), 4)
    text = str(value).strip()
    if not text:
        return None

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    if text.startswith("-"):
        negative = True
        text = text[1:].strip()

    # Strip currency symbols, % signs, and thousands commas
    cleaned = re.sub(r"[$€£₹¥,%a-zA-Z\s]", "", text)
    if not cleaned:
        return None
    try:
        num = float(cleaned)
        return round(-num if negative else num, 4)
    except ValueError:
        return None


def normalize_date_preserve_invalid(raw: Optional[str]) -> Optional[str]:
    """
    Normalize recognized valid dates to ISO YYYY-MM-DD.
    If raw is non-empty but does NOT parse as a valid calendar date, preserve raw
    so the validation engine can explicitly flag the invalid date format.
    """
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None

    # Clean ordinal suffixes like 1st, 2nd, 3rd, 4th
    candidate = re.sub(r"(\d{1,2})(st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)
    for fmt in DATE_FORMATS:
        try:
            dt = datetime.strptime(candidate, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return cleaned


def normalize_currency(raw: Optional[str]) -> Optional[str]:
    """Normalize currency symbols or codes to uppercase 3-letter codes when known."""
    if raw is None:
        return None
    cleaned = raw.strip().upper()
    if not cleaned:
        return None
    if cleaned in CURRENCY_SYMBOL_MAP:
        return CURRENCY_SYMBOL_MAP[cleaned]
    return cleaned


def _clean_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"null", "none", "n/a", "na", "-"}:
        return None
    return s


def _find_page_for_snippet(ocr_result: DocumentOCRResult, snippet: Optional[str]) -> Optional[int]:
    if not snippet:
        return None
    target = snippet.strip().lower()
    if not target:
        return None
    for page in ocr_result.pages:
        if target in page.text.lower():
            return page.page_number
    return 1 if ocr_result.pages else None


def _extract_labeled_line(lines: list[str], patterns: list[str]) -> tuple[Optional[str], Optional[str]]:
    """Search lines for the first matching regex with capturing group 1; returns (value, full_line)."""
    for line in lines:
        for pat in patterns:
            m = re.search(pat, line, re.IGNORECASE)
            if m:
                val = _clean_str(m.group(1))
                if val:
                    return val, line.strip()
    return None, None


class RuleBasedInvoiceExtractor:
    """
    Deterministic NLP/regex + spatial layout invoice extractor.
    Used when configured as 'rule_based' or as a reliable fallback when no LLM server is available.
    """

    def extract(self, ocr_result: DocumentOCRResult) -> tuple[dict[str, Any], dict[str, FieldTrace], float]:
        full_text = ocr_result.full_text
        raw_lines = [ln.strip() for ln in full_text.splitlines() if ln.strip() and not ln.strip().startswith("--- PAGE")]
        traces: dict[str, FieldTrace] = {}

        def record_trace(key: str, raw_val: Optional[str], source_line: Optional[str], conf: float = 0.85) -> None:
            if raw_val is not None:
                traces[key] = FieldTrace(
                    raw_value=raw_val,
                    source_text=source_line,
                    page=_find_page_for_snippet(ocr_result, source_line or raw_val),
                    confidence=conf,
                )

        # --- Invoice Header ---
        inv_num, inv_line = _extract_labeled_line(
            raw_lines,
            [
                r"(?:tax\s+)?invoice\s*(?:number|no\.?|#|id)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-_/]{1,30})",
                r"inv\s*(?:no\.?|#)\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-_/]{1,30})",
                r"bill\s*(?:number|no\.?|#)\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-_/]{1,30})",
            ],
        )
        # Guard against matching a label word like "Date"
        if inv_num and inv_num.lower() in {"date", "due", "to", "from", "currency", "amount"}:
            inv_num, inv_line = None, None
        record_trace("invoice.invoice_number", inv_num, inv_line, 0.9)

        raw_inv_date, inv_date_line = _extract_labeled_line(
            raw_lines,
            [
                r"(?:invoice\s*date|date\s*of\s*issue|issue\s*date|bill\s*date|dated)\s*[:\-]?\s*([A-Za-z0-9,/\-\s]{4,25})",
                r"^(?:date)\s*[:\-]\s*([A-Za-z0-9,/\-\s]{4,25})$",
            ],
        )
        inv_date = normalize_date_preserve_invalid(raw_inv_date)
        record_trace("invoice.invoice_date", raw_inv_date, inv_date_line, 0.88)

        raw_due_date, due_date_line = _extract_labeled_line(
            raw_lines,
            [
                r"(?:due\s*date|payment\s*due|pay\s*by)\s*[:\-]?\s*([A-Za-z0-9,/\-\s]{4,25})",
            ],
        )
        due_date = normalize_date_preserve_invalid(raw_due_date)
        record_trace("invoice.due_date", raw_due_date, due_date_line, 0.88)

        po_num, po_line = _extract_labeled_line(
            raw_lines,
            [
                r"\b(?:purchase\s*order(?:\s*(?:no\.?|number|#))?|p\.?o\.?\s*(?:no\.?|number|#))\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-_/]{1,30})",
                r"\b(?:p\.?o\.?)\s*[:#\-]\s*([A-Z0-9][A-Z0-9\-_/]{1,30})",
            ],
        )
        record_trace("invoice.purchase_order_number", po_num, po_line, 0.85)

        raw_currency, curr_line = _extract_labeled_line(
            raw_lines,
            [
                r"(?:invoice\s*)?currency\s*[:\-]?\s*([A-Za-z]{2,10})",
            ],
        )
        if not raw_currency:
            # Infer from explicit ISO currency codes or symbols in financial lines
            for ln in raw_lines:
                m_iso = re.search(r"\b(USD|EUR|GBP|INR|CAD|AUD|JPY|CHF|SGD|AED)\b", ln)
                if m_iso:
                    raw_currency, curr_line = m_iso.group(1), ln
                    break
            if not raw_currency:
                for ln in raw_lines:
                    m_sym = re.search(r"([$€£₹¥])", ln)
                    if m_sym:
                        raw_currency, curr_line = m_sym.group(1), ln
                        break
        currency = normalize_currency(raw_currency)
        record_trace("invoice.currency", raw_currency, curr_line, 0.85)

        # --- Vendor & Customer Extraction ---
        vendor_name, vendor_name_line = _extract_labeled_line(
            raw_lines,
            [r"(?:vendor|supplier|seller|from|company)\s*(?:name)?\s*[:\-]\s*(.+)$"],
        )
        customer_name, customer_name_line = _extract_labeled_line(
            raw_lines,
            [r"(?:bill\s*to|billed\s*to|sold\s*to|customer(?:\s*name)?|buyer(?:\s*name)?|client)\s*[:\-]\s*(.+)$"],
        )

        # Spatial block heuristic: locate Bill To block and top header vendor block
        bill_to_idx: Optional[int] = None
        for idx, ln in enumerate(raw_lines):
            if re.match(r"^(?:bill\s*to|billed\s*to|sold\s*to|customer|buyer)\b", ln, re.IGNORECASE):
                bill_to_idx = idx
                break

        if not vendor_name:
            header_limit = bill_to_idx if bill_to_idx is not None else min(8, len(raw_lines))
            for ln in raw_lines[:header_limit]:
                low = ln.lower()
                if any(
                    tok in low
                    for tok in (
                        "invoice",
                        "bill to",
                        "sold to",
                        "date",
                        "due",
                        "currency",
                        "page ",
                        "tax invoice",
                        "purchase order",
                        "p.o.",
                        "qty",
                        "description",
                        "subtotal",
                        "total",
                        "email",
                        "phone",
                        "tax id",
                        "gstin",
                        "vat",
                    )
                ):
                    continue
                if re.search(r"[A-Za-z]{2,}", ln) and not re.match(r"^[\d\W]+$", ln):
                    vendor_name = ln
                    vendor_name_line = ln
                    break
        record_trace("vendor.name", vendor_name, vendor_name_line, 0.8)

        vendor_email = None
        vendor_email_line = None
        for ln in raw_lines:
            m_mail = re.search(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", ln)
            if m_mail:
                vendor_email = m_mail.group(1)
                vendor_email_line = ln
                break
        record_trace("vendor.email", vendor_email, vendor_email_line, 0.92)

        vendor_phone, vendor_phone_line = _extract_labeled_line(
            raw_lines,
            [r"(?:phone|tel|telephone|mobile|ph)\s*[:\-]?\s*([+\d][\d\s().\-]{6,20}\d)"],
        )
        record_trace("vendor.phone", vendor_phone, vendor_phone_line, 0.85)

        # Tax IDs: distinguish vendor vs customer when multiple appear
        tax_matches: list[tuple[int, str, str]] = []
        for idx, ln in enumerate(raw_lines):
            m_tax = re.search(
                r"(?:vendor\s+|customer\s+|buyer\s+)?(?:tax\s*id|gstin|vat(?:\s*(?:no\.?|number|id))?|ein|tin)\s*[:#\-]?\s*([A-Z0-9\-]{5,25})",
                ln,
                re.IGNORECASE,
            )
            if m_tax:
                tax_matches.append((idx, m_tax.group(1), ln))

        vendor_tax_id = None
        vendor_tax_line = None
        customer_tax_id = None
        customer_tax_line = None
        for idx, tid, ln in tax_matches:
            low = ln.lower()
            if "customer" in low or "buyer" in low or (bill_to_idx is not None and idx > bill_to_idx and idx <= bill_to_idx + 6):
                if not customer_tax_id:
                    customer_tax_id, customer_tax_line = tid, ln
            else:
                if not vendor_tax_id:
                    vendor_tax_id, vendor_tax_line = tid, ln
        record_trace("vendor.tax_id", vendor_tax_id, vendor_tax_line, 0.85)
        record_trace("customer.tax_id", customer_tax_id, customer_tax_line, 0.85)

        # Extract customer name & address from Bill To block if needed
        customer_address = None
        customer_addr_line = None
        if bill_to_idx is not None:
            block_lines: list[str] = []
            # Check if name is on the same line after colon
            first_ln = raw_lines[bill_to_idx]
            after_colon = re.sub(
                r"^(?:bill\s*to|billed\s*to|sold\s*to|customer(?:\s*name)?|buyer(?:\s*name)?)\s*[:\-]?\s*",
                "",
                first_ln,
                flags=re.IGNORECASE,
            ).strip()
            if after_colon:
                block_lines.append(after_colon)
            for nxt in raw_lines[bill_to_idx + 1 : bill_to_idx + 6]:
                if re.match(
                    r"^(?:invoice|date|due|description|item|qty|quantity|subtotal|tax|total|po\b|currency)",
                    nxt,
                    re.IGNORECASE,
                ):
                    break
                if re.search(r"(?:tax\s*id|gstin|vat|email|phone)", nxt, re.IGNORECASE):
                    continue
                block_lines.append(nxt)
            if block_lines:
                if not customer_name:
                    customer_name = block_lines[0]
                    customer_name_line = block_lines[0]
                    if len(block_lines) > 1:
                        customer_address = ", ".join(block_lines[1:])
                        customer_addr_line = customer_address
                else:
                    # Exclude customer_name if already captured on first line
                    addr_parts = [b for b in block_lines if b != customer_name]
                    if addr_parts:
                        customer_address = ", ".join(addr_parts)
                        customer_addr_line = customer_address

        record_trace("customer.name", customer_name, customer_name_line, 0.82)
        record_trace("customer.address", customer_address, customer_addr_line, 0.78)

        # Vendor address heuristic: lines after vendor_name and before Bill To / metadata
        vendor_address = None
        vendor_addr_line = None
        addr_labeled, addr_labeled_line = _extract_labeled_line(
            raw_lines, [r"(?:vendor\s*address|address)\s*[:\-]\s*(.+)$"]
        )
        if addr_labeled and (bill_to_idx is None or raw_lines.index(addr_labeled_line) < bill_to_idx):
            vendor_address = addr_labeled
            vendor_addr_line = addr_labeled_line
        elif vendor_name and vendor_name_line in raw_lines:
            v_idx = raw_lines.index(vendor_name_line)
            v_addr_parts: list[str] = []
            stop_idx = bill_to_idx if bill_to_idx is not None and bill_to_idx > v_idx else min(len(raw_lines), v_idx + 5)
            for nxt in raw_lines[v_idx + 1 : stop_idx]:
                if re.search(r"(?:invoice|bill\s*to|email|phone|tel|tax\s*id|gstin|vat|date|po\b|@)", nxt, re.IGNORECASE):
                    break
                if re.search(r"[A-Za-z0-9]", nxt):
                    v_addr_parts.append(nxt)
                if len(v_addr_parts) >= 2:
                    break
            if v_addr_parts:
                vendor_address = ", ".join(v_addr_parts)
                vendor_addr_line = " | ".join(v_addr_parts)
        record_trace("vendor.address", vendor_address, vendor_addr_line, 0.75)

        # --- Financial Summary ---
        def extract_fin(patterns: list[str], trace_key: str) -> Optional[float]:
            raw_val, src_line = _extract_labeled_line(raw_lines, patterns)
            num = parse_number(raw_val)
            if raw_val is not None:
                record_trace(trace_key, raw_val, src_line, 0.9)
            return num

        num_pat = r"([(\-]?\s*[$€£₹¥]?\s*-?[\d,]+(?:\.\d{1,4})?\)?)"
        subtotal = extract_fin([rf"\bsub[\s\-]?total\b\s*[:\-]?\s*{num_pat}"], "financials.subtotal")

        # Tax rate and amount (e.g., "Tax (8%): $80.00" or "Tax Rate: 8%" / "GST 18%: 180.00")
        tax_rate: Optional[float] = None
        tax_amount: Optional[float] = None
        for ln in raw_lines:
            if re.search(r"\b(?:tax\s*rate|vat\s*rate|gst\s*rate)\b", ln, re.IGNORECASE):
                m_rate = re.search(r"(-?\d+(?:\.\d+)?)\s*%?", ln.split(":", 1)[-1] if ":" in ln else ln)
                if m_rate:
                    tax_rate = parse_number(m_rate.group(1))
                    record_trace("financials.tax_rate", m_rate.group(1), ln, 0.9)
                    break

        for ln in raw_lines:
            if re.search(r"\b(?:tax\s*id|gstin|vat\s*(?:no|number|id)|tax\s*invoice)\b", ln, re.IGNORECASE):
                continue
            m_tax_row = re.search(
                rf"\b(?:sales\s*tax|total\s*tax|tax\s*amount|tax|vat|gst|cgst\+sgst)\b(?:\s*\(?(-?\d+(?:\.\d+)?)\s*%\)?)?\s*[:\-]?\s*{num_pat}",
                ln,
                re.IGNORECASE,
            )
            if m_tax_row:
                if tax_rate is None and m_tax_row.group(1):
                    tax_rate = parse_number(m_tax_row.group(1))
                    record_trace("financials.tax_rate", m_tax_row.group(1), ln, 0.88)
                amt = parse_number(m_tax_row.group(2))
                if amt is not None:
                    tax_amount = amt
                    record_trace("financials.tax_amount", m_tax_row.group(2), ln, 0.9)
                    break

        discount = extract_fin([rf"\bdiscount\b(?:\s*\([^)]*\))?\s*[:\-]?\s*{num_pat}"], "financials.discount")
        shipping = extract_fin([rf"\b(?:shipping|freight|delivery(?:\s*charges?)?)\b\s*[:\-]?\s*{num_pat}"], "financials.shipping")
        total_amount = extract_fin(
            [rf"\b(?:grand\s*total|total\s*amount|invoice\s*total|^total)\b\s*[:\-]?\s*{num_pat}"],
            "financials.total_amount",
        )
        amount_due = extract_fin(
            [rf"\b(?:amount\s*due|balance\s*due|total\s*due)\b\s*[:\-]?\s*{num_pat}"],
            "financials.amount_due",
        )

        # --- Line Items ---
        line_items: list[dict[str, Any]] = []
        in_table = False
        for ln in raw_lines:
            low = ln.lower()
            if re.search(r"\bdescription\b", low) and re.search(r"\b(?:qty|quantity|price|rate|amount|total)\b", low):
                in_table = True
                continue
            if in_table:
                if re.match(r"^(?:sub[\s\-]?total|tax|vat|gst|discount|shipping|grand\s*total|total\b|amount\s*due|notes?\b|terms?\b|payment\b)", low):
                    in_table = False
                    continue
                item = self._parse_line_item_row(ln)
                if item:
                    line_items.append(item)

        if not line_items:
            # Fallback scan for clear tabular item rows even if header wasn't matched
            for ln in raw_lines:
                low = ln.lower()
                if re.search(r"\b(?:sub[\s\-]?total|total|tax|discount|shipping|amount\s*due|invoice|date)\b", low):
                    continue
                item = self._parse_line_item_row(ln)
                if item and item.get("description") and item.get("line_total") is not None:
                    line_items.append(item)

        extracted = {
            "invoice": {
                "invoice_number": inv_num,
                "invoice_date": inv_date,
                "due_date": due_date,
                "purchase_order_number": po_num,
                "currency": currency,
            },
            "vendor": {
                "name": vendor_name,
                "address": vendor_address,
                "email": vendor_email,
                "phone": vendor_phone,
                "tax_id": vendor_tax_id,
            },
            "customer": {
                "name": customer_name,
                "address": customer_address,
                "tax_id": customer_tax_id,
            },
            "financials": {
                "subtotal": subtotal,
                "tax_rate": tax_rate,
                "tax_amount": tax_amount,
                "discount": discount,
                "shipping": shipping,
                "total_amount": total_amount,
                "amount_due": amount_due,
            },
            "line_items": line_items,
        }

        # Estimate rule-based extraction confidence based on OCR confidence and core fields found
        found_core = sum(
            1
            for val in (inv_num, inv_date, vendor_name, customer_name, subtotal, total_amount)
            if val is not None
        )
        ocr_factor = min(1.0, max(0.3, ocr_result.average_confidence / 100.0)) if ocr_result.average_confidence else 0.7
        confidence = round(min(0.95, 0.35 + 0.6 * (found_core / 6.0)) * ocr_factor, 2)
        return extracted, traces, confidence

    @staticmethod
    def _parse_line_item_row(line: str) -> Optional[dict[str, Any]]:
        """Parse a single table row into line item fields without fabricating missing qty/desc."""
        # Pattern 1: Description | Qty | Unit Price | [Tax %] | Line Total
        m_full = re.match(
            r"^(?P<desc>.*?)\s{2,}(?P<qty>-?\d+(?:\.\d+)?)\s+(?:[$€£₹¥]?\s*(?P<unit>-?[\d,]+(?:\.\d{1,4})?))\s+(?:(?P<tax>-?\d+(?:\.\d+)?)\s*%\s+)?(?:[$€£₹¥]?\s*(?P<total>-?[\d,]+(?:\.\d{1,4})?))\s*$",
            line,
        )
        if m_full:
            desc = _clean_str(m_full.group("desc"))
            return {
                "description": desc,
                "quantity": parse_number(m_full.group("qty")),
                "unit_price": parse_number(m_full.group("unit")),
                "tax_rate": parse_number(m_full.group("tax")),
                "line_total": parse_number(m_full.group("total")),
            }

        # Pattern 2: Single-space separated ending with 3 numbers (qty, unit_price, line_total)
        m_compact = re.match(
            r"^(?P<desc>[A-Za-z0-9][^$\n]*?)\s+(?P<qty>-?\d+(?:\.\d+)?)\s+[$€£₹¥]?(?P<unit>-?[\d,]+(?:\.\d{1,2})?)\s+[$€£₹¥]?(?P<total>-?[\d,]+(?:\.\d{1,2})?)\s*$",
            line,
        )
        if m_compact:
            return {
                "description": _clean_str(m_compact.group("desc")),
                "quantity": parse_number(m_compact.group("qty")),
                "unit_price": parse_number(m_compact.group("unit")),
                "tax_rate": None,
                "line_total": parse_number(m_compact.group("total")),
            }

        # Pattern 3: Missing quantity row (e.g., "Consulting Fee    $500.00    $500.00" or "   $250.00")
        m_missing_qty = re.match(
            r"^(?P<desc>[A-Za-z][^$\n]*?)?\s{2,}[$€£₹¥]?(?P<unit>-?[\d,]+(?:\.\d{1,2}))\s+[$€£₹¥]?(?P<total>-?[\d,]+(?:\.\d{1,2}))\s*$",
            line,
        )
        if m_missing_qty and (m_missing_qty.group("desc") or m_missing_qty.group("total")):
            return {
                "description": _clean_str(m_missing_qty.group("desc")),
                "quantity": None,
                "unit_price": parse_number(m_missing_qty.group("unit")),
                "tax_rate": None,
                "line_total": parse_number(m_missing_qty.group("total")),
            }

        return None


def _build_standardized_invoice(
    raw_data: dict[str, Any],
    source_file: str,
    ocr_result: DocumentOCRResult,
    extraction_method: str,
    llm_provider: Optional[str],
    llm_model: Optional[str],
    traces: dict[str, FieldTrace],
    confidence: Optional[float],
    prompt_injection_detected: bool,
    warnings: list[str],
) -> StandardizedInvoice:
    inv_raw = raw_data.get("invoice") or {}
    ven_raw = raw_data.get("vendor") or {}
    cus_raw = raw_data.get("customer") or {}
    fin_raw = raw_data.get("financials") or {}
    items_raw = raw_data.get("line_items") or []

    invoice_header = InvoiceHeader(
        invoice_number=_clean_str(inv_raw.get("invoice_number")),
        invoice_date=normalize_date_preserve_invalid(_clean_str(inv_raw.get("invoice_date"))),
        due_date=normalize_date_preserve_invalid(_clean_str(inv_raw.get("due_date"))),
        purchase_order_number=_clean_str(inv_raw.get("purchase_order_number")),
        currency=normalize_currency(_clean_str(inv_raw.get("currency"))),
    )

    vendor = VendorInfo(
        name=_clean_str(ven_raw.get("name")),
        address=_clean_str(ven_raw.get("address")),
        email=_clean_str(ven_raw.get("email")),
        phone=_clean_str(ven_raw.get("phone")),
        tax_id=_clean_str(ven_raw.get("tax_id")),
    )

    customer = CustomerInfo(
        name=_clean_str(cus_raw.get("name")),
        address=_clean_str(cus_raw.get("address")),
        tax_id=_clean_str(cus_raw.get("tax_id")),
    )

    financials = FinancialInfo(
        subtotal=parse_number(fin_raw.get("subtotal")),
        tax_rate=parse_number(fin_raw.get("tax_rate")),
        tax_amount=parse_number(fin_raw.get("tax_amount")),
        discount=parse_number(fin_raw.get("discount")),
        shipping=parse_number(fin_raw.get("shipping")),
        total_amount=parse_number(fin_raw.get("total_amount")),
        amount_due=parse_number(fin_raw.get("amount_due")),
    )

    line_items: list[LineItem] = []
    if isinstance(items_raw, list):
        for row in items_raw:
            if not isinstance(row, dict):
                continue
            item = LineItem(
                description=_clean_str(row.get("description")),
                quantity=parse_number(row.get("quantity")),
                unit_price=parse_number(row.get("unit_price")),
                tax_rate=parse_number(row.get("tax_rate")),
                line_total=parse_number(row.get("line_total")),
            )
            # Keep even incomplete line items if at least one field is present so validation detects missing desc/qty
            if any(
                v is not None
                for v in (item.description, item.quantity, item.unit_price, item.line_total)
            ):
                line_items.append(item)

    status = "completed" if ocr_result.full_text.strip() else "failed_empty_ocr"

    metadata = ExtractionMetadata(
        source_file=source_file,
        ocr_engine=ocr_result.engine_name,
        extraction_status=status,
        extraction_method=extraction_method,
        llm_provider=llm_provider,
        llm_model=llm_model,
        page_count=len(ocr_result.pages),
        ocr_confidence=ocr_result.average_confidence,
        extraction_confidence=confidence,
        prompt_injection_detected=prompt_injection_detected,
        warnings=list(dict.fromkeys(warnings)),
        traceability=traces,
    )

    return StandardizedInvoice(
        invoice=invoice_header,
        vendor=vendor,
        customer=customer,
        financials=financials,
        line_items=line_items,
        extraction_metadata=metadata,
    )


def extract_invoice_data(
    ocr_result: DocumentOCRResult,
    source_file: str,
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> StandardizedInvoice:
    """
    Extract structured invoice fields from OCR output using configured LLM or rule-based fallback.
    """
    warnings = list(ocr_result.warnings)
    if not ocr_result.full_text.strip():
        return StandardizedInvoice(
            extraction_metadata=ExtractionMetadata(
                source_file=source_file,
                ocr_engine=ocr_result.engine_name,
                extraction_status="no_text_extracted",
                extraction_method="none",
                page_count=len(ocr_result.pages),
                ocr_confidence=0.0,
                extraction_confidence=0.0,
                warnings=warnings or ["OCR extracted no text from document."],
            )
        )

    provider = (llm_provider or settings.llm_provider).lower().strip()
    model = llm_model or settings.llm_model
    injection_detected, injection_matches = detect_prompt_injection(ocr_result.full_text)
    if injection_detected:
        warnings.append(
            f"Potential prompt-injection text detected in document ({len(injection_matches)} pattern(s)); isolated as untrusted data."
        )

    rule_extractor = RuleBasedInvoiceExtractor()

    if provider != "rule_based":
        service = LLMService(provider=provider, model=model)
        try:
            llm_resp = service.extract_invoice_json(ocr_result.full_text)
            raw_traces = llm_resp.data.get("traceability") or {}
            traces: dict[str, FieldTrace] = {}
            if isinstance(raw_traces, dict):
                for k, v in raw_traces.items():
                    if isinstance(v, dict):
                        traces[k] = FieldTrace(
                            raw_value=_clean_str(v.get("raw_value")),
                            source_text=_clean_str(v.get("source_text")),
                            page=v.get("page") if isinstance(v.get("page"), int) else _find_page_for_snippet(ocr_result, _clean_str(v.get("source_text"))),
                            confidence=parse_number(llm_resp.data.get("extraction_confidence")),
                        )
            conf = parse_number(llm_resp.data.get("extraction_confidence"))
            if conf is not None:
                conf = max(0.0, min(1.0, conf))
            return _build_standardized_invoice(
                raw_data=llm_resp.data,
                source_file=source_file,
                ocr_result=ocr_result,
                extraction_method="llm",
                llm_provider=llm_resp.provider,
                llm_model=llm_resp.model,
                traces=traces,
                confidence=conf,
                prompt_injection_detected=injection_detected or llm_resp.prompt_injection_detected,
                warnings=warnings,
            )
        except LLMServiceError as exc:
            logger.warning("LLM extraction failed (%s): %s", provider, exc)
            if not settings.llm_fallback_to_rules:
                raise
            warnings.append(f"LLM ({provider}) unavailable ({exc}); used deterministic layout extractor fallback.")
            raw_data, traces, conf = rule_extractor.extract(ocr_result)
            return _build_standardized_invoice(
                raw_data=raw_data,
                source_file=source_file,
                ocr_result=ocr_result,
                extraction_method="rule_based_fallback",
                llm_provider=provider,
                llm_model=model,
                traces=traces,
                confidence=conf,
                prompt_injection_detected=injection_detected,
                warnings=warnings,
            )

    raw_data, traces, conf = rule_extractor.extract(ocr_result)
    return _build_standardized_invoice(
        raw_data=raw_data,
        source_file=source_file,
        ocr_result=ocr_result,
        extraction_method="rule_based",
        llm_provider="rule_based",
        llm_model="deterministic-layout-v1",
        traces=traces,
        confidence=conf,
        prompt_injection_detected=injection_detected,
        warnings=warnings,
    )
