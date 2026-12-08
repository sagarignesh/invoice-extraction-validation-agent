"""Standardized JSON schema validation and artifact generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from schemas.invoice_schema import StandardizedInvoice


def generate_validated_json_payload(
    invoice: StandardizedInvoice,
    include_traceability: bool = True,
) -> dict[str, Any]:
    """
    Validate the StandardizedInvoice model against the Pydantic schema and return
    a clean JSON-serializable dict matching the target schema.
    """
    validated = StandardizedInvoice.model_validate(invoice.model_dump())
    payload = validated.model_dump(mode="json")

    if not include_traceability and "extraction_metadata" in payload:
        payload["extraction_metadata"].pop("traceability", None)

    return payload


def save_invoice_json(
    invoice: StandardizedInvoice,
    output_dir: Path,
    invoice_id: str,
) -> Path:
    """Persist validated structured JSON to the outputs directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = generate_validated_json_payload(invoice, include_traceability=True)
    out_path = output_dir / f"{invoice_id}_invoice.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
