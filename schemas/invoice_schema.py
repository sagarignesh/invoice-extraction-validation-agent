"""Pydantic schemas for standardized invoice output and validation reporting."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class ValidationStatus(str, Enum):
    """Canonical validation status levels."""

    PASS = "PASS"
    WARNING = "WARNING"
    ERROR = "ERROR"
    REVIEW_REQUIRED = "REVIEW REQUIRED"


class InvoiceHeader(BaseModel):
    """Core invoice identification and metadata fields."""

    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    due_date: Optional[str] = None
    purchase_order_number: Optional[str] = None
    currency: Optional[str] = None


class VendorInfo(BaseModel):
    """Vendor / supplier details."""

    name: Optional[str] = None
    address: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    tax_id: Optional[str] = None


class CustomerInfo(BaseModel):
    """Customer / buyer details."""

    name: Optional[str] = None
    address: Optional[str] = None
    tax_id: Optional[str] = None


class FinancialInfo(BaseModel):
    """Financial summary fields extracted from the invoice."""

    subtotal: Optional[float] = None
    tax_rate: Optional[float] = None
    tax_amount: Optional[float] = None
    discount: Optional[float] = None
    shipping: Optional[float] = None
    total_amount: Optional[float] = None
    amount_due: Optional[float] = None


class LineItem(BaseModel):
    """Individual line item row on the invoice."""

    description: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    tax_rate: Optional[float] = None
    line_total: Optional[float] = None


class FieldTrace(BaseModel):
    """Traceability record linking an extracted field to its original raw value and page."""

    raw_value: Optional[str] = None
    source_text: Optional[str] = None
    page: Optional[int] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class ExtractionMetadata(BaseModel):
    """Metadata describing how the invoice was processed and extracted."""

    model_config = ConfigDict(extra="allow")

    source_file: str
    ocr_engine: str
    extraction_status: str = "completed"
    extraction_method: str = "llm"
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    page_count: int = 1
    ocr_confidence: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    extraction_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    prompt_injection_detected: bool = False
    warnings: list[str] = Field(default_factory=list)
    traceability: dict[str, FieldTrace] = Field(default_factory=dict)


class StandardizedInvoice(BaseModel):
    """Target standardized invoice JSON schema."""

    invoice: InvoiceHeader = Field(default_factory=InvoiceHeader)
    vendor: VendorInfo = Field(default_factory=VendorInfo)
    customer: CustomerInfo = Field(default_factory=CustomerInfo)
    financials: FinancialInfo = Field(default_factory=FinancialInfo)
    line_items: list[LineItem] = Field(default_factory=list)
    extraction_metadata: ExtractionMetadata


class FieldValidationResult(BaseModel):
    """Validation outcome for an individual field or calculation rule."""

    field: str
    category: str = "general"
    extracted_value: Any = None
    status: ValidationStatus
    issue: str
    expected_value: Any = None
    source_reference: Optional[str] = None


class ValidationReport(BaseModel):
    """Detailed validation report generated for a single invoice."""

    invoice_id: str
    invoice_number: Optional[str] = None
    source_file: str
    overall_status: ValidationStatus
    fields_checked: int
    passed_count: int
    warning_count: int
    error_count: int
    review_required_count: int
    field_results: list[FieldValidationResult] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    summary: str


class ProcessingStageEvent(BaseModel):
    """Processing stage status for UI progress reporting."""

    stage: str
    status: str
    message: str
    timestamp: str


class InvoiceProcessResult(BaseModel):
    """Combined API response for a processed invoice."""

    invoice_id: str
    standardized_invoice: StandardizedInvoice
    validation_report: ValidationReport
    ocr_text_preview: str = ""
    page_images: list[str] = Field(default_factory=list)
    stages: list[ProcessingStageEvent] = Field(default_factory=list)
    json_download_url: str = ""
    report_download_url: str = ""
